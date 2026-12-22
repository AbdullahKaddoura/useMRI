"""End-to-end tumor pipeline checks, including an optional real annotated study."""

from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path

from fastapi.testclient import TestClient
import nibabel as nib
import numpy as np
import pytest

from mri_lab import tumor_pipeline
from mri_lab.api import create_app
from mri_lab.pipeline import sha256_file
from mri_lab.tumor_evaluation import evaluate_tumor


CHANNELS = ("t1n", "t1c", "t2w", "t2f")


def write_volume(path: Path, values: np.ndarray) -> None:
    image = nib.Nifti1Image(values, np.eye(4))
    image.header.set_xyzt_units("mm")
    nib.save(image, path)


@pytest.fixture
def study(tmp_path: Path) -> dict[str, Path]:
    inputs = {}
    for index, channel in enumerate(CHANNELS):
        path = tmp_path / f"{channel}.nii.gz"
        write_volume(path, np.full((4, 5, 6), index + 1, dtype=np.float32))
        inputs[channel] = path
    return inputs


def simulated_runner(inputs, output_dir, runtime_dir, backend):
    mask = np.zeros((4, 5, 6), dtype=np.uint8)
    mask[0, 0, :3] = 1
    mask[1, 0, :4] = 2
    mask[2, 0, :2] = 3
    raw = output_dir / "raw_segmentation.nii.gz"
    canonical = output_dir / "segmentation.nii.gz"
    write_volume(raw, mask)
    write_volume(canonical, np.asarray([0, 2, 1, 4], dtype=np.uint8)[mask])
    return {
        "staged_inputs": [{"channel": channel, "original_sha256": sha256_file(path)} for channel, path in inputs.items()],
        "output": {"sha256": sha256_file(canonical), "raw_sha256": sha256_file(raw)},
        "backend": backend,
    }


def test_completed_study_receipt_and_nested_volumes(tmp_path, study, monkeypatch):
    monkeypatch.setattr(tumor_pipeline, "run_tumor_model", simulated_runner)
    destination = tmp_path / "result"
    receipt = tumor_pipeline.run_tumor(study, destination, tmp_path, "cpu")
    assert json.loads((destination / "receipt.json").read_text()) == receipt
    assert receipt["input"]["reference_sequence"] == "t1n"
    assert {key: entry["sha256"] for key, entry in receipt["input"]["sequences"].items()} == {
        key: sha256_file(path) for key, path in study.items()
    }
    regions = {region["id"]: region for region in receipt["regions"]}
    assert {key: value["voxel_count"] for key, value in regions.items()} == {"WT": 9, "TC": 6, "ET": 2}
    assert regions["WT"]["volume_ml"] == pytest.approx(0.009)
    assert receipt["output"]["sha256"] == sha256_file(destination / "segmentation.nii.gz")
    assert receipt["output"]["raw_sha256"] == sha256_file(destination / "raw_segmentation.nii.gz")


def test_failed_run_cleans_only_owned_directory(tmp_path, study, monkeypatch):
    def fail(inputs, output_dir, runtime_dir, backend):
        (output_dir / "partial").write_text("incomplete")
        raise RuntimeError("model failed")

    monkeypatch.setattr(tumor_pipeline, "run_tumor_model", fail)
    destination = tmp_path / "result"
    with pytest.raises(RuntimeError, match="model failed"):
        tumor_pipeline.run_tumor(study, destination, tmp_path)
    assert not destination.exists()
    assert all(path.exists() for path in study.values())
    destination.mkdir()
    sentinel = destination / "data.txt"
    sentinel.write_text("preserve")
    with pytest.raises(FileExistsError):
        tumor_pipeline.run_tumor(study, destination, tmp_path)
    assert sentinel.read_text() == "preserve"


def test_changed_source_cannot_publish_receipt(tmp_path, study, monkeypatch):
    def mutate(inputs, output_dir, runtime_dir, backend):
        result = simulated_runner(inputs, output_dir, runtime_dir, backend)
        write_volume(inputs["t2w"], np.full((4, 5, 6), 99, dtype=np.float32))
        return result

    monkeypatch.setattr(tumor_pipeline, "run_tumor_model", mutate)
    destination = tmp_path / "result"
    with pytest.raises(RuntimeError, match="input changed during processing"):
        tumor_pipeline.run_tumor(study, destination, tmp_path)
    assert not destination.exists()


def test_invalid_execution_provenance_cannot_publish_receipt(tmp_path, study, monkeypatch):
    def corrupt(inputs, output_dir, runtime_dir, backend):
        result = simulated_runner(inputs, output_dir, runtime_dir, backend)
        result["output"]["sha256"] = "0" * 64
        return result

    monkeypatch.setattr(tumor_pipeline, "run_tumor_model", corrupt)
    destination = tmp_path / "result"
    with pytest.raises(RuntimeError, match="output provenance"):
        tumor_pipeline.run_tumor(study, destination, tmp_path)
    assert not destination.exists()


def test_duplicate_upload_content_is_rejected(tmp_path, study):
    study["t1c"].write_bytes(study["t1n"].read_bytes())
    destination = tmp_path / "result"
    with pytest.raises(ValueError, match="distinct input data"):
        tumor_pipeline.run_tumor(study, destination, tmp_path)
    assert not destination.exists()


def test_duplicate_content_with_mixed_compression_is_rejected(tmp_path, study):
    uncompressed = tmp_path / "duplicate.nii"
    with gzip.open(study["t1n"], "rb") as stream:
        uncompressed.write_bytes(stream.read())
    study["t1c"] = uncompressed
    with pytest.raises(ValueError, match="distinct input data"):
        tumor_pipeline.run_tumor(study, tmp_path / "result", tmp_path)
    assert not (tmp_path / "result").exists()


def test_float64_overflow_rejected_at_input_boundary(tmp_path, study):
    write_volume(study["t2w"], np.full((4, 5, 6), 1e100, dtype=np.float64))
    with pytest.raises(ValueError, match="finite, nonempty float32"):
        tumor_pipeline.run_tumor(study, tmp_path / "result", tmp_path)
    assert not (tmp_path / "result").exists()


def test_real_tumor_study_via_api(tmp_path: Path):
    case_folder = os.environ.get("MRI_LAB_TEST_TUMOR_CASE_DIR")
    runtime_folder = os.environ.get("MRI_LAB_TEST_TUMOR_RUNTIME")
    if not case_folder or not runtime_folder:
        pytest.skip("Set MRI_LAB_TEST_TUMOR_CASE_DIR and MRI_LAB_TEST_TUMOR_RUNTIME.")
    case = Path(case_folder)
    runtime = Path(runtime_folder)
    client = TestClient(create_app(tmp_path, tumor_runtime=runtime))
    model = next(model for model in client.get("/models").json() if model["id"] == "nnunet-brats2021")
    assert model["available"]
    paths = {channel: case / f"{case.name}-{channel}.nii.gz" for channel in CHANNELS}
    with ExitStack() as stack:
        files = {channel: (path.name, stack.enter_context(path.open("rb")), "application/gzip") for channel, path in paths.items()}
        response = client.post("/runs/tumor", files=files, data={"backend": "mps"})
    assert response.status_code == 201, response.text
    payload = response.json()
    receipt = payload["receipt"]
    run_id = payload["run_id"]
    assert client.get(f"/runs/{run_id}").json() == payload
    result = tmp_path / run_id
    canonical = result / "segmentation.nii.gz"
    raw = result / "raw_segmentation.nii.gz"
    for route, filename, hash_key in (("segmentation", canonical, "sha256"), ("raw-segmentation", raw, "raw_sha256")):
        download = client.get(f"/runs/{run_id}/{route}")
        assert download.status_code == 200
        assert hashlib.sha256(download.content).hexdigest() == receipt["output"][hash_key]
        assert sha256_file(filename) == receipt["output"][hash_key]
    assert set(receipt["input"]["sequences"]) == set(CHANNELS)
    assert {channel: metadata["sha256"] for channel, metadata in receipt["input"]["sequences"].items()} == {
        channel: sha256_file(path) for channel, path in paths.items()
    }
    mask_img = nib.load(canonical)
    raw_img = nib.load(raw)
    scan = nib.load(paths["t1n"])
    assert mask_img.shape == raw_img.shape == scan.shape
    np.testing.assert_allclose(mask_img.affine, scan.affine, atol=1e-5, rtol=0)
    mask = np.asarray(mask_img.dataobj)
    np.testing.assert_array_equal(mask, np.asarray([0, 2, 1, 4], dtype=np.uint8)[np.asarray(raw_img.dataobj)])
    expected_counts = {"WT": np.count_nonzero(mask), "TC": np.count_nonzero(np.isin(mask, (1, 4))), "ET": np.count_nonzero(mask == 4)}
    assert all(region["voxel_count"] == expected_counts[region["id"]] for region in receipt["regions"])
    assert json.loads((result / "receipt.json").read_text()) == receipt
    expected_dir = os.environ.get("MRI_LAB_TEST_TUMOR_EXPECTED_DIR")
    if expected_dir:
        prediction = Path(expected_dir) / "prediction.nii.gz"
        np.testing.assert_array_equal(mask, np.asarray(nib.load(prediction).dataobj))
    # The annotated mask is evaluated separately, after the API inference and readback.
    reference = case / f"{case.name}-seg.nii.gz"
    if reference.exists():
        actual = evaluate_tumor(reference, canonical)
        assert all(actual["regions"][key]["prediction_voxel_count"] == expected_counts[key] for key in expected_counts)
        if expected_dir:
            prior = evaluate_tumor(reference, Path(expected_dir) / "prediction.nii.gz")
            assert actual["regions"] == prior["regions"]
