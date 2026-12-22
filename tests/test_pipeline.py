"""End-to-end tests using the published research fixture when supplied."""

import hashlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mri_lab.api import create_app
from mri_lab.pipeline import run_scan


@pytest.fixture
def public_scan() -> Path:
    path = os.environ.get("MRI_LAB_TEST_SCAN")
    if not path:
        pytest.skip("Set MRI_LAB_TEST_SCAN to the documented public T1 fixture.")
    scan = Path(path)
    assert scan.is_file()
    return scan


def test_api_rejects_missing_sequence_and_non_nifti(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    files = {"scan": ("example.txt", b"hello")}
    assert client.post("/runs", files=files).status_code == 422
    response = client.post("/runs", files=files, data={"sequence": "T1w"})
    assert response.status_code == 422
    assert list(tmp_path.iterdir()) == []


def test_api_rejects_corrupt_gzip_without_creating_run(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/runs",
        files={"scan": ("invalid.nii.gz", b"\x1f\x8b\x08\x00" * 100)},
        data={"sequence": "T1w"},
    )
    assert response.status_code == 422, response.text
    assert list(tmp_path.iterdir()) == []


def test_run_rejects_existing_directory_without_modifying_it(tmp_path: Path) -> None:
    destination = tmp_path / "existing"
    destination.mkdir()
    sentinel = destination / "data.txt"
    sentinel.write_text("preserve me")
    with pytest.raises(FileExistsError):
        run_scan(tmp_path / "missing.nii.gz", destination, "T1w")
    assert sentinel.read_text() == "preserve me"


def test_changed_input_cannot_publish_mismatched_receipt(tmp_path: Path, monkeypatch) -> None:
    from mri_lab import pipeline

    path = tmp_path / "scan.nii.gz"
    image = nib.Nifti1Image(np.ones((3, 4, 5), dtype=np.float32), np.eye(4))
    image.header.set_xyzt_units("mm")
    nib.save(image, path)
    real_inspect = pipeline.inspect_scan

    def inspect_and_replace(input_path: Path) -> dict:
        metadata = real_inspect(input_path)
        changed = nib.Nifti1Image(np.ones((3, 4, 5), dtype=np.float32), np.diag([2, 2, 2, 1]))
        changed.header.set_xyzt_units("mm")
        nib.save(changed, input_path)
        return metadata

    monkeypatch.setattr(pipeline, "inspect_scan", inspect_and_replace)
    destination = tmp_path / "run"
    with pytest.raises(RuntimeError, match="Input file changed"):
        run_scan(path, destination, "T1w")
    assert not destination.exists()


def test_real_scan_via_api_and_receipt_download(tmp_path: Path, public_scan: Path) -> None:
    client = TestClient(create_app(tmp_path))
    with public_scan.open("rb") as stream:
        response = client.post(
            "/runs", files={"scan": ("scan.nii.gz", stream, "application/gzip")},
            data={"sequence": "T1w", "backend": "auto"},
        )
    assert response.status_code == 201, response.text
    payload = response.json()
    receipt = payload["receipt"]
    assert client.get(f"/runs/{payload['run_id']}").json() == payload
    output = client.get(f"/runs/{payload['run_id']}/segmentation")
    assert output.status_code == 200
    assert hashlib.sha256(output.content).hexdigest() == receipt["output"]["sha256"]
    assert hashlib.sha256(public_scan.read_bytes()).hexdigest() == receipt["input"]["sha256"]
    disk_output = tmp_path / payload["run_id"] / "segmentation.nii.gz"
    disk_receipt = disk_output.parent / "receipt.json"
    assert json.loads(disk_receipt.read_text()) == receipt
    scan = nib.load(public_scan)
    segmentation = nib.load(disk_output)
    assert segmentation.shape == scan.shape
    np.testing.assert_allclose(segmentation.affine, scan.affine, atol=1e-5)
    values, counts = np.unique(np.asarray(segmentation.dataobj), return_counts=True)
    expected_counts = dict(zip(map(int, values), map(int, counts)))
    assert len(receipt["regions"]) == 17
    for region in receipt["regions"]:
        assert region["voxel_count"] == expected_counts.get(region["id"], 0)
    assert sum(region["voxel_count"] for region in receipt["regions"]) > 0


def test_api_lists_both_anatomy_models_and_rejects_unknown_model(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    ids = [model["id"] for model in client.get("/models").json()]
    assert ids == ["brainchop-mindmap-fast", "nnunet-brats2021", "brainchop-mindsnap"]
    response = client.post(
        "/runs", files={"scan": ("scan.nii.gz", b"x")},
        data={"sequence": "T1w", "model_id": "nope"},
    )
    assert response.status_code == 422 and "Unsupported model" in response.text
    assert list(tmp_path.iterdir()) == []


def test_mindsnap_real_scan_left_right_and_front_back(tmp_path: Path, public_scan: Path) -> None:
    receipt = run_scan(public_scan, tmp_path / "run", "T1w", model_id="brainchop-mindsnap")
    assert receipt["execution"]["model_id"] == receipt["model"]["id"] == "brainchop-mindsnap"
    assert len(receipt["regions"]) == 103
    image = nib.load(tmp_path / "run" / "segmentation.nii.gz")
    data = np.asarray(image.dataobj)
    # World coordinates are RAS+: x grows toward the subject's right, y toward the front.
    centroids = {
        region["name"]: nib.affines.apply_affine(image.affine, np.argwhere(data == region["id"]).mean(axis=0))
        for region in receipt["regions"] if region["voxel_count"]
    }
    pairs = [
        (name, name.replace("ctx-lh-", "ctx-rh-").replace("Left-", "Right-"))
        for name in centroids if name.startswith(("ctx-lh-", "Left-"))
    ]
    assert len(pairs) >= 40  # guards against a near-empty segmentation passing vacuously
    swapped = [left for left, right in pairs if right in centroids and centroids[left][0] >= centroids[right][0]]
    assert swapped == []
    callosum = ["CC_Posterior", "CC_Mid_Posterior", "CC_Central", "CC_Mid_Anterior", "CC_Anterior"]
    front_back = [centroids[name][1] for name in callosum]
    assert front_back == sorted(front_back)
