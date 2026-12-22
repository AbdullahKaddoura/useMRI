"""Boundary tests for the isolated nnU-Net execution bridge."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from mri_lab import tumor_runner as runner


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def runtime(tmp_path: Path, monkeypatch) -> Path:
    directory = tmp_path / "runtime"
    python = directory / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    python.chmod(0o700)
    artifacts = {}
    for relative in runner._ARTIFACT_HASHES:
        path = directory / "model" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative)
        artifacts[relative] = sha(path)
    monkeypatch.setattr(runner, "_ARTIFACT_HASHES", artifacts)
    monkeypatch.setattr(runner, "CHECKPOINT_SHA256", artifacts["fold_all/checkpoint_final.safetensors"])
    for relative, variable in (("infer_case.py", "SCRIPT_SHA256"), ("runtime-lock.txt", "LOCK_SHA256")):
        path = directory / relative
        path.write_text(relative)
        monkeypatch.setattr(runner, variable, sha(path))
    return directory


@pytest.fixture
def scans(tmp_path: Path) -> dict[str, Path]:
    paths = {}
    for channel in runner.CHANNELS:
        if channel == "t1n":
            path = tmp_path / f"{channel}.NII"
            path.write_bytes(b"native uncompressed MRI fixture")
        else:
            path = tmp_path / f"{channel}.NII.GZ"
            with gzip.open(path, "wb") as stream:
                stream.write(f"{channel} MRI fixture".encode())
        paths[channel] = path
    return paths


def fake_inference(command, *, env, capture_output, text, check):
    assert capture_output and text and not check
    backend = command[-1]
    assert command[-2] == "--backend"
    assert env.get("PYTORCH_ENABLE_MPS_FALLBACK", "unset") == ("1" if backend == "mps" else "unset")
    case = Path(command[2])
    assert sorted(item.name for item in case.iterdir()) == sorted(f"study-{key}.nii.gz" for key in runner.CHANNELS)
    with gzip.open(case / "study-t1n.nii.gz", "rb") as stream:
        assert stream.read() == b"native uncompressed MRI fixture"
    predictions = Path(command[4]) / "study"
    predictions.mkdir(parents=True)
    prediction = predictions / "prediction.nii.gz"
    raw = predictions / "raw_prediction.nii.gz"
    prediction.write_bytes(b"canonical-output-fixture")
    raw.write_bytes(b"raw-output-fixture")
    receipt = {
        "case_id": "study",
        "model": {"id": "MIC-DKFZ/nnUNet_brats2021", "version": runner.MODEL_VERSION,
                  "commit": runner.MODEL_REVISION, "model_sha256": runner.CHECKPOINT_SHA256,
                  "artifact_sha256": runner._ARTIFACT_HASHES, "weights_license": "CC-BY-NC-4.0"},
        "settings": runner._SETTINGS,
        "runtime": {"backend": backend, "mps_fallback_env": env.get("PYTORCH_ENABLE_MPS_FALLBACK", "unset"),
                    "packages": runner._PACKAGES, "script_sha256": runner.SCRIPT_SHA256,
                    "runtime_lock_sha256": runner.LOCK_SHA256, "torch_threads": 8, "torch_interop_threads": 1},
        "inputs": [{"channel": channel, "file": f"study-{channel}.nii.gz", "sha256": sha(case / f"study-{channel}.nii.gz")}
                   for channel in runner.CHANNELS],
        "output": {"file": prediction.name, "raw_file": raw.name, "dtype": "uint8",
                   "sha256": sha(prediction), "raw_sha256": sha(raw)},
        "timings": {"inference_seconds": 18, "total_seconds": 20, "peak_rss_bytes": 100},
    }
    (predictions / "receipt.json").write_text(json.dumps(receipt))
    return subprocess.CompletedProcess(command, 0, "success", "")


def test_manifest_readiness_does_not_expose_runtime_path(runtime):
    missing = runner.tumor_model_manifest()
    assert missing["available"] is False
    configured = runner.tumor_model_manifest(runtime)
    assert configured["available"] is True
    assert configured["required_inputs"] == ["t1n", "t1c", "t2w", "t2f"]
    assert configured["regions"] == {"WT": [1, 2, 4], "TC": [1, 4], "ET": [4]}
    assert configured["license"] == "CC-BY-NC-4.0"
    assert json.loads(json.dumps(configured)) == configured
    assert str(runtime) not in json.dumps(configured)


@pytest.mark.parametrize("backend", ["mps", "cpu"])
def test_publish_verified_model_output_and_input_provenance(tmp_path, runtime, scans, monkeypatch, backend):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "unexpected")
    monkeypatch.setattr(runner.subprocess, "run", fake_inference)
    output = tmp_path / "run"
    output.mkdir()
    result = runner.run_tumor_model(scans, output, runtime, backend)
    assert result["engine_version"] == "2.9.0"
    assert result["backend"] == backend
    assert result["elapsed_seconds"] == 18
    assert result["output"]["sha256"] == sha(output / "segmentation.nii.gz")
    assert result["output"]["raw_sha256"] == sha(output / "raw_segmentation.nii.gz")
    assert {item["channel"]: item["original_sha256"] for item in result["staged_inputs"]} == {
        channel: sha(path) for channel, path in scans.items()}
    first, *others = result["staged_inputs"]
    assert first["compression"] == "gzip" and first["staged_sha256"] != first["original_sha256"]
    assert all(item["compression"] == "unchanged" and item["original_sha256"] == item["staged_sha256"] for item in others)
    assert set(path.name for path in output.iterdir()) == {"segmentation.nii.gz", "raw_segmentation.nii.gz"}
    assert str(output) not in json.dumps(result)


def test_runtime_checksum_mismatch_rejected_before_inference(tmp_path, runtime, scans, monkeypatch):
    (runtime / "runtime-lock.txt").write_text("changed runtime lock")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("Should reject before invoking child"))
    output = tmp_path / "run"
    output.mkdir()
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        runner.run_tumor_model(scans, output, runtime)
    assert not list(output.iterdir())


def test_output_checksum_mismatch_never_published(tmp_path, runtime, scans, monkeypatch):
    def corrupt_output(command, **kwargs):
        child = fake_inference(command, **kwargs)
        (Path(command[4]) / "study" / "prediction.nii.gz").write_bytes(b"corrupt")
        return child

    monkeypatch.setattr(runner.subprocess, "run", corrupt_output)
    output = tmp_path / "run"
    output.mkdir()
    with pytest.raises(RuntimeError, match="output checksum mismatch"):
        runner.run_tumor_model(scans, output, runtime)
    assert not list(output.iterdir())


def test_mismatched_child_settings_rejected(tmp_path, runtime, scans, monkeypatch):
    def changed_setting(command, **kwargs):
        child = fake_inference(command, **kwargs)
        receipt_path = Path(command[4]) / "study" / "receipt.json"
        receipt = json.loads(receipt_path.read_text())
        receipt["settings"]["patch_shape"] = [32, 32, 32]
        receipt_path.write_text(json.dumps(receipt))
        return child

    monkeypatch.setattr(runner.subprocess, "run", changed_setting)
    output = tmp_path / "run"
    output.mkdir()
    with pytest.raises(RuntimeError, match="pinned model or configuration"):
        runner.run_tumor_model(scans, output, runtime)
    assert not list(output.iterdir())


def test_preserve_existing_output(tmp_path, runtime, scans, monkeypatch):
    output = tmp_path / "run"
    output.mkdir()
    existing = output / "segmentation.nii.gz"
    existing.write_bytes(b"existing result")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("Should reject before invoking child"))
    with pytest.raises(FileExistsError):
        runner.run_tumor_model(scans, output, runtime)
    assert existing.read_bytes() == b"existing result"


def test_source_mutation_during_inference_rejected(tmp_path, runtime, scans, monkeypatch):
    def mutate_input(command, **kwargs):
        child = fake_inference(command, **kwargs)
        scans["t1n"].write_bytes(b"modified source")
        return child

    monkeypatch.setattr(runner.subprocess, "run", mutate_input)
    output = tmp_path / "run"
    output.mkdir()
    with pytest.raises(RuntimeError, match="input changed during inference"):
        runner.run_tumor_model(scans, output, runtime)
    assert not list(output.iterdir())
