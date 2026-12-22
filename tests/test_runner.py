import json
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest

from mri_lab import runner


def _save_volume(path: Path, description: str = "") -> None:
    image = nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.uint8), np.eye(4))
    image.header["descrip"] = description.encode("ascii")
    nib.save(image, path)


def test_manifest_has_upstream_labels_and_colors(monkeypatch):
    monkeypatch.setattr(runner, "_installed_version", lambda: "1.2.0")
    manifest = runner.model_manifest()
    assert manifest["id"] == runner.MODEL_ID
    assert set(manifest["labels"]) == set(range(1, 18))
    assert manifest["labels"][14] == "Hippocampus"
    assert manifest["label_colors"][8] == "#7abadc"
    assert manifest["region"] == "brain"
    assert manifest["sequence"] == "T1w"
    assert manifest["engine_version"] == "1.2.0"
    json.dumps(manifest)


def test_run_reports_backend_from_output_and_preserves_argument_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_installed_version", lambda: "1.2.0")
    source = tmp_path / "source scan.nii.gz"
    destination = tmp_path / "output segmentation.nii.gz"
    _save_volume(source)

    def fake_run(command, **kwargs):
        assert command[:4] == [sys.executable, "-m", "brainchop", str(source)]
        assert command[4:6] == ["-m", "mindmap-fast"]
        assert command[-2:] == ["--backend", "auto"]
        assert kwargs["capture_output"] is True
        output = Path(command[command.index("-o") + 1])
        _save_volume(output, "brainchop 1.2.0 mindmap-fast/f6ea86f9 metal turbo")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    provenance = runner.run_brainchop(source, destination)
    assert destination.is_file()
    assert provenance["backend"] == "metal"
    assert provenance["engine_version"] == "1.2.0"
    assert provenance["weights_sha256_prefix"] == "f6ea86f9"
    assert provenance["elapsed_seconds"] >= 0
    assert set(tmp_path.iterdir()) == {source, destination}


def test_run_fails_with_engine_diagnostic_and_leaves_existing_output_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_installed_version", lambda: "1.2.0")
    source = tmp_path / "source.nii.gz"
    destination = tmp_path / "labels.nii.gz"
    _save_volume(source)
    destination.write_bytes(b"prior result")

    def fail_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="Model failed")

    monkeypatch.setattr(runner.subprocess, "run", fail_run)
    with pytest.raises(RuntimeError, match="Model failed"):
        runner.run_brainchop(source, destination)
    assert destination.read_bytes() == b"prior result"
    assert set(tmp_path.iterdir()) == {source, destination}


def test_run_rejects_wrong_engine_version_before_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_installed_version", lambda: "1.3.0")
    source = tmp_path / "source.nii.gz"
    _save_volume(source)
    with pytest.raises(RuntimeError, match="BrainChop 1.2.0 is required"):
        runner.run_brainchop(source, tmp_path / "labels.nii.gz")


def test_mindsnap_manifest_labels_and_colors_stay_aligned():
    manifest = runner.model_manifest(runner.MINDSNAP_ID)
    labels, colors = manifest["labels"], manifest["label_colors"]
    assert manifest["id"] == "brainchop-mindsnap"
    assert list(labels) == list(colors) == list(range(1, 104))
    # Anchors at the start, block boundaries and end catch any shifted entry.
    for label, name, color in [
        (1, "ctx-lh-bankssts", "#196428"), (35, "ctx-rh-bankssts", "#196428"),
        (69, "Left-Thalamus-Proper*", "#00760e"), (94, "Brain-Stem", "#779fb0"),
        (99, "CC_Posterior", "#000040"), (103, "CC_Anterior", "#0000ff"),
    ]:
        assert (labels[label], colors[label]) == (name, color)


@pytest.mark.parametrize("stamped, accepted", [("mindsnap", True), ("mindmap-fast", False)])
def test_mindsnap_run_checks_the_stamped_model(tmp_path, monkeypatch, stamped, accepted):
    monkeypatch.setattr(runner, "_installed_version", lambda: "1.2.0")
    source, destination = tmp_path / "source.nii.gz", tmp_path / "labels.nii.gz"
    _save_volume(source)

    def fake_run(command, **kwargs):
        assert command[4:6] == ["-m", "mindsnap"]
        _save_volume(Path(command[command.index("-o") + 1]), f"brainchop 1.2.0 {stamped}/995cdb52 cpu exact")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    if accepted:
        result = runner.run_brainchop(source, destination, model_id=runner.MINDSNAP_ID)
        assert result["model_id"] == runner.MINDSNAP_ID
    else:
        with pytest.raises(RuntimeError, match="Unexpected engine, model or backend"):
            runner.run_brainchop(source, destination, model_id=runner.MINDSNAP_ID)
        assert not destination.exists()
