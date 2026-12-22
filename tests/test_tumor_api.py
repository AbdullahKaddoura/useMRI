"""Transport tests for the optional four-sequence tumor model."""

import json
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from mri_lab import api, cli


CHANNELS = ("t1n", "t1c", "t2w", "t2f")


def uploads() -> list[tuple[str, tuple[str, bytes]]]:
    return [(channel, (f"other-{channel}.nii.gz", channel.encode())) for channel in CHANNELS]


@pytest.fixture
def configured_runtime(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setattr(api, "tumor_model_manifest", lambda path: {"id": "nnunet-brats2021", "available": path == runtime.resolve()})
    return runtime


def test_models_exposes_anatomy_and_tumor_configuration(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    received = []

    def manifest(path):
        received.append(path)
        return {"id": "nnunet-brats2021"}

    monkeypatch.setattr(api, "tumor_model_manifest", manifest)
    result = TestClient(api.create_app(tmp_path / "runs", runtime)).get("/models")
    assert result.status_code == 200
    assert [model["id"] for model in result.json()] == ["brainchop-mindmap-fast", "nnunet-brats2021", "brainchop-mindsnap"]
    assert received == [runtime.resolve()]


def test_tumor_upload_returns_receipt_and_downloads(tmp_path, monkeypatch, configured_runtime):
    runtime = configured_runtime
    root = tmp_path / "runs"
    staged = []
    receipt = {"output": {"file": "segmentation.nii.gz", "raw_file": "raw_segmentation.nii.gz"}}

    def run(inputs, output, runtime_dir, backend):
        assert set(inputs) == set(CHANNELS)
        assert runtime_dir == runtime.resolve()
        assert backend == "mps"
        assert {channel: p.read_bytes() for channel, p in inputs.items()} == {channel: channel.encode() for channel in CHANNELS}
        assert [inputs[channel].name for channel in CHANNELS] == ["t1n.nii.gz", "t1c.nii", "t2w.nii.gz", "t2f.nii.gz"]
        staged.extend(inputs.values())
        output.mkdir()
        (output / "receipt.json").write_text(json.dumps(receipt))
        (output / receipt["output"]["file"]).write_bytes(b"canonical")
        (output / receipt["output"]["raw_file"]).write_bytes(b"raw")
        return receipt

    monkeypatch.setattr(api, "run_tumor", run)
    client = TestClient(api.create_app(root, runtime))
    files = uploads()
    files[1] = ("t1c", ("../../user-specific-name.NII", b"t1c"))
    response = client.post("/runs/tumor", files=files)
    assert response.status_code == 201, response.text
    payload = response.json()
    assert payload["receipt"] == receipt
    run_id = payload["run_id"]
    assert client.get(f"/runs/{run_id}").json() == payload
    canonical = client.get(f"/runs/{run_id}/segmentation")
    raw = client.get(f"/runs/{run_id}/raw-segmentation")
    assert canonical.status_code == raw.status_code == 200
    assert canonical.content == b"canonical"
    assert raw.content == b"raw"
    assert raw.headers["content-disposition"] == 'attachment; filename="raw_segmentation.nii.gz"'
    assert all(not path.exists() for path in staged)
    assert [p.name for p in root.iterdir()] == [run_id]


@pytest.mark.parametrize("case", ["missing", "bad_suffix", "backend", "extra_reference", "duplicate"])
def test_invalid_upload_is_rejected_before_inference(tmp_path, monkeypatch, case, configured_runtime):
    runtime = configured_runtime
    root = tmp_path / "runs"
    files = uploads()
    data = {}
    if case == "missing":
        files.pop()
    elif case == "bad_suffix":
        files[0] = ("t1n", ("scan.txt", b"bad"))
    elif case == "backend":
        data["backend"] = "metal"
    elif case == "extra_reference":
        files.append(("seg", ("reference.nii.gz", b"reference")))
    elif case == "duplicate":
        files.append(files[0])

    def run(*args):
        pytest.fail("Inference should never be called for invalid multipart input")

    monkeypatch.setattr(api, "run_tumor", run)
    response = TestClient(api.create_app(root, runtime)).post("/runs/tumor", files=files, data=data)
    assert response.status_code == 422, response.text
    assert list(root.iterdir()) == []


@pytest.mark.parametrize("configuration", [None, "missing", "unprepared"])
def test_unconfigured_tumor_runtime_returns_503(tmp_path, configuration):
    root = tmp_path / "runs"
    runtime = tmp_path / configuration if configuration else None
    if configuration == "unprepared":
        runtime.mkdir()
    response = TestClient(api.create_app(root, runtime)).post("/runs/tumor", files=uploads())
    assert response.status_code == 503
    assert list(root.iterdir()) == []


@pytest.mark.parametrize("error,status", [(ValueError("input grids differ"), 422), (RuntimeError("internal detail"), 500), (OSError("internal I/O detail"), 500)])
def test_pipeline_error_status_and_staging_cleanup(tmp_path, monkeypatch, error, status, configured_runtime):
    runtime = configured_runtime
    root = tmp_path / "runs"
    staged = []

    def run(inputs, output, runtime_dir, backend):
        assert backend == "cpu"
        staged.extend(inputs.values())
        assert all(path.is_file() for path in staged)
        raise error

    monkeypatch.setattr(api, "run_tumor", run)
    response = TestClient(api.create_app(root, runtime)).post("/runs/tumor", files=uploads(), data={"backend": "cpu"})
    assert response.status_code == status
    if status == 422:
        assert response.json()["detail"] == str(error)
    else:
        assert str(error) not in response.json()["detail"]
    assert staged and all(not path.exists() for path in staged)
    assert list(root.iterdir()) == []


def test_raw_segmentation_restricted_to_completed_receipt(tmp_path):
    root = tmp_path / "runs"
    anatomy_id = str(uuid4())
    anatomy = root / anatomy_id
    anatomy.mkdir(parents=True)
    (anatomy / "receipt.json").write_text(json.dumps({"output": {"file": "segmentation.nii.gz"}}))
    (anatomy / "raw_segmentation.nii.gz").write_bytes(b"unexpected stray file")
    unfinished_id = str(uuid4())
    unfinished = root / unfinished_id
    unfinished.mkdir()
    (unfinished / "raw_segmentation.nii.gz").write_bytes(b"uncommitted")
    client = TestClient(api.create_app(root))
    assert client.get(f"/runs/{anatomy_id}/raw-segmentation").status_code == 404
    assert client.get(f"/runs/{unfinished_id}/raw-segmentation").status_code == 404


def test_cli_tumor_calls_shared_pipeline(tmp_path, monkeypatch, capsys):
    inputs = {channel: tmp_path / f"{channel}.nii.gz" for channel in CHANNELS}
    output = tmp_path / "output"
    runtime = tmp_path / "runtime"
    observed = []
    receipt = {"output": {"file": "segmentation.nii.gz"}}

    def run(*args):
        observed.append(args)
        return receipt

    monkeypatch.setattr(cli, "run_tumor", run)
    args = ["run-tumor", "--runtime", str(runtime), "--output", str(output), "--backend", "cpu"]
    for channel, path in inputs.items():
        args.extend([f"--{channel}", str(path)])
    assert cli.main(args) == 0
    assert observed == [(inputs, output, runtime, "cpu")]
    assert json.loads(capsys.readouterr().out) == receipt


def test_cli_models_accepts_optional_runtime(tmp_path, monkeypatch, capsys):
    runtime = tmp_path / "runtime"
    observed = []

    def manifest(path):
        observed.append(path)
        return {"id": "nnunet-brats2021", "available": path is not None}

    monkeypatch.setattr(cli, "tumor_model_manifest", manifest)
    assert cli.main(["models"]) == 0
    assert not json.loads(capsys.readouterr().out)[1]["available"]
    assert cli.main(["models", "--tumor-runtime", str(runtime)]) == 0
    assert json.loads(capsys.readouterr().out)[1]["available"]
    assert observed == [None, runtime]


def test_cli_serve_passes_runtime_with_loopback_binding(tmp_path, monkeypatch):
    import uvicorn

    runtime = tmp_path / "runtime"
    runs = tmp_path / "runs"
    constructed = []
    served = []
    app = object()

    def factory(*args, **kwargs):
        constructed.append(args)
        return app

    def run(*args, **kwargs):
        served.append((args, kwargs))

    monkeypatch.setattr(api, "create_app", factory)
    monkeypatch.setattr(uvicorn, "run", run)
    assert cli.main(["serve", "--runs-dir", str(runs), "--tumor-runtime", str(runtime), "--port", "9001"]) == 0
    assert constructed == [(runs, runtime, Path("web/dist"))]
    assert served == [((app,), {"host": "127.0.0.1", "port": 9001})]
