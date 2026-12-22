"""Workstation transport: run list, static UI, and loopback request guards."""

import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from mri_lab import api, cli


LOOPBACK = {"127.0.0.1", "localhost"}


def write_run(root, name, receipt):
    (root / name).mkdir(parents=True)
    (root / name / "receipt.json").write_text(receipt if isinstance(receipt, str) else json.dumps(receipt))


def build_ui(path):
    (path / "assets").mkdir(parents=True)
    (path / "index.html").write_text("<title>workstation</title>")
    (path / "assets" / "app.js").write_text("console.log(1)")
    return path


def test_runs_lists_completed_runs_newest_first_and_skips_corrupt(tmp_path):
    root = tmp_path / "runs"
    older, newer = str(uuid4()), str(uuid4())
    write_run(root, older, {"completed_at": "2026-01-01T00:00:00+00:00", "model": {"id": "a"}})
    write_run(root, newer, {"completed_at": "2026-02-01T00:00:00+00:00", "model": {"id": "b"}})
    good = {"completed_at": "2026-03-01T00:00:00+00:00", "model": {"id": "c"}}
    write_run(root, "not-a-uuid", good)
    write_run(root, uuid4().hex, good)
    for corrupt in ("{", "[]", {}, {"completed_at": 1, "model": {"id": "c"}}, {**good, "model": None}):
        write_run(root, str(uuid4()), corrupt)
    (root / str(uuid4())).mkdir()
    (root / str(uuid4())).write_text("a file")
    response = TestClient(api.create_app(root)).get("/runs")
    assert response.status_code == 200
    assert response.json() == [
        {"run_id": newer, "completed_at": "2026-02-01T00:00:00+00:00", "model_id": "b"},
        {"run_id": older, "completed_at": "2026-01-01T00:00:00+00:00", "model_id": "a"},
    ]


def test_ui_is_served_without_shadowing_the_api(tmp_path):
    client = TestClient(api.create_app(tmp_path / "runs", ui_dir=build_ui(tmp_path / "dist")))
    assert "workstation" in client.get("/").text
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert client.get("/runs").json() == []
    assert client.get("/models").status_code == 200
    assert "swagger" in client.get("/docs").text.lower()
    assert client.get("/openapi.json").status_code == 200
    assert client.get(f"/runs/{uuid4()}").status_code == 404


@pytest.mark.parametrize("ui", [None, "empty"])
def test_no_ui_without_index(tmp_path, ui):
    ui_dir = tmp_path / ui if ui else None
    if ui_dir:
        ui_dir.mkdir()
    assert TestClient(api.create_app(tmp_path / "runs", ui_dir=ui_dir)).get("/").status_code == 404


@pytest.mark.parametrize("host,status", [
    ("127.0.0.1:8765", 200),
    ("localhost:8765", 200),
    ("LocalHost", 200),
    ("evil.example:8765", 400),
    ("127.0.0.1.evil.example", 400),
    ("evil.example@127.0.0.1", 400),
    ("127.0.0.1:x", 400),
    ("", 400),
])
def test_host_must_be_loopback(tmp_path, host, status):
    client = TestClient(api.create_app(tmp_path / "runs", allowed_hosts=LOOPBACK))
    assert client.get("/runs", headers={"host": host}).status_code == status


@pytest.mark.parametrize("origin,rejected", [
    (None, False),
    ("http://127.0.0.1:8765", False),
    ("http://127.0.0.1:5173", True),
    ("http://localhost:8765", True),
    ("https://evil.example", True),
    ("null", True),
])
def test_cross_origin_post_is_rejected(tmp_path, origin, rejected):
    client = TestClient(api.create_app(tmp_path / "runs", allowed_hosts=LOOPBACK), base_url="http://127.0.0.1:8765")
    headers = {"origin": origin} if origin else {}
    # An empty POST that passes the guard reaches validation (422).
    assert client.post("/runs", headers=headers).status_code == (403 if rejected else 422)


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("built", [False, True])
def test_cli_serve_enables_guards_and_reports_workstation(tmp_path, monkeypatch, capsys, explicit, built):
    import uvicorn

    monkeypatch.chdir(tmp_path)
    ui = tmp_path / ("custom" if explicit else "web/dist")
    if built:
        build_ui(ui)
    served = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: served.append(app))
    args = ["serve", "--port", "9001"] + (["--ui-dir", str(ui)] if explicit else [])
    assert cli.main(args) == 0
    client = TestClient(served[0], base_url="http://127.0.0.1:9001")
    assert client.get("/").status_code == (200 if built else 404)
    assert client.get("/runs", headers={"host": "evil.example"}).status_code == 400
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert ("http://127.0.0.1:9001/" if built else "cd web && npm ci && npm run build") in lines[0]
