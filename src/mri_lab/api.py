"""Local API exposing the same execution pipeline as the CLI."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from typing import Literal
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .pipeline import run_scan
from .runner import MINDSNAP_ID, MODEL_ID, model_manifest
from .tumor_pipeline import run_tumor
from .tumor_runner import tumor_model_manifest


def _nifti_suffix(scan: UploadFile) -> str:
    filename = (scan.filename or "").lower()
    if filename.endswith(".nii.gz"):
        return ".nii.gz"
    if filename.endswith(".nii"):
        return ".nii"
    raise HTTPException(status_code=422, detail="Upload a .nii or .nii.gz file.")


async def _check_tumor_fields(request: Request) -> None:
    form = await request.form()
    keys = [key for key, _ in form.multi_items()]
    allowed = {"t1n", "t1c", "t2w", "t2f", "backend"}
    if not set(keys) <= allowed or len(keys) != len(set(keys)):
        raise HTTPException(status_code=422, detail="Submit exactly one file for each of t1n, t1c, t2w, and t2f, plus an optional backend.")


def create_app(
    runs_dir: Path,
    tumor_runtime: Path | None = None,
    ui_dir: Path | None = None,
    allowed_hosts: set[str] | None = None,
) -> FastAPI:
    root = runs_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    runtime = tumor_runtime.resolve() if tumor_runtime is not None else None
    inference_lock = Lock()
    app = FastAPI(title="MRI Research Lab", version="0.1.0")

    if allowed_hosts is not None:
        # A page in the user's browser can reach loopback: block DNS rebinding and cross-site posts.
        @app.middleware("http")
        async def guard(request: Request, call_next):
            host = request.headers.get("host", "").lower()
            name, _, port = host.partition(":")
            if name not in allowed_hosts or (port and not port.isdigit()):
                return JSONResponse({"detail": "Host not allowed."}, status_code=400)
            origin = request.headers.get("origin")
            if request.method == "POST" and origin is not None and urlsplit(origin).netloc.lower() != host:
                return JSONResponse({"detail": "Cross-origin request rejected."}, status_code=403)
            return await call_next(request)

    def completed_run(run_id: UUID) -> Path:
        directory = root / str(run_id)
        if not (directory / "receipt.json").is_file():
            raise HTTPException(status_code=404, detail="Completed run not found.")
        return directory

    @app.get("/models")
    def models() -> list[dict]:
        return [model_manifest(), tumor_model_manifest(runtime), model_manifest(MINDSNAP_ID)]

    @app.get("/runs")
    def list_runs() -> list[dict]:
        runs = []
        for directory in root.iterdir():
            try:
                if str(UUID(directory.name)) != directory.name:
                    continue
                receipt = json.loads((directory / "receipt.json").read_text())
                completed_at, model_id = receipt["completed_at"], receipt["model"]["id"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if isinstance(completed_at, str) and isinstance(model_id, str):
                runs.append({"run_id": directory.name, "completed_at": completed_at, "model_id": model_id})
        return sorted(runs, key=lambda run: run["completed_at"], reverse=True)

    @app.post("/runs", status_code=201)
    def create_run(
        scan: UploadFile = File(...),
        sequence: Literal["T1w"] = Form(...),
        backend: Literal["auto", "metal", "cpu"] = Form("auto"),
        model_id: str = Form(MODEL_ID),
    ) -> dict:
        suffix = _nifti_suffix(scan)
        run_id = uuid4()
        with tempfile.TemporaryDirectory(dir=root) as staging:
            path = Path(staging) / f"scan{suffix}"
            with path.open("wb") as stream:
                shutil.copyfileobj(scan.file, stream)
            try:
                with inference_lock:
                    receipt = run_scan(path, root / str(run_id), sequence, backend, model_id)
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            except (RuntimeError, OSError) as error:
                logging.getLogger(__name__).exception("MRI processing failed for run %s", run_id)
                raise HTTPException(status_code=500, detail="MRI processing failed. Check the local server log.") from error
        return {"run_id": str(run_id), "receipt": receipt}

    @app.post("/runs/tumor", status_code=201, dependencies=[Depends(_check_tumor_fields)])
    def create_tumor_run(
        t1n: UploadFile = File(...),
        t1c: UploadFile = File(...),
        t2w: UploadFile = File(...),
        t2f: UploadFile = File(...),
        backend: Literal["mps", "cpu"] = Form("mps"),
    ) -> dict:
        if runtime is None or not tumor_model_manifest(runtime)["available"]:
            raise HTTPException(status_code=503, detail="Tumor inference runtime is not configured.")
        uploads = {"t1n": t1n, "t1c": t1c, "t2w": t2w, "t2f": t2f}
        suffixes = {channel: _nifti_suffix(scan) for channel, scan in uploads.items()}
        run_id = uuid4()
        try:
            with tempfile.TemporaryDirectory(dir=root) as staging:
                inputs = {}
                for channel, scan in uploads.items():
                    path = Path(staging) / f"{channel}{suffixes[channel]}"
                    with path.open("wb") as stream:
                        shutil.copyfileobj(scan.file, stream)
                    inputs[channel] = path
                with inference_lock:
                    receipt = run_tumor(inputs, root / str(run_id), runtime, backend)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except (RuntimeError, OSError) as error:
            logging.getLogger(__name__).exception("Tumor MRI processing failed for run %s", run_id)
            raise HTTPException(status_code=500, detail="MRI processing failed. Check the local server log.") from error
        return {"run_id": str(run_id), "receipt": receipt}

    @app.get("/runs/{run_id}")
    def read_run(run_id: UUID) -> dict:
        directory = completed_run(run_id)
        return {"run_id": str(run_id), "receipt": json.loads((directory / "receipt.json").read_text())}

    @app.get("/runs/{run_id}/segmentation")
    def get_segmentation(run_id: UUID) -> FileResponse:
        directory = completed_run(run_id)
        return FileResponse(directory / "segmentation.nii.gz", media_type="application/gzip", filename="segmentation.nii.gz")

    @app.get("/runs/{run_id}/raw-segmentation")
    def get_raw_segmentation(run_id: UUID) -> FileResponse:
        directory = completed_run(run_id)
        raw = directory / "raw_segmentation.nii.gz"
        receipt = json.loads((directory / "receipt.json").read_text())
        if receipt.get("output", {}).get("raw_file") != raw.name or not raw.is_file():
            raise HTTPException(status_code=404, detail="Raw tumor segmentation not found.")
        return FileResponse(raw, media_type="application/gzip", filename=raw.name)

    # Mounted last so API routes and /docs take precedence.
    if ui_dir is not None and (ui_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")

    return app
