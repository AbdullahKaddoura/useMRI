"""Shared validated execution pipeline for CLI and local HTTP clients."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .geometry import inspect_scan, measure_segmentation
from .runner import MODEL_ID, model_manifest, run_brainchop


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_scan(
    input_path: Path, output_dir: Path, sequence: str, backend: str = "auto", model_id: str = MODEL_ID
) -> dict:
    """Run one declared T1 MRI and return a reproducibility receipt.

    A successful run creates a segmentation and receipt in a new directory.
    Failed runs remove their own incomplete directory. Existing output is preserved.
    """
    if sequence != "T1w":
        raise ValueError("This model requires a T1-weighted structural brain MRI (T1w).")
    if backend not in {"auto", "metal", "cpu"}:
        raise ValueError("Backend must be auto, metal, or cpu.")
    model = model_manifest(model_id)
    input_path = input_path.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Run directory already exists: {output_dir}")
    input_hash = sha256_file(input_path)
    scan = inspect_scan(input_path)
    if sha256_file(input_path) != input_hash:
        raise RuntimeError("Input file changed while being inspected. Run this scan again.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir()
    try:
        segmentation = output_dir / "segmentation.nii.gz"
        execution = run_brainchop(input_path, segmentation, backend, model_id)
        try:
            regions = measure_segmentation(input_path, segmentation, model["labels"])
        except ValueError as error:
            raise RuntimeError(f"The model output failed validation: {error}") from error
        if sha256_file(input_path) != input_hash:
            raise RuntimeError("Input file changed during processing. Run this scan again.")
        receipt = {
            "schema_version": 1,
            "application_version": __version__,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "input": {"sha256": input_hash, "sequence": sequence, **scan},
            "model": model,
            "execution": execution,
            "output": {"file": segmentation.name, "sha256": sha256_file(segmentation)},
            "regions": regions,
            "intended_use": "Research and education",
        }
        receipt_path = output_dir / "receipt.json"
        temporary_receipt = output_dir / ".receipt.json.tmp"
        temporary_receipt.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        temporary_receipt.replace(receipt_path)
        return receipt
    except BaseException:
        shutil.rmtree(output_dir)
        raise
