"""Shared validated execution pipeline for four-sequence research MRI studies."""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import zlib

from . import __version__
from .pipeline import sha256_file
from .tumor_geometry import inspect_tumor_inputs, measure_tumor_segmentation
from .tumor_runner import run_tumor_model, tumor_model_manifest


def run_tumor(
    inputs: dict[str, Path],
    output_dir: Path,
    runtime_dir: Path,
    backend: str = "mps",
) -> dict:
    """Run a declared, preprocessed four-sequence brain MRI study and save a receipt.

    The input geometry is checked at the service boundary. Successful runs contain
    the canonical label volume, original model label volume, and completed receipt.
    """
    if backend not in {"mps", "cpu"}:
        raise ValueError("Tumor backend must be mps or cpu.")
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Run directory already exists: {output_dir}")
    if set(inputs) != {"t1n", "t1c", "t2w", "t2f"}:
        raise ValueError("Exactly four sequences are required: t1n, t1c, t2w, t2f.")
    inputs = {channel: Path(path).resolve() for channel, path in inputs.items()}
    try:
        input_hashes = {channel: sha256_file(path) for channel, path in inputs.items()}
    except OSError as error:
        raise ValueError(f"Cannot read all four MRI sequences: {error}") from error
    if len(set(input_hashes.values())) != 4:
        raise ValueError("The four MRI sequence files must contain distinct input data.")
    scans = inspect_tumor_inputs(inputs)
    # Detect duplicate NIfTI payloads even when one upload is gzip-compressed.
    try:
        content_hashes = []
        for channel, path in inputs.items():
            if path.name.lower().endswith(".nii.gz"):
                with gzip.open(path, "rb") as stream:
                    content_hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
            else:
                content_hashes.append(input_hashes[channel])
    except (OSError, EOFError, zlib.error) as error:
        raise ValueError("Cannot verify the NIfTI sequence contents.") from error
    if len(set(content_hashes)) != 4:
        raise ValueError("The four MRI sequence files must contain distinct input data.")
    if any(sha256_file(path) != input_hashes[channel] for channel, path in inputs.items()):
        raise RuntimeError("An input changed while being inspected. Run the study again.")
    runtime_dir = Path(runtime_dir).resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir()
    try:
        execution = run_tumor_model(inputs, output_dir, runtime_dir, backend)
        try:
            canonical = output_dir / "segmentation.nii.gz"
            raw = output_dir / "raw_segmentation.nii.gz"
            regions = measure_tumor_segmentation(inputs["t1n"], canonical, raw)
        except ValueError as error:
            raise RuntimeError(f"Tumor model output failed validation: {error}") from error
        if any(sha256_file(path) != input_hashes[channel] for channel, path in inputs.items()):
            raise RuntimeError("An input changed during processing. Run the study again.")
        staged_hashes = {item["channel"]: item["original_sha256"] for item in execution["staged_inputs"]}
        if staged_hashes != input_hashes:
            raise RuntimeError("The inference input provenance does not match this study.")
        output_hashes = {"sha256": sha256_file(canonical), "raw_sha256": sha256_file(raw)}
        if any(execution["output"][key] != value for key, value in output_hashes.items()):
            raise RuntimeError("The inference output provenance failed readback verification.")
        receipt = {
            "schema_version": 1,
            "application_version": __version__,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "input": {
                "reference_sequence": "t1n",
                "input_contract": "Operator-declared preprocessed, co-registered, skull-stripped 1 mm brain MRI study",
                "sequences": {
                    channel: {"sha256": input_hashes[channel], **scans[channel]}
                    for channel in ("t1n", "t1c", "t2w", "t2f")
                },
            },
            "model": tumor_model_manifest(runtime_dir),
            "execution": execution,
            "output": {"file": canonical.name, "raw_file": raw.name, **output_hashes},
            "regions": regions,
            "intended_use": "Noncommercial research and education",
        }
        temporary_receipt = output_dir / ".receipt.json.tmp"
        temporary_receipt.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        temporary_receipt.replace(output_dir / "receipt.json")
        return receipt
    except BaseException:
        shutil.rmtree(output_dir)
        raise
