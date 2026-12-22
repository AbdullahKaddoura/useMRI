"""Bridge to the checksum-pinned B5 nnU-Net model in its isolated Python runtime."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

MODEL_ID = "nnunet-brats2021"
MODEL_SOURCE = "https://huggingface.co/MIC-DKFZ/nnUNet_brats2021"
MODEL_REVISION = "e150ffeed959ee95adcd8890ad3008227a5acb37"
MODEL_VERSION = "nnUNetTrainer__nnUNetPlans__3d_fullres/fold_all"
CHECKPOINT_SHA256 = "229f0ad553624dfbcdb22517e79a9c1fccc6d40bc71335a8fe8add457985854a"
SCRIPT_SHA256 = "fa1b02f9173bd7e66554d5524061490b228f409d3e32580727f01879902551fe"
LOCK_SHA256 = "f2f6aefeb2de174cd88f4fe5d82218d8ccf583793da1cbc2a62093e318989255"
CHANNELS = ("t1n", "t1c", "t2w", "t2f")
_ARTIFACT_HASHES = {
    "dataset.json": "b6d3b1d004dd246e3cd2ca9531c901e570ccb2035af93583bf604fe69e109c80",
    "plans.json": "2ffb96aaf4a1f192554a4dcc474057b37fb00981d9b320fd8b1688e8d5e42836",
    "fold_all/checkpoint_final.safetensors": CHECKPOINT_SHA256,
}
_PACKAGES = {"nnunetv2": "2.9.0", "torch": "2.13.0", "numpy": "2.5.5", "nibabel": "5.5.0", "safetensors": "0.8.0", "SimpleITK": "2.6.0"}
_REGIONS = {"WT": [1, 2, 4], "TC": [1, 4], "ET": [4]}
_SETTINGS = {
    "channel_order": list(CHANNELS),
    "fold": "all",
    "tile_step_size": 0.5,
    "patch_shape": [128, 128, 128],
    "use_gaussian": True,
    "test_time_mirroring": False,
    "accumulation_device": "cpu",
    "preprocessing": "official nnU-Net DefaultPreprocessor; 1mm; per-channel masked z-score",
    "raw_labels": {"0": "background", "1": "whole-only/edema", "2": "nonenhancing core", "3": "enhancing"},
    "normalized_label_map": {"0": 0, "1": 2, "2": 1, "3": 4},
}


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _runtime_hashes() -> dict[str, str]:
    return {
        "infer_case.py": SCRIPT_SHA256,
        "runtime-lock.txt": LOCK_SHA256,
        **{f"model/{name}": sha for name, sha in _ARTIFACT_HASHES.items()},
    }


def _runtime_files_present(runtime_dir: Path | None) -> bool:
    if runtime_dir is None:
        return False
    python = runtime_dir / ".venv/bin/python"
    return python.is_file() and os.access(python, os.X_OK) and all(
        (runtime_dir / relative).is_file() for relative in _runtime_hashes()
    )


def tumor_model_manifest(runtime_dir: Path | None = None) -> dict:
    """Describe the pinned four-sequence model and local runtime configuration status."""
    return {
        "id": MODEL_ID,
        "name": "nnU-Net BraTS 2021 (fold all)",
        "region": "brain",
        "required_inputs": list(CHANNELS),
        "input_names": {"t1n": "T1 native", "t1c": "T1 contrast-enhanced", "t2w": "T2 weighted", "t2f": "T2 FLAIR"},
        "input_contract": {"format": "NIfTI (.nii or .nii.gz)", "spacing_mm": [1, 1, 1], "matched_grid": True, "preprocessed": "Co-registered, skull-stripped MRI study"},
        "labels": {"1": "nonenhancing tumor core", "2": "whole-tumor-only region", "4": "enhancing tumor"},
        "regions": {region: list(labels) for region, labels in _REGIONS.items()},
        "nested_regions": True,
        "source": f"{MODEL_SOURCE}/tree/{MODEL_REVISION}",
        "source_revision": MODEL_REVISION,
        "model_version": MODEL_VERSION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "engine_version": "2.9.0",
        "license": "CC-BY-NC-4.0",
        "intended_use": "Noncommercial research and education",
        "backends": ["mps", "cpu"],
        "available": _runtime_files_present(runtime_dir),
        "runtime_verification": "Required files and executable present; artifact hashes and child runtime verified on execution",
    }


def _verify_runtime(runtime_dir: Path) -> None:
    if not _runtime_files_present(runtime_dir):
        raise RuntimeError("Tumor runtime is incomplete. Prepare the pinned nnU-Net runtime and model artifacts first.")
    for relative, expected in _runtime_hashes().items():
        if _sha256(runtime_dir / relative) != expected:
            raise RuntimeError(f"Tumor runtime artifact checksum mismatch: {relative}.")


def _stage_inputs(inputs: dict[str, Path], stage: Path) -> list[dict]:
    records = []
    for channel in CHANNELS:
        source = inputs[channel]
        original_hash = _sha256(source)
        staged_path = stage / f"study-{channel}.nii.gz"
        if source.name.lower().endswith(".nii.gz"):
            shutil.copyfile(source, staged_path)
            compression = "unchanged"
            verified_source_hash = _sha256(staged_path)
        elif source.name.lower().endswith(".nii"):
            with source.open("rb") as reader, staged_path.open("wb") as writer:
                with gzip.GzipFile(filename="", mode="wb", fileobj=writer, mtime=0) as compressed:
                    shutil.copyfileobj(reader, compressed)
            compression = "gzip"
            with gzip.open(staged_path, "rb") as reader:
                verified_source_hash = hashlib.file_digest(reader, "sha256").hexdigest()
        else:
            raise ValueError(f"{channel}: expected a .nii or .nii.gz file.")
        if original_hash != verified_source_hash or original_hash != _sha256(source):
            raise RuntimeError(f"{channel}: input changed during staging.")
        records.append({"channel": channel, "original_sha256": original_hash,
                        "staged_sha256": _sha256(staged_path), "compression": compression})
    return records


def _verify_receipt(receipt: dict, stage: Path, records: list[dict], backend: str) -> None:
    try:
        expected_model = {
            "id": "MIC-DKFZ/nnUNet_brats2021",
            "version": MODEL_VERSION,
            "commit": MODEL_REVISION,
            "model_sha256": CHECKPOINT_SHA256,
            "artifact_sha256": _ARTIFACT_HASHES,
            "weights_license": "CC-BY-NC-4.0",
        }
        runtime = receipt["runtime"]
        expected_fallback = "1" if backend == "mps" else "unset"
        if (receipt["case_id"] != "study" or receipt["model"] != expected_model
                or receipt["settings"] != _SETTINGS or runtime["backend"] != backend
                or runtime["mps_fallback_env"] != expected_fallback
                or runtime["packages"] != _PACKAGES or runtime["script_sha256"] != SCRIPT_SHA256
                or runtime["runtime_lock_sha256"] != LOCK_SHA256
                or runtime["torch_threads"] != 8 or runtime["torch_interop_threads"] != 1):
            raise RuntimeError("Tumor runtime returned a receipt inconsistent with the pinned model or configuration.")
        expected_inputs = [(record["channel"], f"study-{record['channel']}.nii.gz", record["staged_sha256"]) for record in records]
        actual_inputs = [(item["channel"], item["file"], item["sha256"]) for item in receipt["inputs"]]
        if actual_inputs != expected_inputs:
            raise RuntimeError("Tumor inference receipt input mismatch.")
        output = receipt["output"]
        if output["file"] != "prediction.nii.gz" or output["raw_file"] != "raw_prediction.nii.gz" or output["dtype"] != "uint8":
            raise RuntimeError("Tumor inference receipt output contract mismatch.")
        if (_sha256(stage / "prediction.nii.gz") != output["sha256"]
                or _sha256(stage / "raw_prediction.nii.gz") != output["raw_sha256"]):
            raise RuntimeError("Tumor prediction output checksum mismatch.")
        for field in ("inference_seconds", "total_seconds", "peak_rss_bytes"):
            value = receipt["timings"][field]
            if not isinstance(value, (int, float)) or not 0 <= value < float("inf"):
                raise RuntimeError("Tumor inference receipt contains invalid timings.")
        # The pinned script has a fixed path-free receipt. Reject unexpected fields
        # containing scratch paths before returning the upstream metadata to callers.
        if str(stage.parent.parent) in json.dumps(receipt):
            raise RuntimeError("Tumor inference receipt unexpectedly contains a scratch path.")
    except (KeyError, TypeError, OSError) as error:
        raise RuntimeError("Tumor inference returned an incomplete receipt or output.") from error


def run_tumor_model(inputs: dict[str, Path], output_dir: Path, runtime_dir: Path, backend: str = "mps") -> dict:
    """Execute the unchanged B5 model and publish canonical and raw segmentation files."""
    if set(inputs) != set(CHANNELS):
        raise ValueError("Tumor inference requires t1n, t1c, t2w and t2f inputs.")
    if backend not in ("mps", "cpu"):
        raise ValueError("Tumor inference backend must be mps or cpu.")
    if not output_dir.is_dir():
        raise RuntimeError("Tumor inference requires a reserved output directory.")
    destinations = (output_dir / "segmentation.nii.gz", output_dir / "raw_segmentation.nii.gz")
    if any(path.exists() or path.is_symlink() for path in destinations):
        raise FileExistsError("Tumor inference output already exists.")
    runtime_dir = runtime_dir.resolve()
    _verify_runtime(runtime_dir)
    try:
        with tempfile.TemporaryDirectory(prefix=".tumor-", dir=output_dir) as temporary:
            root = Path(temporary)
            study = root / "study"
            study.mkdir()
            records = _stage_inputs(inputs, study)
            predictions = root / "predictions"
            command = [str(runtime_dir / ".venv/bin/python"), str(runtime_dir / "infer_case.py"),
                       str(study.resolve()), "--predictions", str(predictions.resolve()), "--backend", backend]
            environment = os.environ.copy()
            environment.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
            if backend == "mps":
                environment["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
            child = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
            if child.returncode != 0:
                # The last line is generally the runtime exception and is more useful
                # to a local operator than the entire subprocess progress log.
                details = (child.stderr or child.stdout).strip().splitlines()
                detail = details[-1] if details else "No subprocess error details."
                raise RuntimeError(f"nnU-Net inference failed (exit {child.returncode}): {detail[:500]}")
            result_dir = predictions / "study"
            try:
                receipt = json.loads((result_dir / "receipt.json").read_text())
            except (OSError, ValueError) as error:
                raise RuntimeError("Tumor inference returned no valid receipt.") from error
            _verify_receipt(receipt, result_dir, records, backend)
            for record in records:
                if (_sha256(inputs[record["channel"]]) != record["original_sha256"]
                        or _sha256(study / f"study-{record['channel']}.nii.gz") != record["staged_sha256"]):
                    raise RuntimeError("Tumor input changed during inference.")
            _verify_runtime(runtime_dir)
            published = []
            try:
                for source, destination in zip((result_dir / "prediction.nii.gz", result_dir / "raw_prediction.nii.gz"), destinations):
                    # The unique staging directory and destinations share a filesystem.
                    # Hard linking publishes without overwriting any existing file.
                    os.link(source, destination)
                    published.append(destination)
            except OSError:
                for destination in published:
                    destination.unlink()
                raise
            return {
                "engine": "nnunetv2",
                "engine_version": _PACKAGES["nnunetv2"],
                "backend": backend,
                "elapsed_seconds": receipt["timings"]["inference_seconds"],
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "staged_inputs": records,
                "output": {"sha256": receipt["output"]["sha256"], "raw_sha256": receipt["output"]["raw_sha256"]},
                "upstream_receipt": receipt,
            }
    except OSError as error:
        raise RuntimeError(f"Tumor inference could not access local runtime or artifacts: {error.strerror}.") from error
