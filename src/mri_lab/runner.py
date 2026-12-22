"""Run the pinned, pretrained BrainChop model in the app's Python environment."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter

import nibabel as nib

from . import mindsnap_labels


MODEL_ID = "brainchop-mindmap-fast"
ENGINE_VERSION = "1.2.0"
_MODEL = "mindmap-fast"
_SOURCE = "https://github.com/neuroneural/brainchop-core/tree/v1.2.0"
_LABEL_SOURCE = "https://github.com/neuroneural/brainchop-core/blob/v1.2.0/src/models/model16chan18cls/colormap.json"
MINDSNAP_ID = "brainchop-mindsnap"
_BACKENDS = ("auto", "cpu", "metal", "cuda", "hip", "opencl")

# IDs and colors from the pinned upstream model's colormap.json. ID 0 is Unknown.
LABELS: dict[int, str] = {
    1: "Cerebral-White-Matter",
    2: "Cerebral-Cortex",
    3: "Lateral-Ventricle",
    4: "Inferior-Lateral-Ventricle",
    5: "Cerebellum-White-Matter",
    6: "Cerebellum-Cortex",
    7: "Thalamus",
    8: "Caudate",
    9: "Putamen",
    10: "Pallidum",
    11: "3rd-Ventricle",
    12: "4th-Ventricle",
    13: "Brain-Stem",
    14: "Hippocampus",
    15: "Amygdala",
    16: "Accumbens-area",
    17: "VentralDC",
}
LABEL_COLORS: dict[int, str] = {
    1: "#f5f5f5",
    2: "#cd3e4e",
    3: "#781286",
    4: "#c43afa",
    5: "#dcf8a4",
    6: "#e69422",
    7: "#00760e",
    8: "#7abadc",
    9: "#ec0db0",
    10: "#0c30ff",
    11: "#ccb68e",
    12: "#2acca4",
    13: "#779fb0",
    14: "#dcd814",
    15: "#67ffff",
    16: "#ffa500",
    17: "#a52a2a",
}


_MODELS = {
    MODEL_ID: {
        "engine_model": _MODEL, "name": "BrainChop MindMap Fast",
        "labels": LABELS, "label_colors": LABEL_COLORS, "label_source": _LABEL_SOURCE,
    },
    MINDSNAP_ID: {
        "engine_model": "mindsnap", "name": "BrainChop MindSnap",
        "labels": mindsnap_labels.LABELS, "label_colors": mindsnap_labels.LABEL_COLORS,
        "label_source": "https://github.com/neuroneural/brainchop-core/blob/v1.2.0/src/models/mindsnap/colormap.json",
    },
}
MODEL_IDS = tuple(_MODELS)


def _model(model_id: str) -> dict:
    if model_id not in _MODELS:
        raise ValueError(f"Unsupported model {model_id!r}; choose from {', '.join(MODEL_IDS)}.")
    return _MODELS[model_id]


def _installed_version() -> str | None:
    try:
        return version("brainchop")
    except PackageNotFoundError:
        return None


def model_manifest(model_id: str = MODEL_ID) -> dict:
    """Describe a supported model, its label map, and installed runner version."""
    model = _model(model_id)
    installed_version = _installed_version()
    return {
        "id": model_id,
        "name": model["name"],
        "region": "brain",
        "sequence": "T1w",
        "required_inputs": ["scan"],
        "input_names": {"scan": "T1-weighted brain MRI"},
        "input_contract": {"format": "NIfTI (.nii or .nii.gz)", "sequence": "T1w"},
        "backends": ["auto", "metal", "cpu"],
        "available": installed_version == ENGINE_VERSION,
        "labels": dict(model["labels"]),
        "label_colors": dict(model["label_colors"]),
        "source": _SOURCE,
        "label_source": model["label_source"],
        "license": "MIT",
        "engine_version": installed_version,
        "required_engine_version": ENGINE_VERSION,
    }


def _read_provenance(path: Path, model_id: str) -> dict:
    """Read the model identity and actual device stamped by BrainChop itself."""
    try:
        header = nib.load(path).header
        description = bytes(header["descrip"]).split(b"\0", 1)[0].decode("ascii")
    except (OSError, ValueError, UnicodeError, nib.filebasedimages.ImageFileError) as exc:
        raise RuntimeError("BrainChop produced an unreadable NIfTI file.") from exc

    # BrainChop records 'brainchop <version> <model>/<hash[:8]> <backend> [precision]'.
    match = re.fullmatch(
        r"brainchop (\S+) ([\w-]+)/([0-9a-f]{8}) (\w+)(?: (\S+))?",
        description,
    )
    if not match:
        raise RuntimeError("BrainChop output did not contain recognizable engine provenance.")
    engine_version, model, weight_hash, actual_backend, precision = match.groups()
    if engine_version != ENGINE_VERSION or model != _model(model_id)["engine_model"] or actual_backend not in _BACKENDS[1:]:
        raise RuntimeError(f"Unexpected engine, model or backend in BrainChop output: {description}")
    provenance = {
        "engine": "BrainChop",
        "engine_version": engine_version,
        "model_id": model_id,
        "backend": actual_backend,
        "weights_sha256_prefix": weight_hash,
    }
    if precision:
        provenance["precision"] = precision
    return provenance


def run_brainchop(
    input_path: Path, output_path: Path, backend: str = "auto", model_id: str = MODEL_ID
) -> dict:
    """Run the selected model, atomically saving a fresh NIfTI label file and its provenance.

    Geometry and label validation are performed by the geometry module after inference.
    """
    engine_model = _model(model_id)["engine_model"]
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    if backend not in _BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; choose from {', '.join(_BACKENDS)}.")
    if not input_path.is_file():
        raise ValueError("MRI input file does not exist.")
    if input_path == output_path:
        raise ValueError("Input and output paths must be different.")
    if not input_path.name.endswith((".nii", ".nii.gz")):
        raise ValueError("MRI input must be a .nii or .nii.gz file.")
    if not output_path.name.endswith((".nii", ".nii.gz")):
        raise ValueError("Segmentation output must be a .nii or .nii.gz file.")
    installed_version = _installed_version()
    if installed_version != ENGINE_VERSION:
        raise RuntimeError(
            f"BrainChop {ENGINE_VERSION} is required; found {installed_version or 'no installation'}. "
            f"Install brainchop=={ENGINE_VERSION} in this application's Python environment."
        )

    # Write to a unique sibling directory so a failed model run cannot reuse or replace
    # existing results. An absolute output path also avoids the CLI's default-name rule.
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".brainchop-", dir=output_path.parent) as temp:
            suffix = ".nii.gz" if output_path.name.endswith(".nii.gz") else ".nii"
            result_path = Path(temp) / f"labels{suffix}"
            command = [
                sys.executable, "-m", "brainchop", str(input_path),
                "-m", engine_model, "-o", str(result_path), "--backend", backend,
            ]
            started = perf_counter()
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            elapsed = perf_counter() - started
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "No engine diagnostic.").strip()
                raise RuntimeError(f"BrainChop inference failed (exit {result.returncode}): {detail[-3000:]}")
            if not result_path.is_file() or result_path.stat().st_size == 0:
                raise RuntimeError("BrainChop returned successfully without producing segmentation output.")
            provenance = _read_provenance(result_path, model_id)
            result_path.replace(output_path)
    except OSError as exc:
        raise RuntimeError(f"Unable to run BrainChop or save segmentation: {exc}") from exc

    return {**provenance, "elapsed_seconds": elapsed}
