"""Validate matched glioma MRI sequences and measure nested tumor regions."""

from __future__ import annotations

from pathlib import Path
import zlib

import nibabel as nib
import numpy as np

from .geometry import inspect_scan


SEQUENCES = ("t1n", "t1c", "t2w", "t2f")
AFFINE_TOLERANCE_MM = 1e-4
# Match the pinned nnU-Net research runner's 1 mm grid contract.
ISOTROPIC_TOLERANCE_MM = 1e-3
REGIONS = (
    ("WT", "Whole tumor", (1, 2, 4)),
    ("TC", "Tumor core", (1, 4)),
    ("ET", "Enhancing tumor", (4,)),
)


def _inspect_sequence(path: Path, role: str) -> dict:
    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError(f"{role} must be a NIfTI file (.nii or .nii.gz)")
    try:
        metadata = inspect_scan(path)
        image = nib.load(path)
        affine = np.asarray(metadata["affine"])
        linear = affine[:3, :3]
        if not np.allclose(linear.T @ linear, np.eye(3), atol=ISOTROPIC_TOLERANCE_MM, rtol=0):
            raise ValueError(f"{role} requires an orthogonal 1 mm isotropic affine")
        if not np.allclose(image.header.get_zooms()[:3], (1, 1, 1), atol=ISOTROPIC_TOLERANCE_MM, rtol=0):
            raise ValueError(f"{role} requires 1 mm isotropic voxel spacing")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            model_values = image.get_fdata(dtype=np.float32, caching="unchanged")
        if not np.isfinite(model_values).all() or not np.any(model_values):
            raise ValueError(f"{role} requires finite, nonempty float32 input for the model")
        return metadata
    except (nib.filebasedimages.ImageFileError, OSError, EOFError, KeyError, zlib.error) as error:
        raise ValueError(f"Cannot read {role} NIfTI: {error}") from error


def inspect_tumor_inputs(inputs: dict[str, Path]) -> dict[str, dict]:
    """Inspect four operator-identified MRI sequences already on the same 1 mm grid."""
    if set(inputs) != set(SEQUENCES):
        raise ValueError("Tumor input requires exactly four sequences: t1n, t1c, t2w, t2f")

    paths = {}
    identities = set()
    for channel in SEQUENCES:
        try:
            path = Path(inputs[channel]).resolve(strict=True)
            stat = path.stat()
            if not path.is_file():
                raise ValueError(f"{channel} must be a file")
        except (OSError, RuntimeError) as error:
            raise ValueError(f"Cannot resolve {channel} file: {error}") from error
        identity = (stat.st_dev, stat.st_ino)
        if path in paths.values() or identity in identities:
            raise ValueError("Tumor inputs must be four distinct files")
        paths[channel] = path
        identities.add(identity)

    result = {}
    for channel in SEQUENCES:
        try:
            metadata = _inspect_sequence(paths[channel], channel)
        except ValueError as error:
            raise ValueError(f"Invalid {channel}: {error}") from error
        if channel != SEQUENCES[0]:
            reference = result[SEQUENCES[0]]
            if metadata["shape"] != reference["shape"] or not np.allclose(
                metadata["affine"], reference["affine"], atol=AFFINE_TOLERANCE_MM, rtol=0
            ):
                raise ValueError(f"{channel} grid does not match t1n shape and affine")
        result[channel] = metadata
    return result


def _load_grid_labels(path: Path, reference: dict, role: str, allowed: set[int]) -> np.ndarray:
    """Load a categorical output, including a valid all-background segmentation."""
    try:
        image = nib.load(path)
        if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
            raise ValueError(f"{role} must be a NIfTI image")
        if image.header["sform_code"] == 0 and image.header["qform_code"] == 0:
            raise ValueError(f"{role} must declare a physical spatial transform")
        if image.header.get_xyzt_units()[0] != "mm":
            raise ValueError(f"{role} must declare millimeter spatial units")
        if list(image.shape) != reference["shape"] or not np.allclose(
            image.affine, reference["affine"], atol=AFFINE_TOLERANCE_MM, rtol=0
        ):
            raise ValueError(f"{role} grid does not match the MRI shape and affine")

        data = np.asanyarray(image.dataobj)
        if data.dtype.kind not in "iuf" or not np.isfinite(data).all():
            raise ValueError(f"{role} must contain finite real-valued labels")
        values = np.unique(data)
        if np.any(values < 0) or np.any(values != np.rint(values)):
            raise ValueError(f"{role} must contain nonnegative integer labels")
        if not set(map(int, values)).issubset(allowed):
            raise ValueError(f"{role} contains unsupported label IDs")
        return data.astype(np.uint8, copy=False)
    except (nib.filebasedimages.ImageFileError, OSError, EOFError, KeyError, zlib.error) as error:
        raise ValueError(f"Cannot read {role} NIfTI: {error}") from error


def measure_tumor_segmentation(
    reference_path: Path, segmentation_path: Path, raw_path: Path
) -> list[dict]:
    """Verify the raw-to-canonical map and measure overlapping WT, TC, ET regions."""
    reference = _inspect_sequence(Path(reference_path), "Reference MRI")
    canonical = _load_grid_labels(Path(segmentation_path), reference, "Canonical segmentation", {0, 1, 2, 4})
    raw = _load_grid_labels(Path(raw_path), reference, "Raw segmentation", {0, 1, 2, 3})
    if not np.array_equal(canonical, np.array([0, 2, 1, 4], dtype=np.uint8)[raw]):
        raise ValueError("Canonical segmentation does not match the raw nnU-Net label remap")

    counts = np.bincount(canonical.ravel(), minlength=5)
    measurements = []
    for region_id, name, labels in REGIONS:
        count = sum(int(counts[label]) for label in labels)
        measurements.append({
            "id": region_id,
            "name": name,
            "labels": list(labels),
            "voxel_count": count,
            "volume_ml": count * reference["voxel_volume_mm3"] / 1000,
        })
    return measurements
