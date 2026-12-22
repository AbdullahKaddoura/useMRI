"""Validate native-space NIfTI geometry and measure categorical segmentations."""

from pathlib import Path
import zlib

import nibabel as nib
import numpy as np


# Allow minor header rounding differences, but also compare physical origins.
_AFFINE_TOLERANCE_MM = 1e-4


def _load_volume(path: Path, kind: str) -> tuple[np.ndarray, np.ndarray, float]:
    try:
        image = nib.load(path)
        if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
            raise ValueError(f"{kind} must be a NIfTI image (.nii or .nii.gz)")
        if len(image.shape) != 3 or any(size <= 0 for size in image.shape):
            raise ValueError(f"{kind} must be a nonempty three-dimensional volume")

        spatial_unit, _ = image.header.get_xyzt_units()
        if spatial_unit != "mm":
            raise ValueError(
                f"{kind} must declare millimeter spatial units; found {spatial_unit!r}"
            )
        if image.header["sform_code"] == 0 and image.header["qform_code"] == 0:
            raise ValueError(f"{kind} must declare a physical spatial transform")

        affine = np.asarray(image.affine, dtype=np.float64)
        if (
            affine.shape != (4, 4)
            or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        ):
            raise ValueError(f"{kind} has an invalid physical affine")
        voxel_volume = float(abs(np.linalg.det(affine[:3, :3])))
        if not np.isfinite(voxel_volume) or voxel_volume <= 0:
            raise ValueError(f"{kind} has a singular or invalid physical affine")

        values = np.asanyarray(image.dataobj)
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError(f"{kind} must contain finite real-valued voxels")
        if not np.any(values):
            raise ValueError(f"{kind} contains no nonzero voxels")
        return values, affine, voxel_volume
    except (nib.filebasedimages.ImageFileError, OSError, EOFError, KeyError, zlib.error) as exc:
        raise ValueError(f"Cannot read {kind} as NIfTI: {exc}") from exc


def inspect_scan(path: Path) -> dict:
    """Inspect geometric validity. T1 weighting and body region are user declared."""
    values, affine, voxel_volume = _load_volume(path, "Scan")
    return {
        "shape": list(values.shape),
        "affine": affine.tolist(),
        "voxel_volume_mm3": voxel_volume,
        "orientation": "".join(nib.aff2axcodes(affine)),
        "unit": "mm",
    }


def measure_segmentation(
    scan_path: Path, labels_path: Path, labels: dict[int, str]
) -> list[dict]:
    """Measure each supported foreground class on the original scan's voxel grid."""
    scan = inspect_scan(scan_path)
    mask, affine, _ = _load_volume(labels_path, "Segmentation")
    if list(mask.shape) != scan["shape"] or not np.allclose(
        affine, scan["affine"], atol=_AFFINE_TOLERANCE_MM, rtol=0
    ):
        raise ValueError("Segmentation grid does not match the scan's shape and affine")

    if any(type(label) is not int or label < 0 for label in labels):
        raise ValueError("Supported label IDs must be nonnegative integers")
    foreground = {label: name for label, name in labels.items() if label != 0}
    values, counts = np.unique(mask, return_counts=True)
    if np.any(values < 0) or np.any(values != np.rint(values)):
        raise ValueError("Segmentation must contain nonnegative integer labels")
    frequencies = {int(value): int(count) for value, count in zip(values, counts)}
    unknown = sorted(set(frequencies) - ({0} | foreground.keys()))
    if unknown:
        raise ValueError(f"Segmentation contains unsupported label IDs: {unknown}")

    return [
        {
            "id": label,
            "name": name,
            "voxel_count": frequencies.get(label, 0),
            "volume_ml": frequencies.get(label, 0) * scan["voxel_volume_mm3"] / 1000,
        }
        for label, name in sorted(foreground.items())
    ]
