"""Evaluate native-grid BraTS SSA masks against a predicted tumor segmentation."""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, generate_binary_structure
from scipy.spatial import cKDTree


_REGION_IDS = {
    "ET": {"reference": (3,), "prediction": (4,)},
    "TC": {"reference": (1, 3), "prediction": (1, 4)},
    "WT": {"reference": (1, 2, 3), "prediction": (1, 2, 4)},
}


def _load_mask(
    path: Path, role: str, allowed_ids: set[int], assume_mm: bool
) -> tuple[np.ndarray, np.ndarray, str]:
    try:
        image = nib.load(path)
        if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
            raise ValueError(f"{role} must be a NIfTI image")
        if len(image.shape) != 3 or any(size <= 0 for size in image.shape):
            raise ValueError(f"{role} must be a nonempty three-dimensional volume")
        if image.header["sform_code"] == 0 and image.header["qform_code"] == 0:
            raise ValueError(f"{role} must declare a physical spatial transform")

        affine = np.asarray(image.affine, dtype=np.float64)
        if (
            affine.shape != (4, 4)
            or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or np.linalg.matrix_rank(affine[:3, :3]) != 3
        ):
            raise ValueError(f"{role} has an invalid or singular affine")

        unit, _ = image.header.get_xyzt_units()
        unit_basis = "declared millimeters"
        if unit == "unknown" and assume_mm:
            linear = affine[:3, :3]
            if not np.allclose(linear.T @ linear, np.eye(3), atol=1e-4, rtol=0):
                raise ValueError(f"{role} has unknown units and is not on an orthogonal 1 mm grid")
            unit_basis = "millimeters assumed from documented BraTS SSA 1 mm isotropic grid"
        elif unit != "mm":
            raise ValueError(f"{role} must declare millimeter spatial units; found {unit!r}")

        values = np.asanyarray(image.dataobj)
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError(f"{role} must contain finite integer labels")
        unique = np.unique(values)
        if np.any(unique != np.rint(unique)) or np.any(unique < 0):
            raise ValueError(f"{role} must contain nonnegative integer labels")
        unknown = sorted(set(map(int, unique)) - allowed_ids)
        if unknown:
            raise ValueError(f"{role} contains unsupported label IDs: {unknown}")
        return values, affine, unit_basis
    except (nib.filebasedimages.ImageFileError, OSError, EOFError, KeyError, zlib.error) as error:
        raise ValueError(f"Cannot read {role} NIfTI: {error}") from error


def _hd95_mm(reference: np.ndarray, prediction: np.ndarray, linear: np.ndarray) -> float:
    """Pooled bidirectional 95th percentile between surface voxel centers in world mm.

    A surface voxel has at least one of its six face neighbors outside its region.
    Unlike a distance transform using axis spacing, the world-coordinate nearest-
    neighbor calculation handles rotated, reflected, anisotropic, and sheared grids.
    """
    neighborhood = generate_binary_structure(3, 1)
    reference_surface = reference & ~binary_erosion(reference, structure=neighborhood)
    prediction_surface = prediction & ~binary_erosion(prediction, structure=neighborhood)
    # The common affine translation cancels in distances on this shared grid.
    reference_points = np.argwhere(reference_surface) @ linear.T
    prediction_points = np.argwhere(prediction_surface) @ linear.T
    reference_distances = cKDTree(prediction_points).query(reference_points)[0]
    prediction_distances = cKDTree(reference_points).query(prediction_points)[0]
    return float(np.percentile(np.concatenate([reference_distances, prediction_distances]), 95))


def evaluate_tumor(
    reference_path: Path, prediction_path: Path, *, assume_mm: bool = False
) -> dict:
    """Compare SSA reference labels 0/1/2/3 with prediction labels 0/1/2/4."""
    reference, affine, reference_units = _load_mask(
        reference_path, "Reference", {0, 1, 2, 3}, assume_mm
    )
    prediction, prediction_affine, prediction_units = _load_mask(
        prediction_path, "Prediction", {0, 1, 2, 4}, assume_mm
    )
    if reference.shape != prediction.shape or not np.allclose(
        affine, prediction_affine, atol=1e-4, rtol=0
    ):
        raise ValueError("Prediction grid does not match the reference's shape and affine")

    voxel_volume_mm3 = float(abs(np.linalg.det(affine[:3, :3])))
    if not np.isfinite(voxel_volume_mm3) or voxel_volume_mm3 <= 0:
        raise ValueError("Physical voxel volume must be finite and positive")
    regions = {}
    for region, ids in _REGION_IDS.items():
        reference_region = np.isin(reference, ids["reference"])
        prediction_region = np.isin(prediction, ids["prediction"])
        reference_count = int(np.count_nonzero(reference_region))
        prediction_count = int(np.count_nonzero(prediction_region))
        total = reference_count + prediction_count
        intersection = int(np.count_nonzero(reference_region & prediction_region))
        volume_error_ml = (prediction_count - reference_count) * voxel_volume_mm3 / 1000
        regions[region] = {
            "dice": 2 * intersection / total if total else None,
            "hd95_mm": _hd95_mm(reference_region, prediction_region, affine[:3, :3])
            if reference_count and prediction_count
            else None,
            "reference_voxel_count": reference_count,
            "prediction_voxel_count": prediction_count,
            "reference_volume_ml": reference_count * voxel_volume_mm3 / 1000,
            "prediction_volume_ml": prediction_count * voxel_volume_mm3 / 1000,
            "volume_error_ml": volume_error_ml,
            "absolute_volume_error_ml": abs(volume_error_ml),
            "relative_volume_error_percent": 100 * (prediction_count - reference_count) / reference_count
            if reference_count
            else None,
        }

    return {
        "shape": list(reference.shape),
        "affine": affine.tolist(),
        "voxel_volume_mm3": voxel_volume_mm3,
        "unit": "mm",
        "unit_basis": {"reference": reference_units, "prediction": prediction_units},
        "region_label_ids": _REGION_IDS,
        "hd95_definition": "95th percentile of pooled bidirectional nearest-neighbor Euclidean distances in world millimeters between six-neighbor surface voxel centers",
        "empty_region_semantics": "Dice is null when both regions are absent and zero when only one is absent; HD95 is null if either region is absent",
        "regions": regions,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--assume-mm",
        action="store_true",
        help="Allow missing spatial units only for a documented 1 mm isotropic BraTS SSA grid",
    )
    args = parser.parse_args(argv)
    try:
        result = evaluate_tumor(args.reference, args.prediction, assume_mm=args.assume_mm)
        with args.output.open("x") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except (ValueError, OSError) as error:
        print(f"tumor evaluation: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
