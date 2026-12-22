"""Numerical tests for BraTS SSA evaluation without using real annotations."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from mri_lab.tumor_evaluation import evaluate_tumor, main


def write_mask(path: Path, data: np.ndarray, affine=None, unit="mm") -> Path:
    image = nib.Nifti1Image(data, np.eye(4) if affine is None else affine)
    image.header.set_xyzt_units(unit)
    nib.save(image, path)
    return path


def test_exact_segmentation_matches_distinct_reference_codes(tmp_path):
    reference = np.zeros((5, 5, 5), dtype=np.uint8)
    reference[0, 0, :2] = 1
    reference[1, 0, :3] = 2
    reference[2, 0, :4] = 3
    prediction = reference.copy()
    prediction[prediction == 3] = 4
    ref_path = write_mask(tmp_path / "reference.nii.gz", reference)
    pred_path = write_mask(tmp_path / "prediction.nii.gz", prediction)
    result = evaluate_tumor(ref_path, pred_path)

    for region, count in {"ET": 4, "TC": 6, "WT": 9}.items():
        metrics = result["regions"][region]
        assert metrics["dice"] == 1.0
        assert metrics["hd95_mm"] == 0.0
        assert metrics["reference_voxel_count"] == count
        assert metrics["prediction_voxel_count"] == count
        assert metrics["reference_volume_ml"] == pytest.approx(count / 1000)
        assert metrics["prediction_volume_ml"] == pytest.approx(count / 1000)
        assert metrics["volume_error_ml"] == metrics["relative_volume_error_percent"] == 0


def test_translated_region_dice_and_distances_with_anisotropic_rotated_grid(tmp_path):
    # Two intersecting pairs of voxels, each one step apart along the first voxel axis.
    # Affine is rotated and reflected, with 2 mm first axis and 24 mm³ voxels.
    affine = np.array([[0, -3, 0, 10], [-2, 0, 0, 20], [0, 0, 4, 30], [0, 0, 0, 1]], dtype=float)
    reference = np.zeros((5, 5, 5), dtype=np.uint8)
    reference[1:3, 2, 2] = 3
    prediction = np.zeros_like(reference)
    prediction[2:4, 2, 2] = 4
    ref_path = write_mask(tmp_path / "reference.nii.gz", reference, affine)
    pred_path = write_mask(tmp_path / "prediction.nii.gz", prediction, affine)
    result = evaluate_tumor(ref_path, pred_path)

    assert result["voxel_volume_mm3"] == pytest.approx(24)
    for metrics in result["regions"].values():
        assert metrics["dice"] == 0.5
        assert metrics["hd95_mm"] == 2.0
        assert metrics["reference_volume_ml"] == pytest.approx(0.048)
        assert metrics["prediction_volume_ml"] == pytest.approx(0.048)


def test_world_distance_with_sheared_affine(tmp_path):
    affine = np.array([[1, 2, 0, 0], [0, 1, 0, 0], [0, 0, 3, 0], [0, 0, 0, 1]], dtype=float)
    reference = np.zeros((3, 3, 3), dtype=np.uint8)
    prediction = np.zeros_like(reference)
    reference[0, 0, 0] = 3
    prediction[1, 1, 0] = 4
    result = evaluate_tumor(
        write_mask(tmp_path / "reference.nii.gz", reference, affine),
        write_mask(tmp_path / "prediction.nii.gz", prediction, affine),
    )
    assert result["regions"]["ET"]["dice"] == 0
    assert result["regions"]["ET"]["hd95_mm"] == pytest.approx(np.sqrt(10))
    assert result["regions"]["ET"]["reference_volume_ml"] == pytest.approx(0.003)


def test_empty_regions_and_volume_error(tmp_path):
    reference = np.zeros((3, 3, 3), dtype=np.uint8)
    prediction = np.zeros_like(reference)
    ref_path = write_mask(tmp_path / "reference.nii.gz", reference)
    pred_path = write_mask(tmp_path / "prediction.nii.gz", prediction)
    for metrics in evaluate_tumor(ref_path, pred_path)["regions"].values():
        assert metrics["dice"] is None
        assert metrics["hd95_mm"] is None
        assert metrics["relative_volume_error_percent"] is None
        assert metrics["volume_error_ml"] == 0

    prediction[1, 1, 1] = 4
    write_mask(pred_path, prediction)
    et = evaluate_tumor(ref_path, pred_path)["regions"]["ET"]
    assert et["dice"] == 0
    assert et["hd95_mm"] is None
    assert et["relative_volume_error_percent"] is None
    assert et["volume_error_ml"] == pytest.approx(0.001)

    prediction[:] = 0
    reference[1, 1, 1] = 3
    write_mask(ref_path, reference)
    write_mask(pred_path, prediction)
    et = evaluate_tumor(ref_path, pred_path)["regions"]["ET"]
    assert et["dice"] == 0
    assert et["hd95_mm"] is None
    assert et["relative_volume_error_percent"] == -100
    assert et["volume_error_ml"] == pytest.approx(-0.001)
    assert et["absolute_volume_error_ml"] == pytest.approx(0.001)


@pytest.mark.parametrize("bad_value", [3, 5, -1, 1.25, np.nan])
def test_invalid_prediction_labels(tmp_path, bad_value):
    reference = np.zeros((3, 3, 3), dtype=np.uint8)
    prediction = np.full(reference.shape, bad_value, dtype=np.float32)
    with pytest.raises(ValueError, match="label"):
        evaluate_tumor(
            write_mask(tmp_path / "reference.nii.gz", reference),
            write_mask(tmp_path / "prediction.nii.gz", prediction),
        )


def test_reference_rejects_prediction_label(tmp_path):
    reference = np.full((3, 3, 3), 4, dtype=np.uint8)
    with pytest.raises(ValueError, match="Reference contains unsupported"):
        evaluate_tumor(
            write_mask(tmp_path / "reference.nii.gz", reference),
            write_mask(tmp_path / "prediction.nii.gz", np.zeros_like(reference)),
        )


def test_rejects_mismatched_shape_affine_and_wrong_units(tmp_path):
    reference = np.zeros((3, 3, 3), dtype=np.uint8)
    ref_path = write_mask(tmp_path / "reference.nii.gz", reference)
    pred_path = tmp_path / "prediction.nii.gz"
    for shape in [(3, 3, 2), (3, 3, 3, 1)]:
        with pytest.raises(ValueError, match="grid|three-dimensional"):
            evaluate_tumor(ref_path, write_mask(pred_path, np.zeros(shape, dtype=np.uint8)))
    with pytest.raises(ValueError, match="grid"):
        evaluate_tumor(ref_path, write_mask(pred_path, reference, np.diag([-1, 1, 1, 1])))
    with pytest.raises(ValueError, match="millimeter"):
        evaluate_tumor(ref_path, write_mask(pred_path, reference, unit="meter"))


def test_explicit_unit_assumption_only_for_one_mm_isotropic_grid(tmp_path):
    reference = np.zeros((3, 3, 3), dtype=np.uint8)
    prediction = np.zeros_like(reference)
    ref_path = write_mask(tmp_path / "reference.nii.gz", reference, unit="unknown")
    pred_path = write_mask(tmp_path / "prediction.nii.gz", prediction, unit="unknown")
    with pytest.raises(ValueError, match="unknown"):
        evaluate_tumor(ref_path, pred_path)
    result = evaluate_tumor(ref_path, pred_path, assume_mm=True)
    assert result["unit_basis"]["reference"].startswith("millimeters assumed")
    assert result["unit_basis"]["prediction"].startswith("millimeters assumed")
    write_mask(pred_path, prediction, np.diag([2, 1, 1, 1]), unit="unknown")
    with pytest.raises(ValueError, match="1 mm grid"):
        evaluate_tumor(ref_path, pred_path, assume_mm=True)


def test_cli_writes_json_and_preserves_existing_files(tmp_path):
    values = np.zeros((3, 3, 3), dtype=np.uint8)
    ref_path = write_mask(tmp_path / "reference.nii.gz", values)
    pred_path = write_mask(tmp_path / "prediction.nii.gz", values)
    output = tmp_path / "metrics.json"
    args = [str(ref_path), str(pred_path), "--output", str(output)]
    assert main(args) == 0
    assert json.loads(output.read_text())["regions"]["ET"]["dice"] is None
    assert main(args) == 1
    assert json.loads(output.read_text())["regions"]["ET"]["dice"] is None
