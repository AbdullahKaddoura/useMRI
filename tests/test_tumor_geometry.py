import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from mri_lab.tumor_geometry import inspect_tumor_inputs, measure_tumor_segmentation


CHANNELS = ("t1n", "t1c", "t2w", "t2f")
AFFINE = np.array(
    [[0, -1, 0, 11], [-1, 0, 0, -18], [0, 0, 1, 23], [0, 0, 0, 1]], dtype=float
)
SHAPE = (4, 5, 6)


def write_nifti(root: Path, name: str, data: np.ndarray, affine=AFFINE, unit="mm") -> Path:
    path = root / name
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units(unit)
    nib.save(image, path)
    return path


@pytest.fixture
def scans(tmp_path: Path) -> dict[str, Path]:
    return {
        channel: write_nifti(tmp_path, f"{channel}.nii" if i == 0 else f"{channel}.nii.gz",
                             np.full(SHAPE, i + 1, dtype=np.float32))
        for i, channel in enumerate(CHANNELS)
    }


def test_inspect_valid_four_rotated_reflected_inputs(scans: dict[str, Path]) -> None:
    # Sequence order is canonical even if uploaded in another order.
    result = inspect_tumor_inputs(dict(reversed(list(scans.items()))))
    assert list(result) == list(CHANNELS)
    for metadata in result.values():
        assert metadata["shape"] == list(SHAPE)
        assert metadata["orientation"] == "PLS"
        assert metadata["unit"] == "mm"
        assert metadata["voxel_volume_mm3"] == pytest.approx(1.0)
        np.testing.assert_array_equal(metadata["affine"], AFFINE)
    json.dumps(result, allow_nan=False)


def test_missing_or_unknown_sequence_rejected(scans: dict[str, Path]) -> None:
    scans.pop("t1c")
    with pytest.raises(ValueError, match="exactly four"):
        inspect_tumor_inputs(scans)
    scans["t1"] = scans["t1n"]
    with pytest.raises(ValueError, match="exactly four"):
        inspect_tumor_inputs(scans)


def test_duplicate_resolved_file_rejected(tmp_path: Path, scans: dict[str, Path]) -> None:
    alias = tmp_path / "alias.nii.gz"
    alias.symlink_to(scans["t2w"])
    scans["t2f"] = alias
    with pytest.raises(ValueError, match="distinct files"):
        inspect_tumor_inputs(scans)


def test_missing_or_non_nifti_file_rejected(tmp_path: Path, scans: dict[str, Path]) -> None:
    scans["t2f"] = tmp_path / "missing.nii.gz"
    with pytest.raises(ValueError, match="resolve t2f"):
        inspect_tumor_inputs(scans)
    bad = tmp_path / "image.txt"
    bad.write_text("not NIfTI")
    scans["t2f"] = bad
    with pytest.raises(ValueError, match="NIfTI file"):
        inspect_tumor_inputs(scans)


def test_corrupt_gzip_rejected(tmp_path: Path, scans: dict[str, Path]) -> None:
    bad = tmp_path / "corrupt.nii.gz"
    bad.write_bytes(b"\x1f\x8b\x08\x00" * 100)
    scans["t2f"] = bad
    with pytest.raises(ValueError, match="t2f"):
        inspect_tumor_inputs(scans)


@pytest.mark.parametrize(
    "data,unit,reason",
    [
        (np.ones((4, 5, 6, 1), dtype=np.float32), "mm", "three-dimensional"),
        (np.ones(SHAPE, dtype=np.float32), "unknown", "millimeter"),
        (np.full(SHAPE, np.nan, dtype=np.float32), "mm", "finite"),
        (np.zeros(SHAPE, dtype=np.float32), "mm", "nonzero"),
    ],
)
def test_invalid_input_volume_rejected(tmp_path: Path, scans: dict[str, Path], data, unit, reason) -> None:
    scans["t2w"] = write_nifti(tmp_path, "invalid.nii.gz", data, unit=unit)
    with pytest.raises(ValueError, match=reason):
        inspect_tumor_inputs(scans)


def test_input_requires_physical_transform(scans: dict[str, Path]) -> None:
    path = scans["t2f"]
    image = nib.load(path)
    image.set_qform(None, code=0)
    image.set_sform(None, code=0)
    nib.save(image, path)
    with pytest.raises(ValueError, match="physical spatial transform"):
        inspect_tumor_inputs(scans)


@pytest.mark.parametrize("kind", ["translated", "shape", "anisotropic", "sheared"])
def test_incompatible_input_geometry(tmp_path: Path, scans: dict[str, Path], kind: str) -> None:
    affine = AFFINE.copy()
    data = np.ones(SHAPE, dtype=np.float32)
    if kind == "translated":
        affine[0, 3] += 0.001
    elif kind == "shape":
        data = data[:-1]
    elif kind == "anisotropic":
        affine[2, 2] = 2
    else:
        affine[0, 0] = 0.2
    scans["t1c"] = write_nifti(tmp_path, f"{kind}.nii.gz", data, affine=affine)
    with pytest.raises(ValueError, match="grid|isotropic"):
        inspect_tumor_inputs(scans)


def test_small_affine_rounding_is_accepted(tmp_path: Path, scans: dict[str, Path]) -> None:
    rounded = AFFINE.copy()
    rounded[0, 3] += 0.00001
    scans["t1c"] = write_nifti(tmp_path, "rounded.nii.gz", np.ones(SHAPE, dtype=np.float32), rounded)
    assert len(inspect_tumor_inputs(scans)) == 4


@pytest.fixture
def masks(tmp_path: Path) -> tuple[np.ndarray, Path, Path]:
    # nnU-Net raw 1=edema, 2=tumor core without enhancement, 3=enhancing.
    raw = np.zeros(SHAPE, dtype=np.uint8)
    raw.flat[:4] = 1
    raw.flat[4:7] = 2
    raw.flat[7:9] = 3
    canonical = np.zeros_like(raw)
    canonical.flat[:4] = 2
    canonical.flat[4:7] = 1
    canonical.flat[7:9] = 4
    return raw, write_nifti(tmp_path, "canonical.nii.gz", canonical), write_nifti(tmp_path, "raw.nii.gz", raw)


def test_exact_nested_region_measurement(scans: dict[str, Path], masks) -> None:
    _, canonical_path, raw_path = masks
    result = measure_tumor_segmentation(scans["t1n"], canonical_path, raw_path)
    assert [row["id"] for row in result] == ["WT", "TC", "ET"]
    assert [row["name"] for row in result] == ["Whole tumor", "Tumor core", "Enhancing tumor"]
    assert [row["labels"] for row in result] == [[1, 2, 4], [1, 4], [4]]
    assert [row["voxel_count"] for row in result] == [9, 5, 2]
    assert [row["volume_ml"] for row in result] == pytest.approx([.009, .005, .002])
    json.dumps(result, allow_nan=False)


def test_empty_foreground_has_zero_valid_measurements(tmp_path: Path, scans: dict[str, Path]) -> None:
    canonical = write_nifti(tmp_path, "empty-canonical.nii.gz", np.zeros(SHAPE, dtype=np.uint8))
    raw = write_nifti(tmp_path, "empty-raw.nii.gz", np.zeros(SHAPE, dtype=np.uint8))
    result = measure_tumor_segmentation(scans["t1n"], canonical, raw)
    assert [row["voxel_count"] for row in result] == [0, 0, 0]
    assert [row["volume_ml"] for row in result] == [0., 0., 0.]


@pytest.mark.parametrize("role,value,reason", [
    ("canonical", -1, "nonnegative integer"),
    ("canonical", 1.5, "nonnegative integer"),
    ("canonical", 3, "unsupported"),
    ("canonical", np.nan, "finite"),
    ("raw", 4, "unsupported"),
])
def test_invalid_output_labels(tmp_path: Path, scans: dict[str, Path], masks, role, value, reason) -> None:
    _, canonical_path, raw_path = masks
    data = np.zeros(SHAPE, dtype=np.float32)
    data.flat[0] = value
    bad = write_nifti(tmp_path, "bad-output.nii.gz", data)
    if role == "canonical":
        canonical_path = bad
    else:
        raw_path = bad
    with pytest.raises(ValueError, match=reason):
        measure_tumor_segmentation(scans["t1n"], canonical_path, raw_path)


def test_wrong_remap_rejected(tmp_path: Path, scans: dict[str, Path], masks) -> None:
    raw, _, raw_path = masks
    # Valid canonical labels but swapped core/edema assignments.
    wrong = raw.copy()
    wrong[wrong == 3] = 4
    canonical_path = write_nifti(tmp_path, "wrong-remap.nii.gz", wrong)
    with pytest.raises(ValueError, match="raw nnU-Net label remap"):
        measure_tumor_segmentation(scans["t1n"], canonical_path, raw_path)


@pytest.mark.parametrize("role,kind", [("canonical", "moved"), ("raw", "shape"), ("raw", "units")])
def test_invalid_segmentation_grid(tmp_path: Path, scans: dict[str, Path], masks, role, kind) -> None:
    _, canonical_path, raw_path = masks
    data = np.zeros(SHAPE, dtype=np.uint8)
    affine = AFFINE.copy()
    unit = "mm"
    if kind == "moved":
        affine[0, 3] += 1
    elif kind == "shape":
        data = data[:-1]
    else:
        unit = "unknown"
    bad = write_nifti(tmp_path, "bad-grid.nii.gz", data, affine=affine, unit=unit)
    if role == "canonical":
        canonical_path = bad
    else:
        raw_path = bad
    with pytest.raises(ValueError, match="grid|millimeter"):
        measure_tumor_segmentation(scans["t1n"], canonical_path, raw_path)
