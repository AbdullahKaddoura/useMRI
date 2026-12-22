import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from mri_lab.geometry import inspect_scan, measure_segmentation


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        # Rotated and reflected anisotropic grid. Physical voxel volume = 2*3*4 mm³.
        self.affine = np.array(
            [[0, -3, 0, 11], [-2, 0, 0, -18], [0, 0, 4, 23], [0, 0, 0, 1]],
            dtype=float,
        )
        self.scan = self.write("scan", np.ones((4, 5, 6), dtype=np.float32))
        self.mask = np.zeros((4, 5, 6), dtype=np.int16)
        self.mask[0, :2, :3] = 1
        self.mask[1, :2, :2] = 2
        self.labels = {0: "Background", 1: "Region A", 2: "Region B", 3: "Absent"}

    def write(self, name, data, affine=None, unit="mm"):
        path = self.root / f"{name}.nii.gz"
        image = nib.Nifti1Image(data, self.affine if affine is None else affine)
        image.header.set_xyzt_units(unit)
        nib.save(image, path)
        return path

    def test_anisotropic_reflected_affine_and_measurements(self):
        scan = inspect_scan(self.scan)
        self.assertEqual(scan["shape"], [4, 5, 6])
        self.assertEqual(scan["orientation"], "PLS")
        self.assertEqual(scan["unit"], "mm")
        self.assertAlmostEqual(scan["voxel_volume_mm3"], 24.0)
        np.testing.assert_array_equal(scan["affine"], self.affine)
        self.assertLess(np.linalg.det(self.affine[:3, :3]), 0)

        mask_path = self.write("mask", self.mask)
        results = measure_segmentation(self.scan, mask_path, self.labels)
        self.assertEqual([row["id"] for row in results], [1, 2, 3])
        self.assertEqual([row["name"] for row in results], ["Region A", "Region B", "Absent"])
        self.assertEqual([row["voxel_count"] for row in results], [6, 4, 0])
        np.testing.assert_allclose([row["volume_ml"] for row in results], [0.144, 0.096, 0])
        json.dumps({"scan": scan, "results": results}, allow_nan=False)

    def test_scan_rejects_wrong_shape_missing_units_and_empty_values(self):
        cases = [
            (np.ones((4, 5, 6, 1), dtype=np.float32), "mm", "three-dimensional"),
            (np.ones((4, 5, 6), dtype=np.float32), "unknown", "millimeter"),
            (np.ones((4, 5, 6), dtype=np.float32), "meter", "millimeter"),
            (np.zeros((4, 5, 6), dtype=np.float32), "mm", "nonzero"),
            (np.full((4, 5, 6), np.nan, dtype=np.float32), "mm", "finite"),
        ]
        for index, (data, unit, error) in enumerate(cases):
            with self.subTest(error=error):
                path = self.write(f"bad_scan{index}", data, unit=unit)
                with self.assertRaisesRegex(ValueError, error):
                    inspect_scan(path)

    def test_missing_spatial_transform_is_rejected(self):
        image = nib.load(self.scan)
        image.set_qform(None, code=0)
        image.set_sform(None, code=0)
        nib.save(image, self.scan)
        with self.assertRaisesRegex(ValueError, "physical spatial transform"):
            inspect_scan(self.scan)

    def test_singular_affine_is_rejected(self):
        image = nib.load(self.scan)
        singular = self.affine.copy()
        singular[2, :3] = 0
        image.set_sform(singular, code=1)
        nib.save(image, self.scan)
        with self.assertRaisesRegex(ValueError, "singular"):
            inspect_scan(self.scan)

    def test_mismatched_grid_rejected(self):
        moved = self.affine.copy()
        moved[0, 3] += 2
        paths = [
            self.write("moved_mask", self.mask, affine=moved),
            self.write("short_mask", self.mask[:-1]),
        ]
        for path in paths:
            with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, "grid"):
                measure_segmentation(self.scan, path, self.labels)

    def test_header_rounding_is_accepted(self):
        rounded = self.affine.copy()
        rounded[0, 3] += 0.00001
        path = self.write("rounded_mask", self.mask, affine=rounded)
        self.assertEqual(measure_segmentation(self.scan, path, self.labels)[0]["voxel_count"], 6)

    def test_invalid_label_values_rejected(self):
        for index, (value, error) in enumerate(
            [(-1, "nonnegative integer"), (1.5, "nonnegative integer"), (9, "unsupported"), (np.nan, "finite")]
        ):
            with self.subTest(value=value):
                data = self.mask.astype(np.float32)
                data[0, 0, 0] = value
                path = self.write(f"bad_mask{index}", data)
                with self.assertRaisesRegex(ValueError, error):
                    measure_segmentation(self.scan, path, self.labels)

    def test_empty_foreground_rejected(self):
        path = self.write("empty_mask", np.zeros_like(self.mask))
        with self.assertRaisesRegex(ValueError, "nonzero"):
            measure_segmentation(self.scan, path, self.labels)


if __name__ == "__main__":
    unittest.main()
