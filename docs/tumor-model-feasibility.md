# Brain tumor segmentation feasibility

Research and saved date: 21 December 2026 (Asia/Dubai).

## Decision

Use a pretrained MONAI BraTS model for a second, independent backend adapter after the anatomical segmentation workflow is working. The next step is a one-case, local CPU inference spike with an external annotated dataset and numerical evaluation. This is a research feature for inspecting image-derived regions.

This document verifies upstream files, versions, requirements, and download metadata only. No inference, installation, or evaluation was performed.

## Model and artifact contract

The official MONAI-hosted [BraTS MRI segmentation bundle, v0.5.5](https://huggingface.co/MONAI/brats_mri_segmentation/tree/0.5.5) resolves to commit `a2fa482971ad70df6077ce5ee4f9ed5ca2ee3dc4`. Its [release refs](https://huggingface.co/api/models/MONAI/brats_mri_segmentation/refs) and [model file inventory](https://huggingface.co/api/models/MONAI/brats_mri_segmentation/tree/0.5.5/models) were retrieved directly.

| Property | Verified metadata |
|---|---|
| Architecture | 3D SegResNet, 16 initial filters, 4 input and 3 output channels |
| Checkpoint | `models/model.pt`, 18,840,620 bytes |
| Checkpoint SHA-256 | `860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae` (published LFS hash, verify after downloading) |
| Reference runtime | MONAI 1.4.0, PyTorch 2.4.0, NumPy 1.24.4 |
| Training source | BraTS 2018, 200 studies trained, 42 validated, 43 tested per MONAI's declared split |
| Official validation Dice | TC 0.8559, WT 0.9026, ET 0.7905. These are published internal validation scores, not MRI Lab results. |
| License | Apache-2.0 for software and weights, with the training dataset citation requirements in the bundle's data license |

Sources: [pinned metadata](https://huggingface.co/MONAI/brats_mri_segmentation/resolve/0.5.5/configs/metadata.json), [inference configuration](https://huggingface.co/MONAI/brats_mri_segmentation/resolve/0.5.5/configs/inference.json), [model documentation](https://huggingface.co/MONAI/brats_mri_segmentation/resolve/0.5.5/docs/README.md), [LICENSE](https://huggingface.co/MONAI/brats_mri_segmentation/resolve/0.5.5/LICENSE), [data attribution](https://huggingface.co/MONAI/brats_mri_segmentation/resolve/0.5.5/docs/data_license.txt).

### Input

One study containing four separately acquired, co-registered MRI sequences. An ordinary single T1 scan from the anatomy workflow cannot satisfy this model's contract.

| Channel index | Required sequence | Accepted public sample suffix |
|---|---|---|
| 0 | T1-weighted post-contrast (T1c/T1ce/T1Gd) | `-t1c.nii.gz` |
| 1 | T1-weighted native | `-t1n.nii.gz` |
| 2 | T2-weighted | `-t2w.nii.gz` |
| 3 | T2 FLAIR | `-t2f.nii.gz` |

The bundle requires aligned inputs at 1 mm isotropic resolution. BraTS challenge data is registered to a common anatomical space, skull-stripped and resampled. The bundled inference preprocessing loads the files and standardizes nonzero intensities channel-by-channel. It does not provide raw DICOM conversion, registration, or skull stripping. The spike accepts already preprocessed NIfTI only. Validate same 3D shape, finite intensities, nonempty image, matching affine and voxel grid, and declared sequence order. Reject mismatches and missing sequences, including ambiguously labeled uploads. A future raw MRI feature needs separately evaluated DICOM conversion, intra-study registration, skull stripping, template resampling, and inverse transforms to the original reference grid. Match semantic orientation and visually verify alignment; matching array shapes alone are insufficient. [Upstream datalist channel order](https://huggingface.co/MONAI/brats_mri_segmentation/resolve/0.5.5/scripts/prepare_datalist.py) · [BraTS 2018 preprocessing description](https://www.med.upenn.edu/sbia/brats2018/data.html).

### Output

The network predicts three overlapping region channels (sigmoid, threshold 0.5). Their anatomical definitions are nested, so ET is contained in TC, and TC is contained in WT. Independent thresholded channels can violate nesting. The official v0.5.5 postprocessor resolves that through a priority map (ET first, then TC, then WT), and writes a single uint8 NIfTI with exclusive values.

| Region | MONAI network output | Official saved label-map interpretation |
|---|---|---|
| Enhancing region (ET) | Channel 2 | value 4 |
| Core region (TC) | Channel 0 | values 1 or 4 |
| Whole region (WT) | Channel 1 | values 1, 2 or 4 |

Keep the original saved label map, then derive three aligned binary masks for evaluation, overlays, and per-region volume. Avoid argmax across the three output channels; it changes the task. Avoid summing volumes of nested masks as an overall volume. If raw channel probabilities are later exposed, record hierarchy violations and the policy for resolving them. Refer to the [official inference postprocessing](https://huggingface.co/MONAI/brats_mri_segmentation/resolve/0.5.5/configs/inference.json).

## One public annotated case

The primary source is [BraTS-Africa on TCIA](https://www.cancerimagingarchive.net/collection/brats-africa/), DOI [10.7937/v8h6-8x67](https://doi.org/10.7937/v8h6-8x67). It provides expert-reviewed annotations and preprocessed images, including co-registration, 1 mm resampling, and skull stripping. Its public processed radiology and segmentation files use CC BY 4.0. Unprocessed face-retaining data have separate controlled-access conditions and are excluded.

For a small spike, use the public processed training-case mirror [MedOtter/brats2023-ssa](https://huggingface.co/datasets/MedOtter/brats2023-ssa) at commit `76608935145af0fb74a74b68f041471aa494f0f6`. Its card identifies the 2023 SSA challenge data, declares CC BY 4.0, and links to the challenge's origin. The mirror is third-party distribution, not the MONAI training data or an official TCIA service. Confirm the case's metadata, image grids and applicable terms before inference; use the original TCIA collection if mirror provenance cannot be confirmed. Cite original dataset and repository, and preserve downstream attribution. The [TCIA data usage policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/) requires participant privacy protection and no re-identification or participant contact.

A single case can be retrieved by five files from the pinned [case directory](https://huggingface.co/datasets/MedOtter/brats2023-ssa/tree/76608935145af0fb74a74b68f041471aa494f0f6/ASNR-MICCAI-BraTS2023-SSA-Challenge-TrainingData_V2/BraTS-SSA-00002-000), aggregating 14.04 MB. Published file inventory is accessible without an account. HTTP HEAD requests for all five pinned sample files and the pinned checkpoint returned 200; file contents and hashes are still to be verified during the spike. Research case identifier: `BraTS-SSA-00002-000`.

| Suffix | SHA-256 published in file metadata |
|---|---|
| t1c | `b980aab6d6fb2e95f01e6f6c964d94a89ef32e717448e1b1c101e163219042b1` |
| t1n | `cd78460e4225a1f145756c7fcda12a517ab3d13f62c52d8b287d78310e520cf7` |
| t2w | `4d9810cd217a9504f8aa4313a0edec4a091ecb145bad09dab5b7955688639420` |
| t2f | `b7067abe232daafbf5c46c9707462edc961cdb30cb5eb445e5d4407e0da70c08` |
| seg | `cca50bf13e27815dc8ca7083ba0fa2f593d1065f644115ef0ac516190faa39f4` |

Reference label values differ between BraTS 2018 model output and BraTS 2023 SSA annotations: SSA uses 3 for enhancing region. Before scoring, confirm reference labels against the versioned dataset and its unique values (0, 1, 2, 3). Derive reference ET = label 3, TC = labels 1/3, WT = labels 1/2/3. The 2023 [BraTS-Africa challenge paper](https://arxiv.org/abs/2305.19369) defines the three compartments, and [SSA-specific implementation](https://github.com/bjayadikary/Brain-Tumor-Segmentation-in-Sub-Saharan-Africa-Adult-Glioma-Dataset) corroborates the 2023 label encoding. Unexpected labels block scoring until investigated.

The SSA cohort is a good candidate for external-domain evaluation because MONAI reports training on BraTS 2018 and the SSA challenge was introduced in 2023 with scans from six Nigerian diagnostic centers. The training-case IDs for the MONAI artifact have not been independently cross-matched. Treat this as a candidate external case and record the separation limitation. A single case validates an integration and gives case-specific metrics. A later independent cohort, frozen before evaluation, is required for any performance summary.

Required source citations for the application documentation if using the dataset:

- Adewole et al. (2024), *Expanding the Brain Tumor Segmentation (BraTS) data to include African Populations (BraTS-Africa)*, v1, The Cancer Imaging Archive, [DOI 10.7937/v8h6-8x67](https://doi.org/10.7937/v8h6-8x67).
- Retain the MONAI bundle license, and the [original BraTS citations](https://huggingface.co/MONAI/brats_mri_segmentation/resolve/0.5.5/docs/data_license.txt), including [Menze et al.](https://doi.org/10.1109/TMI.2014.2377694) and [Bakas et al.](https://doi.org/10.1038/sdata.2017.117), per the distributed license.

## Hardware feasibility

This host reports arm64 macOS and 16 GB unified memory. PyTorch's [2.4.0 release](https://pypi.org/project/torch/2.4.0/#files) publishes a CPython 3.11 macOS arm64 wheel. The official bundle device expression falls back to CPU when CUDA is absent. Its default full ROI is 240 × 240 × 160 with one window and overlap 0.5.

Mac CPU inference is plausible, with runtime and peak memory still unknown. Use an explicitly logged 128 × 128 × 96 CPU sliding-window ROI for the first 16 GB machine spike, with AMP off and one worker. That is a deliberate inference configuration change from the published default, so report it and benchmark rather than adopt upstream accuracy numbers. PyTorch provides an [MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html) on supported Macs, but this bundle does not select MPS and no model-specific Metal compatibility or speed has been proven. Try MPS only after CPU completion, in float32 with the same case/settings, checking operator failures and mask/metric parity before marking it supported. CUDA on Linux/NVIDIA is the bundle's documented accelerated route, independently tested if CPU proves impractical. No model performance claims follow from the presence of a GPU.

## Executable spike

Run in a dedicated scratch directory outside tracked source code. Keep model files, scans and outputs out of Git. This command sequence is a proposed reproducible investigation. None of it has been executed yet.

### 1. Acquire precisely pinned artifacts, then verify

In bash with Python 3.11 available:

```bash
mkdir -p .scratch/brats-spike
cd .scratch/brats-spike
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "torch==2.4.0" "monai==1.4.0" "numpy==1.24.4" \
  "nibabel==5.2.1" "pytorch-ignite==0.4.11" \
  "scikit-learn==1.5.1" "tensorboard==2.17.0"
python -m pip freeze > runtime-lock.txt

bundle_url="https://huggingface.co/MONAI/brats_mri_segmentation/resolve/0.5.5"
mkdir -p bundle/{configs,models,docs} case result
for file in LICENSE configs/inference.json configs/metadata.json \
  configs/logging.conf docs/README.md docs/data_license.txt models/model.pt
do
  curl -fL "$bundle_url/$file" -o "bundle/$file"
done
echo "860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae  bundle/models/model.pt" | shasum -a 256 -c

case_id="BraTS-SSA-00002-000"
case_url="https://huggingface.co/datasets/MedOtter/brats2023-ssa/resolve/76608935145af0fb74a74b68f041471aa494f0f6/ASNR-MICCAI-BraTS2023-SSA-Challenge-TrainingData_V2/$case_id"
for seq in t1c t1n t2w t2f seg
do
  curl -fL "$case_url/$case_id-$seq.nii.gz" -o "case/$case_id-$seq.nii.gz"
done
cat > case/checksums.txt <<'SUMS'
b980aab6d6fb2e95f01e6f6c964d94a89ef32e717448e1b1c101e163219042b1  BraTS-SSA-00002-000-t1c.nii.gz
cd78460e4225a1f145756c7fcda12a517ab3d13f62c52d8b287d78310e520cf7  BraTS-SSA-00002-000-t1n.nii.gz
4d9810cd217a9504f8aa4313a0edec4a091ecb145bad09dab5b7955688639420  BraTS-SSA-00002-000-t2w.nii.gz
b7067abe232daafbf5c46c9707462edc961cdb30cb5eb445e5d4407e0da70c08  BraTS-SSA-00002-000-t2f.nii.gz
cca50bf13e27815dc8ca7083ba0fa2f593d1065f644115ef0ac516190faa39f4  BraTS-SSA-00002-000-seg.nii.gz
SUMS
(cd case && shasum -a 256 -c checksums.txt)
```

Stop and investigate missing artifacts, failed hashes, or an incompatible dependency wheel. Use the versioned official config and original checkpoint; do not load arbitrary model files. Avoid requesting cloud processing or using identifiable scans.

### 2. Create exactly one validated input datalist and CPU config

```python
# Save as prepare_case.py and execute with the isolated environment.
import json
from pathlib import Path

import nibabel as nib
import numpy as np

root = Path.cwd()
case = root / "case"
case_id = "BraTS-SSA-00002-000"
images = [case / f"{case_id}-{suffix}.nii.gz" for suffix in ("t1c", "t1n", "t2w", "t2f")]
reference = nib.load(images[0])
assert len(reference.shape) == 3
assert np.isfinite(reference.affine).all()
assert np.allclose(reference.header.get_zooms()[:3], (1, 1, 1), atol=1e-3)
for path in images:
    nii = nib.load(path)
    assert nii.shape == reference.shape, path
    assert np.allclose(nii.affine, reference.affine, atol=1e-4, rtol=0), path
    data = nii.get_fdata(dtype=np.float32)
    assert np.isfinite(data).all() and np.any(data), path

datalist = root / "datalist.json"
datalist.write_text(json.dumps({"testing": [{"image": [str(path) for path in images]}]}, indent=2))

config = json.loads((root / "bundle/configs/inference.json").read_text())
config["bundle_root"] = str(root / "bundle")
config["data_list_file_path"] = str(datalist)
config["dataset_dir"] = str(case)
config["output_dir"] = str(root / "result")
config["device"] = "$torch.device('cpu')"
config["amp"] = False
config["evaluator"]["amp"] = False
config["dataloader"]["num_workers"] = 0
config["dataloader"]["shuffle"] = False
config["inferer"]["roi_size"] = [128, 128, 96]
(root / "cpu-inference.json").write_text(json.dumps(config, indent=2))
```

```bash
python prepare_case.py
/usr/bin/time -l python -m monai.bundle run --config_file cpu-inference.json
```

Record elapsed time, maximum RSS, device, resolved requirements, exact config hash, checkpoint hash and input hashes in the spike receipt. The CLI command should produce one segmentation NIfTI within `result/`; retain stderr and the input/config provenance on failure. The CPU ROI override is experimental. If practical, separately reproduce the documented 240 × 240 × 160 config and compare case outputs.

### 3. Check outputs and score against the reference

```python
# Save as evaluate_case.py. Only a successful inference creates a prediction.
from pathlib import Path
import json

import nibabel as nib
import numpy as np

outputs = list(Path("result").rglob("*_seg.nii.gz"))
assert len(outputs) == 1, outputs
pred = nib.load(outputs[0])
gt = nib.load("case/BraTS-SSA-00002-000-seg.nii.gz")
assert pred.shape == gt.shape
assert np.allclose(pred.affine, gt.affine, atol=1e-4, rtol=0)
p, g = np.asanyarray(pred.dataobj), np.asanyarray(gt.dataobj)
assert np.isfinite(p).all() and np.isfinite(g).all()
assert set(np.unique(p)).issubset({0, 1, 2, 4})
assert set(np.unique(g)).issubset({0, 1, 2, 3})
voxel_volume_mm3 = float(abs(np.linalg.det(pred.affine[:3, :3])))
assert voxel_volume_mm3 > 0

regions = {
    "ET": (p == 4, g == 3),
    "TC": (np.isin(p, [1, 4]), np.isin(g, [1, 3])),
    "WT": (np.isin(p, [1, 2, 4]), np.isin(g, [1, 2, 3])),
}
scores = {}
for name, (mask, ref_mask) in regions.items():
    pred_count = int(mask.sum())
    ref_count = int(ref_mask.sum())
    denominator = pred_count + ref_count
    scores[name] = {
        "dice": 2 * int((mask & ref_mask).sum()) / denominator if denominator else None,
        "pred_voxels": pred_count,
        "ref_voxels": ref_count,
        "pred_volume_mm3": pred_count * voxel_volume_mm3,
        "reference_volume_mm3": ref_count * voxel_volume_mm3,
    }
    binary = nib.Nifti1Image(mask.astype(np.uint8), pred.affine)
    nib.save(binary, f"result/{name}.nii.gz")

Path("result/case-metrics.json").write_text(json.dumps(scores, indent=2))
```

Empty reference and empty prediction are reported as Dice `null`, and a one-sided empty mask scores zero. The reference file is excluded from inference. In the integrated adapter, also measure physical-space HD95 when both boundaries exist, using a documented definition and mm spacing. Record unavailable values explicitly. Preserve and inspect the original output before considering any additional postprocessing.

## Milestone acceptance

- A pinned official checkpoint and only the five approved sample files are fetched and their SHA-256 matches verified.
- Input validation demonstrably rejects missing, swapped metadata/order, malformed shape, and incompatible-affine fixtures before inference.
- One successful CPU inference completes without exceeding available memory and emits versioned, spatially valid NIfTI plus three separate, nested binary regions. Record duration and peak RSS. A proposed practical time goal for the local demo is less than 15 minutes, to be revised from measured results.
- Original label map has expected vocabulary, derived ET⊆TC⊆WT, and all volume calculations derive from physical voxel geometry.
- Three case-specific Dice scores and reference/predicted volumes are calculated where defined. Visual review across axial, coronal and sagittal views confirms registration with images and annotation. If prediction is implausible or empty when reference is positive, investigate order, grid, preprocessing, ROI, and model suitability. Do not claim the integration validated merely because a file exists.
- Record immutable model/version, input and output hashes, environment lock, effective ROI, timestamp, device, and explicit research/educational purpose. Retain the source artifact's licenses and the original dataset attribution.
- Publish no research claims from one subject. If iteration continues, preselect several external cases and freeze them before selecting inference settings, compare region-specific Dice/HD95, quantify empty cases and failures, and retain all results.

The first integrated feature exposes region masks, colors, physical volumes, provenance and evaluation status to the existing viewer and API. The UI communicates model-derived research measurements only.
