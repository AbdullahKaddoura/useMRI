# B5 brain tumor model benchmark

Work dates: 21–22 December 2026, Asia/Dubai. Saved: 22 December 2026 (Dubai time).

Status: completed. All eight subjects processed with both models and independently verified.

## Outcome

The official MIC-DKFZ pretrained nnU-Net BraTS2021 fold_all model outperformed our MONAI BraTS 2018 SegResNet baseline in all 24 paired subject-region Dice comparisons. On this cohort, whole-tumor mean Dice rose from 0.862 to 0.957, tumor core from 0.702 to 0.919, and enhancing tumor from 0.591 to 0.796. Physical boundary error and volume underestimation improved substantially. Enhancing-region volume was still underestimated by an average 28.6%, which matters for quantitative use. The result supports nnU-Net as the preferred **noncommercial research candidate for this project**, subject to additional evaluation and license terms.

![All eight paired Dice results](assets/b5-model-comparison.png)

| Region | MONAI Dice | nnU-Net Dice | Mean paired improvement | Mean HD95, mm | Mean signed volume error | Mean absolute volume error, mL |
|---|---:|---:|---:|---:|---:|---:|
| Whole tumor | 0.862 | 0.957 | +9.5 pp | 6.90 → 2.28 | -22.0% → -4.6% | 50.37 → 8.21 |
| Tumor core | 0.702 | 0.919 | +21.7 pp | 10.88 → 3.44 | -34.9% → -6.3% | 50.57 → 9.49 |
| Enhancing tumor | 0.591 | 0.796 | +20.5 pp | 12.31 → 4.31 | -53.2% → -28.6% | 24.59 → 12.20 |

Each summary is an arithmetic mean across eight matched subjects. Dice is spatial overlap, and HD95 is the 95th percentile of pooled bidirectional nearest surface-voxel distances in physical millimeters as defined by our common evaluator. Negative signed volume error means predicted volume is below the reference. All regions were present; each comparison has eight matched scores. No selected subjects failed inference or scoring.

## Per-subject Dice

| Frozen case ID | Whole tumor | Tumor core | Enhancing tumor |
|---|---:|---:|---:|
| BraTS-SSA-00010-000 | 0.927 → 0.962 | 0.865 → 0.954 | 0.525 → 0.850 |
| BraTS-SSA-00011-000 | 0.924 → 0.979 | 0.808 → 0.946 | 0.533 → 0.807 |
| BraTS-SSA-00012-000 | 0.924 → 0.970 | 0.933 → 0.947 | 0.740 → 0.799 |
| BraTS-SSA-00014-000 | 0.899 → 0.950 | 0.905 → 0.911 | 0.793 → 0.870 |
| BraTS-SSA-00015-000 | 0.676 → 0.960 | 0.352 → 0.921 | 0.236 → 0.586 |
| BraTS-SSA-00025-000 | 0.877 → 0.971 | 0.563 → 0.937 | 0.505 → 0.816 |
| BraTS-SSA-00026-000 | 0.752 → 0.907 | 0.890 → 0.915 | 0.810 → 0.866 |
| BraTS-SSA-00028-000 | 0.919 → 0.959 | 0.304 → 0.822 | 0.582 → 0.774 |

![Actual MRI comparison of case 00015](assets/b5-case-comparison.png)

The image of 00015 was selected after scoring as the case with the largest whole-tumor Dice improvement. The plot above includes every selected case to show the complete comparison distribution.

## Model, cohort and runtime

| Property | MONAI baseline | MIC-DKFZ challenger |
|---|---|---|
| Upstream checkpoint | BraTS v0.5.5 SegResNet, upstream BraTS 2018 training | Official BraTS2021 nnU-Net v2 fold_all, 1,251 training subjects |
| Checkpoint SHA-256 | `860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae` | `229f0ad553624dfbcdb22517e79a9c1fccc6d40bc71335a8fe8add457985854a` |
| Environment | Python 3.11, MONAI 1.4.0, Torch 2.4.0 | Python 3.13.18, nnU-Net 2.9.0, Torch 2.13.0 |
| Backend | MPS float32 with explicit CPU fallback; trilinear3d falls back to CPU | MPS, `PYTORCH_ENABLE_MPS_FALLBACK=1`, host-side accumulation |
| Input order | T1c, T1n, T2w, FLAIR | T1n, T1c, T2w, FLAIR |
| Inference settings | Sliding ROI 128 × 128 × 96, overlap 0.5; official label priority | Sliding patch 128³, step 0.5, Gaussian weighting, fold_all, no test-time mirroring; native processing and label priority |
| Mean inference (seconds) | 15.16 | 17.45 |
| Mean end-to-end runner time (seconds) | 16.02 | 20.81 |
| Max process peak RSS (GiB) | 0.90 | 1.24 |
| Weights terms | Apache-2.0 with upstream attribution | CC BY-NC 4.0; noncommercial research only |

Model sources: [MONAI model zoo](https://project-monai.github.io/model-zoo.html) and [official pinned MIC-DKFZ checkpoint](https://huggingface.co/MIC-DKFZ/nnUNet_brats2021/tree/e150ffeed959ee95adcd8890ad3008227a5acb37). Process RSS excludes unaccounted GPU memory. The MONAI hybrid device setting was qualified by a byte-identical result on B4 00002 (120.92 s CPU, 15.52 s hybrid, 7.79× speedup). The challenger configuration was qualified on the same B4 subject for technical execution, without using its annotation for choosing settings. All B5 inference was sequential on an Apple Silicon Mac with 16 GB unified memory, with immutable settings for each model and verified artifacts. The raw nnU-Net outputs encode 0/1/2/3; a checked deterministic remap 0→0, 1→2, 2→1, 3→4 converts to our canonical schema. The reference remains SSA's 0/1/2/3 label map with its documented region meanings. Every raw and canonical output is retained locally; hashes and per-case receipts are committed.

The eight new subjects were selected by the first-eligible lexicographic rule at the frozen [BraTS-Africa](https://www.cancerimagingarchive.net/collection/brats-africa/) processed mirror revision, excluding all B4 subjects. All 40 source files were verified against provider-published SHA-256 and size, with matching 240 × 240 × 155 volumes on declared 1 mm grids. Each network received only four MRI sequences. The annotations were read separately for evaluation after predictions were saved. Both models were scored on the identical reference mask per subject. The two models use distinct official preprocessing and inference settings, so this compares the two complete selected pipelines; it cannot isolate the effect of training-set size alone.

## Verification

Independent verification reproduced all 216 per-case challenger quantitative fields and 60 cohort summary fields, 64 source/raw/canonical/receipt hashes, eight geometry checks, and eight exact raw-to-canonical voxel remappings. It also verified 208 per-case paired values and 69 paired summary fields, with zero discrepancies. An independent surface-distance implementation matched all HD95 values exactly. The baseline scores were independently verified separately and rechecked with the final scorer. The full backend suite was rerun with the real anatomy scan: 30 tests plus 11 subtests passed, with the existing Starlette TestClient deprecation warning.

## Interpretation and limits

The results address the observed gap in the B4 pilot. A better-performing pretrained checkpoint and its native pipeline increased overlap on every paired region in this particular cohort. This does not establish that training-set size caused the improvement. The eight subjects represent one processed pre-operative glioma dataset, and patient-level training overlap with historical BraTS cohorts was not established. The historical weights report BraTS 2018 or 2021 training, while SSA was publicly released for BraTS 2023. Reference masks were initialized using automated segmentation and refined/reviewed by experts. The [2023 challenge methodology](https://pmc.ncbi.nlm.nih.gov/articles/PMC10312814/) and [later primary dataset description](https://pmc.ncbi.nlm.nih.gov/articles/PMC12319694/) identify nnU-Net-related preannotation, so correlated model-family and annotation bias might favor the nnU-Net challenger. The exact preannotation checkpoint's identity is unknown. The pilot cannot establish true clinical accuracy, diagnostic sensitivity, specificity, performance on non-glioma tumors, healthy scans, postoperative images, or unprocessed acquisitions. Additional independently sourced cohorts and negative cases are needed. Enhancing tumor remains a particular limitation.

Next engineering decision: use nnU-Net as the provisional noncommercial tumor model for our private research workspace, preserve MONAI as a baseline, and expose a model-specific four-sequence runner behind a common local execution contract. Keep the noncommercial checkpoint and all data out of Git and preserve attribution. Any wider publication or commercial use must respect checkpoint-specific terms. Broad validation on diverse, independently cross-matched datasets remains a separate research milestone beyond this B5 comparison.

## Evidence and reproduction

- [B5 experiment and instructions](../research/brats-b5/README.md)
- [Model candidate research](../research/brats-b5/model-candidate-report.md), [source selection and limitations](../research/brats-b5/source-notes.md)
- [Baseline cohort results](../research/brats-b5/baseline/results/cohort-results.json), [challenger cohort results](../research/brats-b5/challenger/results/cohort-results.json), [paired scores and denominators](../research/brats-b5/paired-results.json)
- [Baseline batch record](../research/brats-b5/baseline/b5-baseline-batch.json), [challenger batch record](../research/brats-b5/challenger/batch-record.json), runtime sources, pinned manifests and per-case receipts within their respective folders.

Dataset: Adewole et al. (2024), TCIA BraTS-Africa, DOI [10.7937/v8h6-8x67](https://doi.org/10.7937/v8h6-8x67), CC BY 4.0, acquired via the pinned public MedOtter mirror; byte identity to original TCIA files is not independently established. MIC-DKFZ model and training-data citations are captured in its manifest and the research report. Raw datasets and weights are reproducible from their pinned sources and remain local.
