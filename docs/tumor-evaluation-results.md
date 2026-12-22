# Brain tumor segmentation — external-cohort pilot

Work date and saved date: 21 December 2026 (Asia/Dubai)

Status: Completed. Three prespecified subjects processed and scored successfully.

## Executive result

The pretrained MONAI BraTS v0.5.5 model ran locally on all three annotated MRI cases. Mean whole-tumor region Dice was 0.893 and mean tumor-core Dice was 0.866. Enhancing-tumor Dice was materially lower at 0.659, with an average 49.4% underestimation of the reference enhancing-region volume. The pretrained model is feasible for our research workflow, with clear limitations on this cohort. The scores describe overlap with provided reference annotations on these three selected glioma cases. They do not establish clinical accuracy, diagnostic sensitivity or generalization to other tumor types.

![Actual model predictions compared to reference annotations](assets/brain-tumor-segmentation-evaluation.png)

The figure shows the axial T1c slice of largest reference whole-tumor area from every selected subject, with a full three-dimensional score per study. The display rule was applied uniformly after inference. Green represents overlap, amber represents annotation only and salmon represents prediction only. No selected subjects were omitted.

## Measured results

| Region | Mean Dice | Case range | Mean HD95 (mm) | Mean signed volume error | Mean absolute volume error (mL) |
|---|---:|---:|---:|---:|---:|
| Whole-tumor region | 0.893 | 0.843–0.956 | 5.26 | -17.2% | 42.99 |
| Tumor core | 0.866 | 0.839–0.890 | 4.71 | -15.5% | 9.60 |
| Enhancing tumor | 0.659 | 0.634–0.696 | 5.60 | -49.4% | 22.11 |

Dice measures overlap using 2 × intersection divided by the sum of predicted and reference voxel counts. HD95 measures the 95th percentile of pooled bidirectional nearest-neighbor distances between six-neighbor surface voxel centers in world millimeters. The physical-volume error uses the NIfTI spatial affine determinant. All summaries weight subjects equally; no cases had empty target regions. These HD95 values are specific to the documented surface-center definition.

### Per-subject results

| Case | Whole Dice | Core Dice | Enhancing Dice | Whole HD95 (mm) | Whole ref (mL) | Whole pred (mL) | Whole volume error | Inference time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BraTS-SSA-00002-000 | 0.880 | 0.839 | 0.646 | 4.12 | 218.46 | 172.66 | -21.0% | 120.9 s |
| BraTS-SSA-00007-000 | 0.843 | 0.890 | 0.634 | 9.43 | 295.77 | 215.96 | -27.0% | 100.8 s |
| BraTS-SSA-00008-000 | 0.956 | 0.870 | 0.696 | 2.24 | 93.29 | 89.95 | -3.6% | 110.8 s |

The model underestimated whole-tumor volume in every subject, with differences of roughly 3.3, 45.8 and 79.8 mL depending on the case. The enhancing region was underestimated in all three studies by 44.3%–53.6%. Enhancing-tumor delineation is therefore a priority for further investigation before selecting a preferred model.

## Reproducibility and experiment design

- Model: official [MONAI BraTS MRI SegResNet v0.5.5](https://huggingface.co/MONAI/brats_mri_segmentation/tree/a2fa482971ad70df6077ce5ee4f9ed5ca2ee3dc4), fixed checkpoint SHA-256 `860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae`, official configuration SHA-256 `22dead767f9bfcd6e3e7cbf5353ef1641e52f37acd9a20cc346361c1e603cf9e`.
- Dataset: the public processed BraTS-Africa cohort from [TCIA](https://www.cancerimagingarchive.net/collection/brats-africa/), Adewole et al. 2024, DOI [10.7937/v8h6-8x67](https://doi.org/10.7937/v8h6-8x67), CC BY 4.0, obtained via [MedOtter's pinned mirror](https://huggingface.co/datasets/MedOtter/brats2023-ssa/tree/76608935145af0fb74a74b68f041471aa494f0f6). All 15 files matched the provider's published hashes. The processed data are de-identified and include expert-reviewed tumor labels.
- Selection: first three eligible distinct subjects at the fixed source revision, frozen before inference. All 3/3 scored. Each case had four co-registered, skull-stripped 240 × 240 × 155 images at 1 mm isotropic spacing. The reference mask was excluded from inference. Each prediction was loaded afterward and compared to the same case's annotation.
- Runtime: isolated Python 3.11, MONAI 1.4.0, PyTorch 2.4.0, NumPy 1.24.4, CPU float32, 8 Torch threads. Mean inference time 110.8 seconds; maximum observed process peak RSS 4.23 GiB. Execution was sequential on the same Apple Silicon Mac with fixed settings.
- Configuration: T1c, T1n, T2w, T2-FLAIR ordered channels; per-channel nonzero intensity normalization; 128 × 128 × 96 ROI, overlap 0.5, one window per batch, threshold 0.5, official ET > TC > WT priority postprocessing. The smaller ROI and CPU float32 were chosen for the machine. The upstream default ROI is larger and enables AMP. These are our scores, under our recorded settings.
- Model output uses labels 0/1/2/4; the BraTS-SSA reference uses 0/1/2/3. Derive ET, TC and WT as nested binary masks using the appropriate maps. The scorer validated integer labels, physical units, shape, affine, the input and prediction hashes, the checkpoint and official config hashes, and equal settings/runtime across cases.
- Independent review checked the inference configuration and absence of reference-mask access. A separate implementation using a Euclidean distance transform independently reproduced the scores on the physical 1 mm grid. The backend and evaluator suite passed 30 tests and 11 subtests. The initial inference invocation lacked the optional progress-display dependency tqdm; it stopped before any prediction and was rerun with the same settings after the dependency was pinned. The existing Starlette TestClient deprecation warning remains.

## Limitations and engineering decision

The cohort is extremely small, deliberately prespecified, and contains only annotated pre-operative glioma cases from one public processed dataset. The upstream model reports training on BraTS 2018; there was no independent patient-level cross-match against that historical training data. Source file identity was established against the pinned mirror rather than independently compared against original TCIA bytes. These are descriptive pilot scores, not a rigorous external validation study or a comparison of alternative models. The pilot cannot estimate false positives on healthy subjects or diagnostic sensitivity. It also cannot establish performance on different acquisition protocols, unprocessed scans, other tumor types, post-treatment changes or missing MRI sequences.

The backend's tumor research runner and scoring pipeline are verified on the three prepared studies. It is distinct from the production anatomy REST API and can later be exposed via a multi-input model execution contract that preserves nested output regions. Before presenting a tumor-analysis feature as accurate, evaluate a larger prespecified cohort, include independent datasets and scan-quality strata, compare candidate checkpoints under consistent settings, and quantify regional errors and cases without tumor. Investigate the consistent enhancing-region underestimation and do not tune against this frozen evaluation set.

## Artifacts

- [Experiment reproduction guide](../research/brats/README.md)
- [Frozen dataset manifest](../research/brats/input-manifest.json) and [model manifest](../research/brats/bundle-manifest.json)
- [All case results and summary JSON](../research/brats/results/cohort-results.json)
- [00002 receipt](../research/brats/results/BraTS-SSA-00002-000-receipt.json) · [00007 receipt](../research/brats/results/BraTS-SSA-00007-000-receipt.json) · [00008 receipt](../research/brats/results/BraTS-SSA-00008-000-receipt.json)
- [00002 detailed metrics](../research/brats/results/BraTS-SSA-00002-000.json) · [00007 detailed metrics](../research/brats/results/BraTS-SSA-00007-000.json) · [00008 detailed metrics](../research/brats/results/BraTS-SSA-00008-000.json)

The original scans, model weights and prediction volumes remain in the local scratch experiment folder. They can be recreated using the pinned manifests and executable scripts. The repository contains metadata, scripts and numerical results only. Full upstream training-data attribution is retained alongside the reproduction guide.
