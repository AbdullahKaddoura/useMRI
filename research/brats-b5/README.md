# B5 brain tumor model comparison

Work dates 2026-12-21 and 2026-12-22, Asia/Dubai. Eight new prespecified BraTS-Africa cases exclude the three B4 pilot subjects. The first eligible case IDs at the same pinned mirror revision were fixed before any new inference or annotation evaluation: 00010, 00011, 00012, 00014, 00015, 00025, 00026 and 00028. See [source and selection notes](source-notes.md) and [frozen manifest](input-manifest.json).

The paired protocol compares pretrained MONAI BraTS v0.5.5 SegResNet (BraTS 2018) with the MIC-DKFZ nnU-Net BraTS 2021 fold_all checkpoint, qualified by a successful technical smoke run before the eight frozen studies. Both models receive the same four preprocessed scans per case, mapped to their documented input order. Model outputs are normalized to the same nested tumor-region semantics and independently compared with the corresponding expert-reviewed reference mask after inference. Every selected case remains in the report, including failures, and paired comparisons use only cases with both scores. Clinical accuracy is outside the scope of this descriptive benchmark.

## Verified baseline

The original B4 Torch/MONAI environment is unchanged. Pure MPS did not support an upsampling operation. A single-case parity test with explicit `PYTORCH_ENABLE_MPS_FALLBACK=1` produced an identical NIfTI hash and zero differing voxels; elapsed inference was 15.52 s versus 120.92 s on CPU. The setting was frozen before the new cohort runs. See [parity result](baseline/parity/parity-result.json) and [technical report](baseline/parity/report.md). One-case parity does not establish universal CPU/GPU equivalence.

All eight new baseline subjects completed using this fixed hybrid backend. Mean inference time was 15.16 s. Independent scoring verification reproduced 216 per-case numerical metric fields, 60 summary fields and 48 file hashes with zero discrepancies. The [baseline scorecard](baseline/results/cohort-results.json) records every result and the [batch execution record](baseline/b5-baseline-batch.json) confirms the explicit fallback environment and actual warning on each case.

| Region | Mean Dice | Range | Mean HD95 (mm) | Mean signed volume error |
|---|---:|---:|---:|---:|
| Whole tumor | 0.862 | 0.676–0.927 | 6.90 | -22.0% |
| Tumor core | 0.702 | 0.304–0.933 | 10.88 | -34.9% |
| Enhancing tumor | 0.591 | 0.236–0.810 | 12.31 | -53.2% |

The larger cohort exposes substantial case-to-case variability and persistent underestimation. The B4 and B5 groups are reported separately, since the B4 pilot preceded protocol selection and the B5 baseline used a parity-tested hybrid runtime.

## Reproduction seam

The B4 artifact preparation script accepts the B5 frozen input manifest. Its default B4 behavior remains unchanged.

```bash
python3 research/brats/prepare_artifacts.py /path/to/work/brats-b5 \
  --input-manifest research/brats-b5/input-manifest.json
```

Set up the exact pinned Python 3.11 runtime using the B4 reproduction guide and place the verified runtime/configuration in the B5 scratch folder. The historical [batch runner](baseline/run_baseline_batch.py) expects to be copied into `work/brats-b5/runtime-parity/` with `work/brats-spike/` containing the original B4 runtime. Place the [parity result](baseline/parity/parity-result.json) there as well. It records all commands, input, receipt and output hashes and fallback warnings. Run inference sequentially. Then score using the shared evaluator:

```bash
uv run --extra evaluation python research/brats-b5/score_cohort.py \
  /path/to/work/brats-b5/inputs \
  /path/to/work/brats-b5/runtime/mps-predictions \
  /path/to/work/brats-b5/baseline-metrics --model monai \
  --batch-record /path/to/work/brats-b5/runtime-parity/b5-baseline-batch.json
```

The input manifest, model artifacts and physical comparisons are checked by hash, channel order and geometry. The historical B4 pinned model/config and runtime remain in `research/brats/`. Raw MRI scans and weights are kept outside Git. The challenger was independently verified and completed all eight studies.


## Verified challenger and paired results

The MIC-DKFZ checkpoint was qualified on B4 case 00002 for technical execution (without inspecting its reference for settings decisions). All eight B5 cases were processed using the exact smoke runtime and model settings. The challenger improved Dice for every subject in every tumor region. Mean inference time was 17.45 s. All raw and canonical segmentation hashes and the exact remap were verified. See the [full paired benchmark report](../../docs/b5-model-benchmark-results.md), [all paired scores](paired-results.json) and [challenger scorecard](challenger/results/cohort-results.json). Candidate model weights are CC BY-NC 4.0, and are never stored in Git.

Reproduce using a separate challenger environment to avoid changing the pinned MONAI runtime:

```bash
python3 research/brats-b5/prepare_challenger.py /path/to/work/brats-b5/challenger-runtime
uv venv --python 3.13 /path/to/work/brats-b5/challenger-runtime/.venv
uv pip install --python /path/to/work/brats-b5/challenger-runtime/.venv/bin/python \
  -r /path/to/work/brats-b5/challenger-runtime/runtime-lock.txt
python3 research/brats-b5/challenger/run_batch.py \
  /path/to/work/brats-b5/inputs /path/to/work/brats-b5/challenger-runtime
uv run --extra evaluation python research/brats-b5/score_cohort.py \
  /path/to/work/brats-b5/inputs /path/to/work/brats-b5/challenger-runtime/predictions \
  /path/to/work/brats-b5/challenger-metrics --model nnunet \
  --batch-record /path/to/work/brats-b5/challenger-runtime/batch-record.json
uv run --extra evaluation python research/brats-b5/compare_cohorts.py \
  /path/to/work/brats-b5/baseline-metrics/cohort-results.json \
  /path/to/work/brats-b5/challenger-metrics/cohort-results.json \
  /path/to/work/brats-b5/paired-results.json
```

The challenger comparison remains conditional on the small single-cohort benchmark and possible annotation/model-family bias. See the full report before using results as evidence of accuracy. The scorer verifies the receipt against the frozen qualified smoke runtime; moving to other hardware or library versions constitutes a new experimental configuration.
