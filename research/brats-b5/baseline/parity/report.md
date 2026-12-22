# B5 baseline runtime parity — 2026-12-21 Asia/Dubai

## Result

**PASS for hybrid MPS + CPU fallback**, with pinned MONAI BraTS SegResNet 0.5.5 / PyTorch 2.4.0 / MONAI 1.4.0 runtime, one B4 frozen case `BraTS-SSA-00002-000`. The pure native MPS run **failed** when PyTorch raised `NotImplementedError` for `aten::upsample_trilinear3d.out`; no artifact was written. The separate fallback run succeeded using `PYTORCH_ENABLE_MPS_FALLBACK=1`, and the actual warning identified CPU execution of the unsupported trilinear operator. No dependency, model weight, input, shape, threshold, ROI or preprocessing was changed. The original CPU prediction was preserved.

| Metric | B4 CPU | B5 hybrid |
|---|---:|---:|
| Inference seconds | 120.918420 | 15.517300 |
| Total seconds | 121.699413 | 16.569598 |
| Peak process RSS bytes | 4,080,091,136 | 875,528,192 |
| WT Dice vs reference | 0.8802538358 | 0.8802538358 |
| TC Dice vs reference | 0.8386718434 | 0.8386718434 |
| ET Dice vs reference | 0.6458469283 | 0.6458469283 |
| WT HD95 mm | 4.123105626 | 4.123105626 |
| TC HD95 mm | 3.605551275 | 3.605551275 |
| ET HD95 mm | 6.324555320 | 6.324555320 |

Identical 240 × 240 × 155 input grid/affine, identical uint8 predictions (zero differing voxels), identical NIfTI SHA256 `6a1f600b315afd43709ca7ebc644f34201fe5d0e8918b6963461fa8dd1799e0d`. CPU and hybrid output region-to-region overlap WT/TC/ET all exactly 1.0; mean absolute reference-Dice delta 0.0. Predeclared thresholds were ≥0.995 overlap for all regions and ≤0.005 mean absolute reference-Dice delta. Inference speedup 7.79249×, measured across two separate observations on the same device. Process RSS excludes some GPU allocations and should not be interpreted as complete unified-memory use. No medical accuracy inference can be drawn from runtime parity on one case.

## Commands and evidence

From workspace root (ensure dedicated MPS output does not already exist):

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 work/brats-spike/runtime/.venv/bin/python work/brats-spike/runtime/infer_case.py BraTS-SSA-00002-000 --backend mps
work/mri-lab-env/bin/python work/brats-b5/runtime-parity/compare_parity.py
```

Inputs, model, settings, and runtime excluding backend compared exactly across receipts, both prediction hashes independently verified, grids and full arrays compared, same independent evaluator rerun against the frozen reference after predictions. All CPU artifacts remain untouched. See `parity-result.json`, `cpu-reference-metrics.json`, `mps-fallback-reference-metrics.json`, `mps-trial.log`, and `mps-fallback-trial.log`; prediction and receipt at `work/brats-spike/runtime/mps-predictions/BraTS-SSA-00002-000/`.

B5 can use hybrid execution with the explicit fallback environment enabled, sequentially on one GPU, keeping this runtime and settings fixed. The base receipt records backend `mps`, so record separately that the environment variable enabled CPU fallback and warnings confirmed the fallback. If a new case fails, log the failure and perform controlled CPU recovery on that case while disclosing the actual backend; do not overwrite existing outputs. This single-case equivalence result supports the hybrid workflow's feasibility but does not prove exact parity for all future cases.
