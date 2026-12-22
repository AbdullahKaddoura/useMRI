# BraTS tumor segmentation pilot

Three subjects from a frozen external-cohort candidate evaluate the MONAI BraTS 2018-trained v0.5.5 checkpoint with CPU float32 inference. The selected BraTS-Africa subjects are 00002, 00007 and 00008, established before inference through the first-eligible lexicographic rule. The four MRI sequences are the model's only inputs; each expert-reviewed reference mask is used afterward for scoring.

The inference code in `runtime/infer_case.py` is the exact script executed for this experiment. It loads the official 0.5.5 network architecture, weights, normalization, threshold and label-priority scheme. It uses a smaller 128 × 128 × 96 sliding-window ROI, 0.5 overlap and CPU float32 for local 16 GB hardware. It preserves the input grid. The smaller ROI and disabled mixed precision differ from the upstream bundle defaults; performance is therefore measured under our specific configuration. The runner has its own Python 3.11 environment because the upstream Torch and MONAI pins differ from the anatomy backend's runtime.

## Reproduce

Run from the `mri-lab` repository, using uv and a separate scratch directory. The acquisition script verifies each file against the pinned input and bundle manifests, rejecting mismatched existing files. It downloads approximately 47 MB of processed MRI data and 19 MB of checkpoint weights, plus the small config and licensing files.

```bash
uv sync --locked --extra evaluation --python 3.13
python3 research/brats/prepare_artifacts.py .runs/brats-pilot
uv venv --python 3.11 .runs/brats-pilot/runtime/.venv
uv pip install --python .runs/brats-pilot/runtime/.venv/bin/python \
  -r .runs/brats-pilot/runtime/runtime-lock.txt

for case_id in BraTS-SSA-00002-000 BraTS-SSA-00007-000 BraTS-SSA-00008-000; do
  .runs/brats-pilot/runtime/.venv/bin/python .runs/brats-pilot/runtime/infer_case.py "$case_id"
done

uv run python research/brats/evaluate_cohort.py \
  .runs/brats-pilot/inputs .runs/brats-pilot/predictions .runs/brats-pilot/metrics
```

The CPU runs sequentially; the interpreter used for the example must have PyTorch/NumPy/MONAI wheels available for the host. Expect distinct CPU speed across computers. The evaluation output directory must be new. Each result's `receipt.json` contains the actual checkpoint hash, runtime, channel order, model settings, SHA-256 of input and output, time and memory. The scoring script verifies the frozen cohort, model and official config hashes, the four input identities, prediction hash and uniform settings, then compares each prediction with the corresponding annotated NIfTI. It reports every attempted subject, including an explicit failure entry if a prediction or score cannot be verified. The CLI evaluator validates physical geometry and depth separately from inference.

## Actual pilot results

All three cases completed. Mean Dice was 0.893 whole tumor, 0.866 tumor core and 0.659 enhancing tumor. See [the pilot report](../../docs/tumor-evaluation-results.md), [all scores](results/cohort-results.json), and the individual metrics and provenance receipts in `results/`. The final inference and evaluation artifacts were read back and independently checked.

## Attribution

- Dataset: Adewole et al. (2024), [Expanding the Brain Tumor Segmentation (BraTS) data to include African Populations (BraTS-Africa), v1](https://doi.org/10.7937/v8h6-8x67), The Cancer Imaging Archive, CC BY 4.0. Public processed image mirror: [MedOtter/brats2023-ssa](https://huggingface.co/datasets/MedOtter/brats2023-ssa), pinned revision `76608935145af0fb74a74b68f041471aa494f0f6`. The mirror checksums establish its byte identity; original TCIA file identity and patient overlap with historical training cohorts were not independently cross-matched. The data are de-identified processed research scans; do not attempt to identify subjects.
- Model: [MONAI BraTS v0.5.5](https://huggingface.co/MONAI/brats_mri_segmentation/tree/a2fa482971ad70df6077ce5ee4f9ed5ca2ee3dc4), Apache-2.0. Original inference configuration and the upstream license and attribution are preserved here.
- Historical training data citations: Menze et al., [The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)](https://doi.org/10.1109/TMI.2014.2377694), and Bakas et al., [Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features](https://doi.org/10.1038/sdata.2017.117). Full upstream training-data attribution in `UPSTREAM-TRAINING-DATA-ATTRIBUTION.txt`.

The experiment assesses segmentation against provided reference annotations. It does not establish clinical accuracy, diagnostic sensitivity, or performance on subjects without known annotated tumors.
