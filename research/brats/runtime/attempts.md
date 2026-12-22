# Runtime setup and recovery

- The initial CPU invocation for `BraTS-SSA-00002-000` loaded the validated input volumes and checkpoint, then stopped before the first inference window. MONAI's optional progress reporting raised `OptionalImportError: from tqdm import tqdm (No module named 'tqdm')`.
- Installed `tqdm==4.66.5` in the isolated CPU runtime, regenerated `runtime-lock.txt`, and retried the same case with the same model, device, ROI, overlap, preprocessing and postprocessing settings. No prediction file was produced by the failed invocation.
- Subsequent inference uses the frozen runtime and unmodified `infer_case.py` for all three cases. The script never opens a reference segmentation.
