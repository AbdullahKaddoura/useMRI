"""Compare original CPU and single fallback MPS B4 case with frozen settings."""
import hashlib
import json
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'work' / 'brats-spike'
OUT = Path(__file__).resolve().parent
REPO = ROOT / 'outputs' / 'mri-lab'
sys.path.insert(0, str(REPO / 'src'))
from mri_lab.tumor_evaluation import evaluate_tumor

CASE = 'BraTS-SSA-00002-000'
CPU_DIR = RUN / 'predictions' / CASE
MPS_DIR = RUN / 'runtime' / 'mps-predictions' / CASE
REF = RUN / 'inputs' / CASE / f'{CASE}-seg.nii.gz'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


cpu_receipt = json.loads((CPU_DIR/'receipt.json').read_text())
mps_receipt = json.loads((MPS_DIR/'receipt.json').read_text())
assert cpu_receipt['inputs'] == mps_receipt['inputs'], 'Input mismatch'
assert cpu_receipt['settings'] == mps_receipt['settings'], 'Settings mismatch'
assert cpu_receipt['model'] == mps_receipt['model'], 'Model mismatch'
assert all(cpu_receipt['runtime'][k] == mps_receipt['runtime'][k] for k in cpu_receipt['runtime'] if k != 'backend'), 'Runtime mismatch'
cpu = CPU_DIR/'prediction.nii.gz'
mps = MPS_DIR/'prediction.nii.gz'
assert digest(cpu) == cpu_receipt['output']['sha256']
assert digest(mps) == mps_receipt['output']['sha256']
cpu_image, mps_image = nib.load(cpu), nib.load(mps)
assert cpu_image.shape == mps_image.shape
assert np.array_equal(cpu_image.affine, mps_image.affine)
a, b = np.asarray(cpu_image.dataobj), np.asarray(mps_image.dataobj)
a_metrics, b_metrics = evaluate_tumor(REF, cpu), evaluate_tumor(REF, mps)
comparisons = {}
for name, labels in {'WT':(1,2,4), 'TC':(1,4), 'ET':(4,)}.items():
    aa, bb = np.isin(a, labels), np.isin(b, labels)
    numerator = 2*int(np.count_nonzero(aa & bb))
    denom = int(np.count_nonzero(aa))+int(np.count_nonzero(bb))
    cpu_dice, mps_dice = a_metrics['regions'][name]['dice'], b_metrics['regions'][name]['dice']
    comparisons[name] = {'direct_prediction_dice': numerator / denom,
                         'cpu_reference_dice':cpu_dice, 'mps_fallback_reference_dice':mps_dice,
                         'absolute_dice_delta':abs(cpu_dice - mps_dice),
                         'cpu_reference_hd95_mm':a_metrics['regions'][name]['hd95_mm'],
                         'mps_fallback_reference_hd95_mm':b_metrics['regions'][name]['hd95_mm']}
mean_delta = float(np.mean([item['absolute_dice_delta'] for item in comparisons.values()]))
min_overlap = min(item['direct_prediction_dice'] for item in comparisons.values())
report = {'case': CASE, 'backend': 'MPS with PYTORCH_ENABLE_MPS_FALLBACK=1 (trilinear3d executed on CPU)',
          'matched_model_inputs_settings_runtime':True,
          'identical_grid':True, 'identical_voxels':bool(np.array_equal(a,b)),
          'different_voxels': int(np.count_nonzero(a != b)),
          'prediction_hashes':{'cpu':digest(cpu),'mps_fallback':digest(mps)},
          'reference_sha256':digest(REF),
          'criteria':{'mean_absolute_dice_delta_at_most':0.005,'minimum_direct_overlap_at_least':0.995},
          'mean_absolute_dice_delta':mean_delta, 'minimum_direct_overlap':min_overlap,
          'passes_numeric_parity':bool(mean_delta <= 0.005 and min_overlap >= 0.995),
          'regions':comparisons,'cpu_timings':cpu_receipt['timings'],'mps_fallback_timings':mps_receipt['timings'],
          'inference_speedup':cpu_receipt['timings']['inference_seconds']/mps_receipt['timings']['inference_seconds'],
          'source': {'cpu_receipt_sha256':digest(CPU_DIR/'receipt.json'),'mps_receipt_sha256':digest(MPS_DIR/'receipt.json')}}
(OUT/'parity-result.json').write_text(json.dumps(report,indent=2)+'\n')
(OUT/'cpu-reference-metrics.json').write_text(json.dumps(a_metrics,indent=2)+'\n')
(OUT/'mps-fallback-reference-metrics.json').write_text(json.dumps(b_metrics,indent=2)+'\n')
print(json.dumps(report, indent=2))
