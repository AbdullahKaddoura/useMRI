"""Sequential B5 baseline using the verified hybrid MPS/CPU runtime."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
B5 = ROOT / 'work' / 'brats-b5'
PARITY = B5 / 'runtime-parity'
MANIFEST = B5 / 'inputs' / 'manifest.json'
RUNNER = B5/'runtime'/'infer_case.py'
PYTHON = B5/'runtime'/'.venv'/'bin'/'python'
MODEL = B5/'bundle'/'models'/'model.pt'
RECORD = PARITY/'b5-baseline-batch.json'
ORIGINAL = ROOT/'work'/'brats-spike'
CHANNELS = ('t1c','t1n','t2w','t2f')

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def save(record):
    temp = RECORD.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2)+'\n')
    temp.replace(RECORD)

assert sha(RUNNER) == sha(ORIGINAL/'runtime'/'infer_case.py')
assert sha(B5/'runtime'/'inference.upstream.json') == sha(ORIGINAL/'runtime'/'inference.upstream.json')
assert sha(B5/'runtime'/'runtime-lock.txt') == sha(ORIGINAL/'runtime'/'runtime-lock.txt')
assert sha(MODEL) == '860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae'
parity = json.loads((PARITY/'parity-result.json').read_text())
assert parity['passes_numeric_parity'] and parity['identical_voxels']
assert not RECORD.exists(), 'Batch record exists; do not overwrite'
manifest = json.loads(MANIFEST.read_text())
case_ids = [case['case_id'] for case in manifest['cases']]
assert len(case_ids) == len(set(case_ids)) == 8
frozen_revision = manifest['mirror_revision']
record = {'started_at_utc':now(),'requested_cases':case_ids, 'completed_cases':[], 'failed_cases':[],
          'mirror_revision':frozen_revision,'selection_rule':manifest['selection_rule'],
          'execution_environment':{'PYTORCH_ENABLE_MPS_FALLBACK':'1','backend_argument':'mps','runs':'sequential'},
          'inference_script_sha256':sha(RUNNER),'model_sha256':sha(MODEL),
          'input_verification_scope':'Verify four MRI channel file hashes and sizes before inference; reference not read.',
          'parity_source':{'path':str((PARITY/'parity-result.json').relative_to(ROOT)), 'sha256':sha(PARITY/'parity-result.json')},
          'results':[]}
save(record)
for identifier in case_ids:
    print('WAIT', identifier, flush=True)
    deadline = time.monotonic() + 600
    attempt = {'case_id':identifier,'status':'waiting','started_at_utc':now()}
    try:
        while True:
            manifest = json.loads(MANIFEST.read_text())
            assert manifest['mirror_revision'] == frozen_revision
            assert [case['case_id'] for case in manifest['cases']] == case_ids
            case = next(entry for entry in manifest['cases'] if entry['case_id']==identifier)
            state = case['status']
            if state == 'verified': break
            if state in ('failed','error'): raise RuntimeError(f'Manifest status {state}')
            if time.monotonic() >= deadline: raise TimeoutError('Timed out waiting 600 seconds for verified inputs')
            time.sleep(2)
        files = {entry['name']:entry for entry in case['files']}
        actuals = {}
        for ch in CHANNELS:
            fn = f'{identifier}-{ch}.nii.gz'
            meta = files[fn]; path = B5/'inputs'/meta['path']
            actual_hash = sha(path); actual_size = path.stat().st_size
            if meta['verification_status'] != 'verified' or actual_hash != meta['provider_sha256'] or actual_hash != meta['sha256'] or actual_size != meta['provider_size_bytes']:
                raise ValueError(f'Failed independent MRI-channel checksum/size check: {fn}')
            actuals[ch] = actual_hash
        attempt['input_sha256'] = actuals
        result_dir = B5/'runtime'/'mps-predictions'/identifier
        if result_dir.exists(): raise FileExistsError(f'Output exists: {result_dir}')
        command = [str(PYTHON.relative_to(ROOT)),str(RUNNER.relative_to(ROOT)),identifier,'--backend','mps']
        attempt['command'] = command
        log_path = PARITY/f'b5-{identifier}.log'
        attempt['log_path'] = str(log_path.relative_to(ROOT))
        print('RUN', identifier, flush=True)
        start = time.perf_counter()
        with log_path.open('x') as log:
            proc = subprocess.run(command, cwd=ROOT, env={**os.environ,'PYTORCH_ENABLE_MPS_FALLBACK':'1'},stdout=log,stderr=subprocess.STDOUT)
        attempt['subprocess_wall_seconds'] = time.perf_counter()-start
        attempt['exit_code'] = proc.returncode
        content = log_path.read_text()
        attempt['fallback_warning_observed'] = "'aten::upsample_trilinear3d.out' is not currently supported on the MPS backend" in content
        if proc.returncode != 0: raise RuntimeError(f'Inference exited {proc.returncode}; {content[-1500:]}')
        if not attempt['fallback_warning_observed']: raise RuntimeError('Expected unsupported trilinear3d CPU fallback warning missing; investigate actual backend')
        receipt_path, prediction = result_dir/'receipt.json', result_dir/'prediction.nii.gz'
        receipt = json.loads(receipt_path.read_text())
        assert receipt['case_id'] == identifier and receipt['runtime']['backend'] == 'mps'
        assert receipt['model']['model_sha256'] == record['model_sha256']
        assert receipt['runtime']['inference_script_sha256'] == record['inference_script_sha256']
        assert {item['channel']:item['sha256'] for item in receipt['inputs']} == actuals
        digest = sha(prediction)
        assert digest == receipt['output']['sha256']
        attempt.update(status='completed', receipt_path=str(receipt_path.relative_to(ROOT)),receipt_sha256=sha(receipt_path),prediction_path=str(prediction.relative_to(ROOT)),prediction_sha256=digest,timings=receipt['timings'],label_counts=receipt['output']['label_counts'])
        record['completed_cases'].append(identifier)
        print('DONE',identifier,receipt['timings'],flush=True)
    except Exception as exc:
        attempt['status']='failed'; attempt['error']=str(exc)
        record['failed_cases'].append(identifier)
        print('FAILED',identifier,str(exc),flush=True)
    finally:
        attempt['ended_at_utc']=now()
        record['results'].append(attempt)
        save(record)
record['ended_at_utc']=now()
save(record)
print('BATCH FINISHED', len(record['completed_cases']), 'completed,',len(record['failed_cases']),'failed',flush=True)
