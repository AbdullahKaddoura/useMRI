"""Pinned nnU-Net BraTS2021 challenger — input four scans only, output canonical BraTS label map."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'model'
MODEL_SHA256 = '229f0ad553624dfbcdb22517e79a9c1fccc6d40bc71335a8fe8add457985854a'
MODEL_REV = 'e150ffeed959ee95adcd8890ad3008227a5acb37'
EXPECTED_HASHES = {'dataset.json': 'b6d3b1d004dd246e3cd2ca9531c901e570ccb2035af93583bf604fe69e109c80',
                   'plans.json': '2ffb96aaf4a1f192554a4dcc474057b37fb00981d9b320fd8b1688e8d5e42836',
                   'fold_all/checkpoint_final.safetensors': MODEL_SHA256}
CHANNELS = ('t1n', 't1c', 't2w', 't2f')
CANONICAL_MAP = {0: 0, 1: 2, 2: 1, 3: 4}
THREADS = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model() -> dict:
    for name, expected in EXPECTED_HASHES.items():
        path = MODEL / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Missing or mismatched model artifact: {path}')
    dataset = json.loads((MODEL/'dataset.json').read_text())
    if dataset['channel_names'] != {'0': 'T1', '1': 'T1ce', '2': 'T2', '3': 'Flair'}:
        raise ValueError('Model channel contract changed.')
    if dataset['labels'] != {'background': 0, 'whole tumor': [1,2,3], 'tumor core': [2,3], 'enhancing tumor': [3]} or dataset['regions_class_order'] != [1,2,3]:
        raise ValueError('Model label contract changed.')
    return dataset


def validate_inputs(case: Path):
    import nibabel as nib
    import numpy as np
    paths = [case/f'{case.name}-{channel}.nii.gz' for channel in CHANNELS]
    if any(not p.is_file() for p in paths):
        raise ValueError('Missing required MRI channel(s): T1n/T1c/T2w/FLAIR.')
    first = nib.load(paths[0]); records=[]
    for path, channel in zip(paths, CHANNELS):
        img=nib.load(path)
        if not isinstance(img,(nib.Nifti1Image,nib.Nifti2Image)) or len(img.shape)!=3 or img.shape!=first.shape or min(img.shape)<=0:
            raise ValueError(f'{channel}: expected matched nonempty 3D NIfTI')
        affine=img.affine
        if not np.isfinite(affine).all() or not np.allclose(affine[3],(0,0,0,1),atol=1e-8,rtol=0) or not np.allclose(affine[:3,:3].T@affine[:3,:3],np.eye(3),atol=1e-3,rtol=0):
            raise ValueError(f'{channel}: expected orthonormal affine at 1 mm spacing')
        if img.header.get_xyzt_units()[0]!='mm' or not np.allclose(img.header.get_zooms()[:3],(1,1,1),atol=1e-3,rtol=0):
            raise ValueError(f'{channel}: expected millimeter units and 1 mm spacing')
        if not np.allclose(affine,first.affine,atol=1e-4,rtol=0):
            raise ValueError(f'{channel}: spatial grid differs from T1n')
        values=img.get_fdata(dtype=np.float32,caching='unchanged')
        if not np.isfinite(values).all() or not np.any(values):
            raise ValueError(f'{channel}: nonfinite or empty data')
        records.append({'channel':channel,'file':path.name,'sha256':sha256(path),'shape':list(img.shape),'affine':affine.tolist(),'orientation':''.join(nib.aff2axcodes(affine))})
        del values
    return paths,first,records


def canonicalize(raw, reference, destination: Path):
    import nibabel as nib
    import numpy as np
    if raw.shape!=reference.shape or not np.allclose(raw.affine,reference.affine,atol=1e-4,rtol=0):
        raise RuntimeError('Raw prediction grid differs from source MRI.')
    values=np.asanyarray(raw.dataobj)
    if not np.isfinite(values).all() or not set(np.unique(values)).issubset(CANONICAL_MAP):
        raise RuntimeError('Raw prediction contains unexpected label values.')
    canonical=np.asarray([CANONICAL_MAP[i] for i in range(4)],dtype=np.uint8)[values.astype(np.uint8)]
    header=reference.header.copy(); header.set_data_dtype(np.uint8);header.set_slope_inter(None,None);header.set_intent('label')
    header['descrip']=b'nnUNet BraTS2021 fold_all canonical labels research'
    nib.save(nib.Nifti1Image(canonical,reference.affine,header=header),destination)
    reread=nib.load(destination); reread_data=np.asanyarray(reread.dataobj)
    if reread.shape!=reference.shape or not np.allclose(reread.affine,reference.affine,atol=1e-4,rtol=0) or not np.array_equal(reread_data,canonical):
        raise RuntimeError('Canonical NIfTI failed readback verification.')
    labels,counts=np.unique(canonical,return_counts=True)
    return {str(int(l)):int(c) for l,c in zip(labels,counts)}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path)
    parser.add_argument('--predictions',type=Path,required=True)
    parser.add_argument('--backend',choices=('mps','cpu'),default='mps')
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args(); start=perf_counter()
    case=args.case.resolve(); out=args.predictions.resolve()/case.name
    verify_model(); paths,first,inputs=validate_inputs(case)
    if args.verify_only:
        print(f'Verified model and four input files: {case.name}'); return
    if out.exists(): raise FileExistsError(f'Prediction already exists: {out}')
    if version('nnunetv2')!='2.9.0' or version('torch')!='2.13.0' or version('numpy')!='2.5.5':
        raise RuntimeError('Runtime package version differs from pinned versions.')
    import torch
    import nibabel as nib
    # Set backend before network construction; use a separate process per case.
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    if args.backend=='mps' and not torch.backends.mps.is_available(): raise RuntimeError('MPS unavailable; use CPU as separately declared setting.')
    torch.set_num_threads(THREADS);torch.set_num_interop_threads(1);torch.manual_seed(0)
    predictor=nnUNetPredictor(tile_step_size=.5,use_gaussian=True,use_mirroring=False,perform_everything_on_device=False,device=torch.device(args.backend),verbose=False,verbose_preprocessing=False,allow_tqdm=True)
    predictor.initialize_from_trained_model_folder(str(MODEL),use_folds=('all',),checkpoint_name='checkpoint_final.safetensors')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.nnunet-',dir=out.parent) as temp:
        stage=Path(temp); raw=stage/'raw_prediction.nii.gz'; canonical=stage/'prediction.nii.gz'
        print(f'Run {case.name}: {args.backend}, 128³, overlap=.5, fold_all, no mirroring',flush=True)
        s=perf_counter()
        predictor.predict_from_files_sequential([[str(path) for path in paths]],[str(raw).removesuffix('.nii.gz')],save_probabilities=False,overwrite=False)
        sec=perf_counter()-s
        counts=canonicalize(nib.load(raw),first,canonical)
        if any(sha256(path)!=record['sha256'] for path,record in zip(paths,inputs)):
            raise RuntimeError('An input changed during inference.')
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
        receipt={'case_id':case.name,'completed_at':datetime.now(timezone.utc).isoformat(),'intended_use':'research and education',
            'model':{'id':'MIC-DKFZ/nnUNet_brats2021','version':'nnUNetTrainer__nnUNetPlans__3d_fullres/fold_all','commit':MODEL_REV,'model_sha256':MODEL_SHA256,'artifact_sha256':EXPECTED_HASHES,'weights_license':'CC-BY-NC-4.0'},
            'runtime':{'backend':args.backend,'python':platform.python_version(),'os':platform.platform(),'packages':{p:version(p) for p in ('nnunetv2','torch','numpy','nibabel','safetensors','SimpleITK')},'torch_threads':THREADS,'torch_interop_threads':1,'script_sha256':sha256(Path(__file__)),'runtime_lock_sha256':sha256(ROOT/'runtime-lock.txt'),'mps_fallback_env':os.getenv('PYTORCH_ENABLE_MPS_FALLBACK','unset')},
            'settings':{'channel_order':list(CHANNELS),'fold':'all','tile_step_size':.5,'patch_shape':[128,128,128],'use_gaussian':True,'test_time_mirroring':False,'accumulation_device':'cpu','preprocessing':'official nnU-Net DefaultPreprocessor; 1mm; per-channel masked z-score','raw_labels':{'0':'background','1':'whole-only/edema','2':'nonenhancing core','3':'enhancing'},'normalized_label_map':CANONICAL_MAP},
            'inputs':inputs,'output':{'file':canonical.name,'sha256':sha256(canonical),'shape':list(first.shape),'affine':first.affine.tolist(),'dtype':'uint8','label_counts':counts,'raw_file':raw.name,'raw_sha256':sha256(raw)},
            'timings':{'inference_seconds':sec,'total_seconds':perf_counter()-start,'peak_rss_bytes':rss}}
        (stage/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
        stage.rename(out)
    print(json.dumps({'case_id':case.name,'inference_seconds':sec,'peak_rss_bytes':rss,'counts':counts}),flush=True)

if __name__=='__main__': main()
