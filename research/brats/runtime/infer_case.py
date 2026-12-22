"""Run the pinned MONAI BraTS 0.5.5 artifact on one four-channel preprocessed MRI.

This script only opens the four MRI inputs. References are reserved for evaluation.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import resource
import sys
import tempfile
from time import perf_counter

import monai
from monai.inferers import SlidingWindowInferer
from monai.networks.nets import SegResNet
from monai.transforms import Activations, AsDiscrete, Compose, LoadImaged, NormalizeIntensityd
import nibabel as nib
import numpy as np
import torch


ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "runtime" / "inference.upstream.json"
MODEL = ROOT / "bundle" / "models" / "model.pt"
MODEL_SHA256 = "860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae"
BUNDLE_COMMIT = "a2fa482971ad70df6077ce5ee4f9ed5ca2ee3dc4"
CHANNELS = ("t1c", "t1n", "t2w", "t2f")
ROI = (128, 128, 96)
OVERLAP = 0.5
THREADS = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for chunk in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inputs(case: Path):
    paths = [case / f"{case.name}-{channel}.nii.gz" for channel in CHANNELS]
    if len(set(paths)) != 4 or any(not path.is_file() for path in paths):
        raise ValueError("Exactly four documented T1c, T1n, T2w, T2f files are required.")
    first = nib.load(paths[0])
    records = []
    for path, channel in zip(paths, CHANNELS):
        image = nib.load(path)
        if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
            raise ValueError(f"{channel}: expected NIfTI input")
        if len(image.shape) != 3 or image.shape != first.shape or min(image.shape) <= 0:
            raise ValueError(f"{channel}: invalid or mismatched 3D shape")
        affine = image.affine
        if not np.isfinite(affine).all() or not np.allclose(affine[3], (0, 0, 0, 1), atol=1e-8, rtol=0):
            raise ValueError(f"{channel}: invalid affine matrix")
        if abs(np.linalg.det(affine[:3, :3])) < 1e-6 or not np.allclose(
            affine.T[:3].dot(affine[:, :3]), np.eye(3), atol=1e-3, rtol=0
        ):
            raise ValueError(f"{channel}: expected an orthonormal 1 mm affine")
        if image.header.get_xyzt_units()[0] != "mm":
            raise ValueError(f"{channel}: input must declare millimeter spatial units")
        if not np.allclose(image.header.get_zooms()[:3], (1, 1, 1), atol=1e-3, rtol=0):
            raise ValueError(f"{channel}: expected 1 mm isotropic voxel spacing")
        if not np.allclose(affine, first.affine, atol=1e-4, rtol=0):
            raise ValueError(f"{channel}: spatial grid differs from the T1c grid")
        data = image.get_fdata(dtype=np.float32, caching="unchanged")
        if not np.isfinite(data).all() or not np.any(data):
            raise ValueError(f"{channel}: nonfinite or empty MRI input")
        records.append({
            "channel": channel,
            "file": path.name,
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "shape": list(image.shape),
            "affine": affine.tolist(),
            "voxel_spacing_mm": list(map(float, image.header.get_zooms()[:3])),
            "orientation": "".join(nib.aff2axcodes(affine)),
        })
        del data
    return paths, first, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id")
    parser.add_argument("--backend", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if Path(args.case_id).name != args.case_id or not args.case_id.startswith("BraTS-SSA-"):
        parser.error("Use the frozen BraTS-SSA case identifier, without a path.")
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    start = perf_counter()
    case = ROOT / "inputs" / args.case_id
    output_dir = ROOT / ("predictions" if args.backend == "cpu" else "runtime/mps-predictions") / args.case_id
    if output_dir.exists():
        raise FileExistsError(f"Predictions already exist: {output_dir}")
    if args.backend == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this runtime.")
    device = torch.device(args.backend)
    if (version("torch"), version("monai"), version("numpy")) != ("2.4.0", "1.4.0", "1.24.4"):
        raise RuntimeError("The installed runtime does not match the pinned inference dependencies.")

    print("Validating four MRI input files and model integrity", flush=True)
    paths, first, inputs = validate_inputs(case)
    checkpoint_hash = sha256(MODEL)
    if checkpoint_hash != MODEL_SHA256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {checkpoint_hash}")
    config = json.loads(CONFIG.read_text())
    network_args = dict(config["network_def"])
    assert network_args.pop("_target_") == "SegResNet"

    # Match the two official preprocessing transforms; neither changes the spatial grid.
    preprocessing = Compose([
        LoadImaged(keys="image", image_only=False),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ])
    print("Running official channel-wise nonzero normalization", flush=True)
    image = preprocessing({"image": [str(path) for path in paths]})["image"]
    if tuple(image.shape) != (4, *first.shape) or not torch.isfinite(image).all():
        raise ValueError("Preprocessing produced an invalid tensor.")
    image = image.as_tensor().unsqueeze(0).to(device=device, dtype=torch.float32)
    torch.manual_seed(0)
    network = SegResNet(**network_args).to(device=device, dtype=torch.float32)
    checkpoint = torch.load(MODEL, map_location="cpu", weights_only=True)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    network.load_state_dict(state, strict=True)
    network.eval()

    inferer = SlidingWindowInferer(roi_size=ROI, sw_batch_size=1, overlap=OVERLAP, progress=True)
    print(f"Beginning {device.type} float32 inference: ROI={ROI}, overlap={OVERLAP}, threads={THREADS}", flush=True)
    inference_start = perf_counter()
    with torch.inference_mode():
        logits = inferer(image, network)[0].to("cpu")
    inference_seconds = perf_counter() - inference_start
    if tuple(logits.shape) != (3, *first.shape) or not torch.isfinite(logits).all():
        raise RuntimeError("Model produced invalid or nonfinite output logits.")
    print(f"Inference finished in {inference_seconds:.2f} seconds", flush=True)
    # The upstream Invertd is spatially identity here because loading and intensity
    # normalization are the only preprocessing transforms. Preserve the source affine.
    channels = AsDiscrete(threshold=0.5)(Activations(sigmoid=True)(logits))
    prediction = torch.where(channels[2] > 0, 4,
        torch.where(channels[0] > 0, 1, torch.where(channels[1] > 0, 2, 0)))
    values = prediction.numpy().astype(np.uint8)
    unique, counts = np.unique(values, return_counts=True)
    count_by_label = {str(int(value)): int(count) for value, count in zip(unique, counts)}
    if not set(unique).issubset({0, 1, 2, 4}):
        raise RuntimeError("Prediction contains unexpected labels.")
    if any(sha256(path) != record["sha256"] for path, record in zip(paths, inputs)):
        raise RuntimeError("A source image changed during inference.")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".inference-", dir=output_dir.parent) as stage_path:
        stage = Path(stage_path)
        destination = stage / "prediction.nii.gz"
        header = first.header.copy()
        header.set_data_dtype(np.uint8)
        header.set_slope_inter(None, None)
        header.set_intent("label")
        header["descrip"] = b"MONAI brats_mri_segmentation 0.5.5 research"
        output = nib.Nifti1Image(values, first.affine, header=header)
        nib.save(output, destination)
        saved = nib.load(destination)
        saved_data = np.asanyarray(saved.dataobj)
        if saved.shape != first.shape or not np.allclose(saved.affine, first.affine, atol=1e-4, rtol=0):
            raise RuntimeError("Saved prediction grid does not match the source MRI.")
        if saved_data.dtype != np.uint8 or not np.array_equal(saved_data, values):
            raise RuntimeError("Saved output label data differ from the prediction.")
        resource_usage = resource.getrusage(resource.RUSAGE_SELF)
        peak_rss_bytes = resource_usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        receipt = {
            "case_id": args.case_id,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "intended_use": "Research and education",
            "model": {
                "id": "MONAI/brats_mri_segmentation",
                "version": "0.5.5",
                "commit": BUNDLE_COMMIT,
                "model_sha256": checkpoint_hash,
                "official_config_sha256": sha256(CONFIG),
                "architecture": config["network_def"],
                "source": f"https://huggingface.co/MONAI/brats_mri_segmentation/tree/{BUNDLE_COMMIT}",
                "license": "Apache-2.0",
            },
            "runtime": {
                "python": platform.python_version(),
                "os": platform.platform(),
                "machine": platform.machine(),
                "backend": device.type,
                "dtype": "float32",
                "mixed_precision": False,
                "torch_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(),
                "packages": {name: version(name) for name in ("torch", "monai", "numpy", "nibabel")},
                "environment_lock_sha256": sha256(ROOT / "runtime/runtime-lock.txt"),
                "inference_script_sha256": sha256(Path(__file__)),
            },
            "settings": {
                "channel_order": list(CHANNELS),
                "preprocessing": "Official LoadImaged and NormalizeIntensityd(nonzero=True,channel_wise=True)",
                "roi_size": list(ROI), "sw_batch_size": 1, "overlap": OVERLAP,
                "blending": "constant", "padding": "constant zero", "dataloader_workers": 0,
                "eval_mode": True, "threshold": 0.5, "threshold_operator": ">=",
                "postprocessing": "Official sigmoid, threshold, ET priority 4, TC priority 1, WT priority 2, else 0",
                "spatial_output": "Original T1c grid; no spatial preprocessing transform to invert",
                "changes_from_bundle_defaults": [
                    "CPU or explicit MPS float32 device; AMP disabled",
                    "128x128x96 sliding ROI instead of 240x240x160",
                    "Direct single-case invocation, no dataloader workers or shuffle",
                    "NIfTI writer preserves T1c shape and affine; exact equivalent spatial mapping",
                ],
            },
            "inputs": inputs,
            "output": {
                "file": destination.name,
                "sha256": sha256(destination),
                "shape": list(saved.shape),
                "affine": saved.affine.tolist(),
                "dtype": "uint8",
                "label_counts": count_by_label,
                "voxel_volume_mm3": float(abs(np.linalg.det(saved.affine[:3, :3]))),
            },
            "timings": {"inference_seconds": inference_seconds, "total_seconds": perf_counter() - start,
                        "peak_rss_bytes": peak_rss_bytes},
        }
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stage.rename(output_dir)
    print(f"Completed {args.case_id}: {output_dir}", flush=True)
    print(json.dumps({"label_counts": count_by_label, **receipt["timings"]}), flush=True)


if __name__ == "__main__":
    main()
