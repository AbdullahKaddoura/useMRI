"""Score the frozen B5 cohort against its expert annotations, checking provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import nibabel as nib
import numpy as np

from mri_lab.tumor_evaluation import evaluate_tumor

CASE_IDS = [f"BraTS-SSA-{id:05d}-000" for id in (10, 11, 12, 14, 15, 25, 26, 28)]
REVISION = "76608935145af0fb74a74b68f041471aa494f0f6"
MODELS = {
    "monai": {
        "checkpoint": "860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae",
        "commit": "a2fa482971ad70df6077ce5ee4f9ed5ca2ee3dc4",
        "channels": ["t1c", "t1n", "t2w", "t2f"],
    },
    "nnunet": {
        "checkpoint": "229f0ad553624dfbcdb22517e79a9c1fccc6d40bc71335a8fe8add457985854a",
        "commit": "e150ffeed959ee95adcd8890ad3008227a5acb37",
        "channels": ["t1n", "t1c", "t2w", "t2f"],
    },
}


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def summary(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


def score(inputs: Path, predictions: Path, output: Path, model_name: str, batch_path: Path | None) -> dict:
    manifest = json.loads((inputs / "manifest.json").read_text())
    if [case["case_id"] for case in manifest["cases"]] != CASE_IDS or manifest["mirror_revision"] != REVISION:
        raise ValueError("Source manifest does not match the frozen B5 case IDs and revision.")
    expected = MODELS[model_name]
    if batch_path is None:
        raise ValueError("The model requires its batch execution record.")
    batch = json.loads(batch_path.read_text())
    if model_name == "monai":
        if (batch["requested_cases"] != CASE_IDS or batch["model_sha256"] != expected["checkpoint"]
                or batch["execution_environment"] != {"PYTORCH_ENABLE_MPS_FALLBACK": "1", "backend_argument": "mps", "runs": "sequential"}):
            raise ValueError("Baseline batch execution provenance differs from the frozen protocol.")
    else:
        if (batch["requested_cases"] != CASE_IDS or batch["backend"] != "mps"
                or batch["environment"] != {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}):
            raise ValueError("Challenger batch execution provenance differs from the frozen protocol.")
        smoke = json.loads((Path(__file__).resolve().parent / "challenger/smoke-receipt.json").read_text())
    execution_records = {entry["case_id"]: entry for entry in batch["results"]}
    if [entry["case_id"] for entry in batch["results"]] != CASE_IDS:
        raise ValueError("The batch execution record does not account for every frozen case.")
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    frozen_settings = None
    frozen_runtime = None
    for case in manifest["cases"]:
        case_id = case["case_id"]
        result = {"case_id": case_id, "status": "failed"}
        try:
            if case["status"] != "verified":
                raise ValueError("Source manifest not verified.")
            paths = {}
            hashes = {}
            for field in case["files"]:
                channel = field["name"].removesuffix(".nii.gz").split("-")[-1]
                path = inputs / field["path"]
                actual_hash = digest(path)
                if actual_hash != field["provider_sha256"]:
                    raise ValueError(f"Source hash mismatch: {field['name']}")
                paths[channel], hashes[channel] = path, actual_hash
            folder = predictions / case_id
            receipt = json.loads((folder / "receipt.json").read_text())
            if (receipt["case_id"] != case_id or receipt["model"]["model_sha256"] != expected["checkpoint"]
                    or receipt["model"]["commit"] != expected["commit"]):
                raise ValueError("Prediction receipt checkpoint/case mismatch.")
            if [item["channel"] for item in receipt["inputs"]] != expected["channels"]:
                raise ValueError("Prediction receipt input sequence order differs from the model contract.")
            if any(item["sha256"] != hashes[item["channel"]] for item in receipt["inputs"]):
                raise ValueError("Prediction receipt differs from verified MRI input hashes.")
            predicted_path = folder / receipt["output"]["file"]
            if digest(predicted_path) != receipt["output"]["sha256"]:
                raise ValueError("Prediction receipt output hash mismatch.")
            settings = receipt["settings"]
            runtime = receipt["runtime"]
            if model_name == "monai":
                execution = execution_records[case_id]
                if (execution["status"] != "completed" or not execution["fallback_warning_observed"]
                        or execution["receipt_sha256"] != digest(folder / "receipt.json")
                        or execution["prediction_sha256"] != receipt["output"]["sha256"]
                        or runtime["inference_script_sha256"] != "bf5313394993b9dbb36de21c44b605ecfff15b494b462756b946d4c2f0f37a60"):
                    raise ValueError("Baseline execution record does not verify this prediction.")
            if model_name == "nnunet":
                execution = execution_records[case_id]
                if (execution["status"] != "completed"
                        or execution["receipt_sha256"] != digest(folder / "receipt.json")
                        or execution["prediction_sha256"] != receipt["output"]["sha256"]
                        or runtime != smoke["runtime"] or settings != smoke["settings"]
                        or receipt["model"] != smoke["model"]):
                    raise ValueError("Challenger execution does not match the qualified smoke configuration.")
                if (receipt["model"]["artifact_sha256"]["dataset.json"] != "b6d3b1d004dd246e3cd2ca9531c901e570ccb2035af93583bf604fe69e109c80"
                        or receipt["model"]["artifact_sha256"]["plans.json"] != "2ffb96aaf4a1f192554a4dcc474057b37fb00981d9b320fd8b1688e8d5e42836"
                        or settings["normalized_label_map"] != {"0": 0, "1": 2, "2": 1, "3": 4}
                        or settings["fold"] != "all" or settings["tile_step_size"] != 0.5
                        or settings["test_time_mirroring"] is not False or settings["use_gaussian"] is not True):
                    raise ValueError("Challenger artifacts or inference settings differ from the protocol.")
                raw_path = folder / receipt["output"]["raw_file"]
                if digest(raw_path) != receipt["output"]["raw_sha256"]:
                    raise ValueError("Raw challenger prediction hash mismatch.")
                raw_image = nib.load(raw_path)
                canonical_image = nib.load(predicted_path)
                raw = np.asarray(raw_image.dataobj)
                if (raw.shape != canonical_image.shape
                        or not np.allclose(raw_image.affine, canonical_image.affine, atol=1e-4, rtol=0)
                        or not set(np.unique(raw)).issubset({0, 1, 2, 3})
                        or not np.array_equal(np.asarray([0, 2, 1, 4], dtype=np.uint8)[raw.astype(np.uint8)], np.asarray(canonical_image.dataobj))):
                    raise ValueError("Canonical challenger labels differ from the declared raw-label remap.")
            if model_name == "monai" and (
                receipt["model"]["official_config_sha256"] != "22dead767f9bfcd6e3e7cbf5353ef1641e52f37acd9a20cc346361c1e603cf9e"
                or receipt["runtime"]["backend"] != "mps" or receipt["runtime"]["dtype"] != "float32"
                or settings["roi_size"] != [128, 128, 96] or settings["overlap"] != 0.5
                or settings["threshold"] != 0.5 or settings["sw_batch_size"] != 1):
                raise ValueError("Baseline run differs from the parity-tested settings.")
            if frozen_settings is None:
                frozen_settings, frozen_runtime = settings, runtime
            elif settings != frozen_settings or runtime != frozen_runtime:
                raise ValueError("Model settings or runtime changed across the frozen evaluation cohort.")
            metrics = evaluate_tumor(paths["seg"], predicted_path)
            (output / f"{case_id}.json").write_text(json.dumps(metrics, indent=2, allow_nan=False)+"\n")
            result.update(status="scored", regions=metrics["regions"], model=receipt["model"],
                          runtime=receipt["runtime"], timings=receipt["timings"],
                          prediction_sha256=receipt["output"]["sha256"], reference_sha256=hashes["seg"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            result["reason"] = str(error)
        cases.append(result)
    metric_names = ("dice", "hd95_mm", "relative_volume_error_percent", "absolute_volume_error_ml")
    region_summary = {region: {metric: summary([case["regions"][region][metric] for case in cases
                                                if case["status"] == "scored" and case["regions"][region][metric] is not None])
                               for metric in metric_names} for region in ("WT", "TC", "ET")}
    cohort = {"model": model_name, "dataset": manifest["dataset"], "dataset_revision": REVISION,
              "selection_rule": manifest["selection_rule"], "selected": len(CASE_IDS),
              "scored": sum(case["status"] == "scored" for case in cases), "settings": frozen_settings,
              "cases": cases, "summary": region_summary}
    (output / "cohort-results.json").write_text(json.dumps(cohort, indent=2, allow_nan=False)+"\n")
    return cohort


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--batch-record", type=Path, help="Required model batch execution provenance")
    args = parser.parse_args()
    cohort = score(args.inputs, args.predictions, args.output, args.model, args.batch_record)
    print(json.dumps({key: cohort[key] for key in ("model", "selected", "scored", "summary")}, indent=2))
    return 0 if cohort["selected"] == cohort["scored"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
