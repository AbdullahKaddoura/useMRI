"""Verify frozen BraTS inputs and prediction receipts, then score every subject."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys


SOURCE_MODEL_SHA256 = "860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae"
SOURCE_MODEL_COMMIT = "a2fa482971ad70df6077ce5ee4f9ed5ca2ee3dc4"
SOURCE_CONFIG_SHA256 = "22dead767f9bfcd6e3e7cbf5353ef1641e52f37acd9a20cc346361c1e603cf9e"
CHANNELS = ["t1c", "t1n", "t2w", "t2f"]
REGIONS = ["ET", "TC", "WT"]
PILOT_CASES = ["BraTS-SSA-00002-000", "BraTS-SSA-00007-000", "BraTS-SSA-00008-000"]
DATASET_REVISION = "76608935145af0fb74a74b68f041471aa494f0f6"


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Case directories with frozen manifest.json")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.inputs / "manifest.json").read_text())
    ids = [case["case_id"] for case in manifest["cases"]]
    if ids != PILOT_CASES or manifest["mirror_revision"] != DATASET_REVISION:
        raise ValueError("The manifest differs from the frozen pilot cohort or dataset revision.")
    args.output.mkdir(parents=True, exist_ok=False)
    case_results = []
    fixed_settings = None
    fixed_runtime = None
    for case in manifest["cases"]:
        case_id = case["case_id"]
        result = {"case_id": case_id, "status": "failed"}
        try:
            if case["status"] != "verified":
                raise ValueError("Source data was not verified.")
            paths = {}
            for entry in case["files"]:
                file = args.inputs / entry["path"]
                channel = entry["name"].removesuffix(".nii.gz").split("-")[-1]
                if digest(file) != entry["provider_sha256"]:
                    raise ValueError(f"Source hash mismatch: {entry['name']}")
                paths[channel] = file
            folder = args.predictions / case_id
            receipt = json.loads((folder / "receipt.json").read_text())
            if (receipt["case_id"] != case_id
                    or receipt["model"]["model_sha256"] != SOURCE_MODEL_SHA256
                    or receipt["model"]["official_config_sha256"] != SOURCE_CONFIG_SHA256
                    or receipt["model"]["commit"] != SOURCE_MODEL_COMMIT):
                raise ValueError("Prediction receipt model, configuration or subject mismatch.")
            if [record["channel"] for record in receipt["inputs"]] != CHANNELS:
                raise ValueError("Receipt inputs differ from the required four-channel contract.")
            for record in receipt["inputs"]:
                if digest(paths[record["channel"]]) != record["sha256"]:
                    raise ValueError(f"Inference input hash mismatch: {record['channel']}")
            prediction = folder / receipt["output"]["file"]
            if digest(prediction) != receipt["output"]["sha256"]:
                raise ValueError("Prediction hash mismatch.")
            settings = receipt["settings"]
            runtime = receipt["runtime"]
            if (runtime["backend"] != "cpu" or runtime["dtype"] != "float32"
                    or settings["roi_size"] != [128, 128, 96] or settings["overlap"] != 0.5
                    or settings["threshold"] != 0.5 or settings["sw_batch_size"] != 1):
                raise ValueError("Inference does not match the prespecified evaluation configuration.")
            if fixed_settings is None:
                fixed_settings, fixed_runtime = settings, runtime
            elif settings != fixed_settings or runtime != fixed_runtime:
                raise ValueError("Inference settings/runtime changed across cases.")
            metrics_path = args.output / f"{case_id}.json"
            subprocess.run([
                sys.executable, "-m", "mri_lab.tumor_evaluation",
                str(paths["seg"]), str(prediction), "--output", str(metrics_path),
            ], check=True)
            metrics = json.loads(metrics_path.read_text())
            result.update(status="scored", timings=receipt["timings"], regions=metrics["regions"],
                          prediction_sha256=receipt["output"]["sha256"], reference_sha256=digest(paths["seg"]))
        except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
            result["reason"] = str(error)
        case_results.append(result)

    summaries = {}
    for region in REGIONS:
        summaries[region] = {}
        for metric in ("dice", "hd95_mm"):
            values = [case["regions"][region][metric] for case in case_results if case["status"] == "scored"
                      and case["regions"][region][metric] is not None]
            summaries[region][metric] = {"n": len(values), "mean": statistics.mean(values) if values else None,
                                          "median": statistics.median(values) if values else None,
                                          "min": min(values) if values else None, "max": max(values) if values else None}
    result = {"dataset": manifest["dataset"], "dataset_revision": manifest["mirror_revision"],
              "selection_rule": manifest["selection_rule"], "selected": len(ids),
              "scored": sum(case["status"] == "scored" for case in case_results),
              "settings": fixed_settings, "runtime": fixed_runtime, "cases": case_results,
              "summary": summaries}
    (args.output / "cohort-results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"selected": result["selected"], "scored": result["scored"], "summary": summaries}, indent=2))
    return 0 if result["scored"] == result["selected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
