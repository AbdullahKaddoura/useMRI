"""Compare fixed-model B5 evaluations by subject and region, with paired denominators."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from score_cohort import CASE_IDS

REGIONS = ("WT", "TC", "ET")
METRICS = ("dice", "hd95_mm", "relative_volume_error_percent", "absolute_volume_error_ml")


def compare(baseline: dict, challenger: dict) -> dict:
    if baseline["model"] != "monai" or challenger["model"] != "nnunet":
        raise ValueError("Unexpected model identities.")
    if baseline["dataset_revision"] != challenger["dataset_revision"]:
        raise ValueError("Dataset revisions differ.")
    first, second = baseline["cases"], challenger["cases"]
    if [x["case_id"] for x in first] != CASE_IDS or [x["case_id"] for x in second] != CASE_IDS:
        raise ValueError("The model results do not contain the same frozen cohort.")
    pairs = []
    for a, b in zip(first, second):
        row = {"case_id": a["case_id"], "baseline_status": a["status"], "challenger_status": b["status"]}
        if a["status"] == b["status"] == "scored":
            if a["reference_sha256"] != b["reference_sha256"]:
                raise ValueError(f"Reference mask differs for {row['case_id']}")
            row["regions"] = {region: {metric: {"baseline": a["regions"][region][metric],
                                               "challenger": b["regions"][region][metric]}
                                      for metric in METRICS} for region in REGIONS}
            row["inference_seconds"] = {"baseline": a["timings"]["inference_seconds"], "challenger": b["timings"]["inference_seconds"]}
        else:
            row["failures"] = {"baseline": a.get("reason"), "challenger": b.get("reason")}
        pairs.append(row)
    summary = {}
    for region in REGIONS:
        summary[region] = {}
        for metric in METRICS:
            measurements = [p["regions"][region][metric] for p in pairs if "regions" in p]
            valid = [entry for entry in measurements if entry["baseline"] is not None and entry["challenger"] is not None]
            differences = [entry["challenger"] - entry["baseline"] for entry in valid]
            info = {"n_pairs": len(valid), "baseline_mean": statistics.mean(entry["baseline"] for entry in valid) if valid else None,
                    "challenger_mean": statistics.mean(entry["challenger"] for entry in valid) if valid else None,
                    "mean_delta": statistics.mean(differences) if differences else None,
                    "median_delta": statistics.median(differences) if differences else None}
            if metric == "dice":
                info["challenger_wins"] = sum(delta > 0 for delta in differences)
                info["baseline_wins"] = sum(delta < 0 for delta in differences)
                info["ties"] = sum(delta == 0 for delta in differences)
            summary[region][metric] = info
    return {"selected": len(CASE_IDS), "pairs_scored": sum("regions" in x for x in pairs),
            "dataset_revision": baseline["dataset_revision"], "regions": summary, "cases": pairs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("challenger", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = compare(json.loads(args.baseline.read_text()), json.loads(args.challenger.read_text()))
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result["regions"], indent=2))


if __name__ == "__main__":
    main()
