"""Reproduce the sequential B5 challenger invocation with the fixed MPS configuration."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


CASE_IDS = [f"BraTS-SSA-{id:05d}-000" for id in (10, 11, 12, 14, 15, 25, 26, 28)]
REVISION = "76608935145af0fb74a74b68f041471aa494f0f6"
CHANNELS = ("t1n", "t1c", "t2w", "t2f")


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    root, runtime = args.inputs.resolve(), args.runtime.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if [case["case_id"] for case in manifest["cases"]] != CASE_IDS or manifest["mirror_revision"] != REVISION:
        raise ValueError("Manifest is not the frozen B5 cohort.")
    result_path = runtime / "batch-record.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    (runtime / "logs").mkdir(exist_ok=True)
    records = {"requested_cases": CASE_IDS, "environment": {"PYTORCH_ENABLE_MPS_FALLBACK": "1"},
               "backend": "mps", "results": []}
    for case in manifest["cases"]:
        identifier = case["case_id"]
        record = {"case_id": identifier}
        case_path = root / identifier
        output = runtime / "predictions" / identifier
        try:
            if case["status"] != "verified":
                raise ValueError("Input manifest is not verified")
            files = {field["name"]: field for field in case["files"]}
            for channel in CHANNELS:
                name = f"{identifier}-{channel}.nii.gz"
                if sha(case_path / name) != files[name]["provider_sha256"]:
                    raise ValueError(f"Input hash mismatch: {name}")
            command = [str(runtime / ".venv/bin/python"), str(runtime / "infer_case.py"),
                       str(case_path), "--predictions", str(runtime / "predictions"), "--backend", "mps"]
            print("RUN", identifier, flush=True)
            log = runtime / "logs" / f"{identifier}.log"
            start = time.perf_counter()
            with log.open("x") as stream:
                completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                           env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"})
            record.update(batch_wall_seconds=time.perf_counter() - start, exit_code=completed.returncode)
            if completed.returncode != 0:
                raise RuntimeError(log.read_text()[-1000:])
            receipt = output / "receipt.json"
            result = json.loads(receipt.read_text())
            if (result["runtime"]["backend"] != "mps" or result["runtime"]["mps_fallback_env"] != "1"
                    or sha(output / result["output"]["file"]) != result["output"]["sha256"]
                    or sha(output / result["output"]["raw_file"]) != result["output"]["raw_sha256"]):
                raise ValueError("Receipt or output provenance mismatch.")
            record.update(status="completed", receipt_sha256=sha(receipt),
                          prediction_sha256=result["output"]["sha256"], timings=result["timings"])
            print("DONE", identifier, result["timings"], flush=True)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            record.update(status="failed", error=str(error))
            print("FAIL", identifier, str(error), flush=True)
        records["results"].append(record)
        temporary = result_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(records, indent=2, allow_nan=False)+"\n")
        temporary.replace(result_path)
    return 0 if all(x["status"] == "completed" for x in records["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
