"""Materialize the pinned challenger runtime sources and model artifacts outside Git."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent / "challenger" / "runtime"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((HERE / "model-manifest.json").read_text())
    for item in manifest["files"]:
        target = runtime / "model" / item["path"]
        if target.exists():
            if sha(target) != item["sha256"] or target.stat().st_size != item["size_bytes"]:
                raise ValueError(f"Existing model artifact is mismatched: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            partial = Path(stream.name)
        try:
            subprocess.run(["curl", "-fL", "--retry", "2", item["source_url"], "-o", str(partial)], check=True)
            if sha(partial) != item["sha256"] or partial.stat().st_size != item["size_bytes"]:
                raise ValueError(f"Downloaded model artifact is mismatched: {target}")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    for name in ("infer_case.py", "runtime-lock.txt", "model-manifest.json"):
        src, dst = HERE / name, runtime / name
        if dst.exists():
            if sha(src) != sha(dst):
                raise ValueError(f"Existing runtime file differs: {dst}")
        else:
            shutil.copyfile(src, dst)
    print("Verified three pinned model artifacts and runtime source files.")


if __name__ == "__main__":
    main()
