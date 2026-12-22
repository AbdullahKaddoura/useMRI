"""Prepare a frozen BraTS cohort in a separate experiment directory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def materialize(path: Path, url: str, expected: str) -> None:
    if path.exists():
        if sha256(path) != expected:
            raise ValueError(f"Existing file has unexpected checksum: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        partial = Path(stream.name)
    try:
        subprocess.run(["curl", "-fL", "--retry", "2", url, "-o", str(partial)], check=True)
        if sha256(partial) != expected:
            raise ValueError(f"Downloaded file has unexpected checksum: {path}")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def copy_verified(source: Path, destination: Path) -> None:
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise ValueError(f"Existing file differs from the frozen artifact: {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--input-manifest", type=Path, default=HERE / "input-manifest.json", help="Frozen case manifest; defaults to the B4 pilot")
    args = parser.parse_args()
    root = args.directory.resolve()
    inputs = json.loads(args.input_manifest.read_text())
    bundle = json.loads((HERE / "bundle-manifest.json").read_text())
    for case in inputs["cases"]:
        for item in case["files"]:
            materialize(root / "inputs" / item["path"], item["url"], item["provider_sha256"])
    for item in bundle["files"]:
        materialize(root / "bundle" / item["path"], item["url"], item["sha256"])
    for name in ("infer_case.py", "runtime-lock.txt", "inference.upstream.json"):
        copy_verified(HERE / "runtime" / name, root / "runtime" / name)
    copy_verified(args.input_manifest, root / "inputs" / "manifest.json")
    copy_verified(HERE / "bundle-manifest.json", root / "bundle" / "manifest.json")
    print(f"Verified frozen data, model and runtime files in {root}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
