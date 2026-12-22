"""Command-line entry point for running the research engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import run_scan
from .runner import MINDSNAP_ID, MODEL_ID, MODEL_IDS, model_manifest
from .tumor_pipeline import run_tumor
from .tumor_runner import tumor_model_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mri-lab")
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models", help="List available models")
    models.add_argument("--tumor-runtime", type=Path)
    run = commands.add_parser("run", help="Segment one local brain MRI")
    run.add_argument("input", type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--sequence", required=True, choices=["T1w"])
    run.add_argument("--backend", choices=["auto", "metal", "cpu"], default="auto")
    run.add_argument("--model", choices=MODEL_IDS, default=MODEL_ID)
    tumor = commands.add_parser("run-tumor", help="Segment a local four-sequence brain MRI")
    tumor.add_argument("--t1n", required=True, type=Path)
    tumor.add_argument("--t1c", required=True, type=Path)
    tumor.add_argument("--t2w", required=True, type=Path)
    tumor.add_argument("--t2f", required=True, type=Path)
    tumor.add_argument("--output", required=True, type=Path)
    tumor.add_argument("--runtime", required=True, type=Path)
    tumor.add_argument("--backend", choices=["mps", "cpu"], default="mps")
    serve = commands.add_parser("serve", help="Start the local HTTP API")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--runs-dir", type=Path, default=Path(".runs"))
    serve.add_argument("--tumor-runtime", type=Path)
    serve.add_argument("--ui-dir", type=Path, default=Path("web/dist"), help="Built workstation (default: ./web/dist)")
    args = parser.parse_args(argv)
    try:
        if args.command == "models":
            print(json.dumps([model_manifest(), tumor_model_manifest(args.tumor_runtime), model_manifest(MINDSNAP_ID)], indent=2, allow_nan=False))
        elif args.command == "run":
            print(json.dumps(run_scan(args.input, args.output, args.sequence, args.backend, args.model), indent=2, allow_nan=False))
        elif args.command == "run-tumor":
            inputs = {"t1n": args.t1n, "t1c": args.t1c, "t2w": args.t2w, "t2f": args.t2f}
            receipt = run_tumor(inputs, args.output, args.runtime, args.backend)
            print(json.dumps(receipt, indent=2, allow_nan=False))
        else:
            import uvicorn
            from .api import create_app
            app = create_app(args.runs_dir, args.tumor_runtime, args.ui_dir, allowed_hosts={"127.0.0.1", "localhost"})
            if (args.ui_dir / "index.html").is_file():
                print(f"Workstation: http://127.0.0.1:{args.port}/", flush=True)
            else:
                print(f"Workstation not built (no index.html in {args.ui_dir}). Build it with: cd web && npm ci && npm run build", flush=True)
            uvicorn.run(app, host="127.0.0.1", port=args.port)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"mri-lab: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
