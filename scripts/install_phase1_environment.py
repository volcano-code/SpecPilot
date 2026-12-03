#!/usr/bin/env python3
"""Install a frozen wheel lock into a new bounded environment; no GPU or model execution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from specpilot.phase1_install import GIB, install_locked_environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(ROOT / "configs/phase1_compatibility_manifest.json"))
    parser.add_argument("--lock", default=str(ROOT / "environment/phase1/python312/requirements.lock"))
    parser.add_argument("--resolution", default=str(ROOT / "environment/phase1/python312/resolution.json"))
    parser.add_argument("--output-dir", required=True, help="New directory for env, private cache and install.json")
    parser.add_argument("--uv", default="uv", help="Existing uv executable; this command never installs uv")
    parser.add_argument("--python", default=sys.executable, help="Existing interpreter; never downloaded or modified")
    parser.add_argument("--checker-python", default=sys.executable,
                        help="Controller interpreter with pip==26.2.2; never seeds pip into the engine")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--min-free-gib", type=float, default=2)
    parser.add_argument("--min-start-free-gib", type=float, default=10)
    parser.add_argument("--max-storage-gib", type=float, default=16)
    args = parser.parse_args()
    try:
        report = install_locked_environment(
            args.manifest, args.lock, args.resolution, args.output_dir,
            uv_executable=args.uv, python_executable=args.python,
            checker_python_executable=args.checker_python, timeout_s=args.timeout,
            min_free_bytes=int(args.min_free_gib * GIB),
            min_start_free_bytes=int(args.min_start_free_gib * GIB),
            max_storage_bytes=int(args.max_storage_gib * GIB))
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if report["passed"] else report.get("exit_code", 130) if report["status"] == "interrupted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
