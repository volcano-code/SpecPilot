#!/usr/bin/env python3
"""Resolve Linux x86_64/glibc >=2.34 wheel dependencies; no installation or GPU execution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from specpilot.phase1_dependencies import resolve_dependencies


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(ROOT / "configs/phase1_compatibility_manifest.json"))
    parser.add_argument("--output-dir", required=True, help="New directory for requirements and resolution evidence")
    parser.add_argument("--uv", default="uv", help="Existing uv executable; this command never installs uv")
    parser.add_argument("--python-version", default="3.12")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    try:
        report = resolve_dependencies(args.manifest, args.output_dir, uv_executable=args.uv,
                                      python_version=args.python_version, timeout_s=args.timeout)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if report["passed"] else report.get("exit_code", 130) if report["status"] == "interrupted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
