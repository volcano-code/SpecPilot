#!/usr/bin/env python3
"""Run bounded CPU native checks with a previously installed engine interpreter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot.phase1_native import probe_native_environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="A new directory for native.json, logs and private caches")
    parser.add_argument("--python", default=sys.executable, help="Installed engine interpreter; preserve its venv path")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--per-probe-timeout", type=float, default=90)
    args = parser.parse_args()
    try:
        result = probe_native_environment(args.output_dir, python_executable=args.python,
                                          timeout_s=args.timeout, per_probe_timeout_s=args.per_probe_timeout)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return result.get("exit_code", 0 if result["passed"] else 1)


if __name__ == "__main__":
    raise SystemExit(main())
