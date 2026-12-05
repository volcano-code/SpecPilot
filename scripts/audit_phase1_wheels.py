#!/usr/bin/env python3
"""Audit installed files using this interpreter; no engine import or GPU claim."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot.io import write_json
from specpilot.phase1_wheels import audit_installed_environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(ROOT / "configs/phase1_compatibility_manifest.json"))
    parser.add_argument("--lock", default=str(ROOT / "environment/phase1/python312/requirements.lock"))
    parser.add_argument("--engine-inventory", required=True)
    parser.add_argument("--output", help="JSON report outside the audited interpreter prefix")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    try:
        if args.output:
            output = Path(args.output).resolve()
            if output.is_relative_to(Path(sys.prefix).resolve()):
                raise ValueError("Audit output must be outside the audited interpreter prefix")
            for source in (args.manifest, args.lock, args.engine_inventory):
                if output == Path(source).resolve() or (output.exists() and Path(source).exists()
                                                        and output.samefile(source)):
                    raise ValueError("Audit output must not replace an input")
        result = audit_installed_environment(args.manifest, args.lock, args.engine_inventory,
                                             timeout_s=args.timeout)
        if args.output:
            write_json(args.output, result)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
