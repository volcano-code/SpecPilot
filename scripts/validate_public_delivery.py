#!/usr/bin/env python3
"""Check shipped real prompts and prepare/preflight a formal matrix, without inference."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot import __version__
from specpilot.io import read_json, write_json


def inventory(directory: Path) -> dict:
    return {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default=str(ROOT / "reports/public_delivery_validation.json"))
    parser.add_argument("--artifacts", default=str(ROOT / "reports/public_delivery_artifacts"))
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc)
    directory = Path(args.artifacts).absolute() / (timestamp.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    result = {"schema_version": 1, "specpilot_version": __version__, "status": "failed",
              "recorded_at_utc": timestamp.isoformat(), "artifact_directory": str(directory),
              "scope": "Shipped real target-tokenized prompts, immutable matrix preparation and actual host prerequisites",
              "commands": [], "checks": [], "engine_process_started": False,
              "gpu_model_execution_verified": False, "performance_claims_allowed": False}
    started = time.monotonic()

    def command(name, argv, exits=(0,)):
        began = time.monotonic()
        completed = subprocess.run([sys.executable, "-m", "specpilot", *map(str, argv)], cwd=ROOT,
                                   capture_output=True, text=True, timeout=130, check=False)
        (directory / f"{name}.stdout.txt").write_text(completed.stdout, encoding="utf-8")
        (directory / f"{name}.stderr.txt").write_text(completed.stderr, encoding="utf-8")
        result["commands"].append({"name": name, "argv": [sys.executable, "-m", "specpilot", *map(str, argv)],
                                   "expected_exit_codes": list(exits), "exit_code": completed.returncode,
                                   "elapsed_s": time.monotonic() - began,
                                   "stdout": f"{name}.stdout.txt", "stderr": f"{name}.stderr.txt"})
        if completed.returncode not in exits:
            raise RuntimeError(f"{name} returned unexpected exit status {completed.returncode}; retained logs explain the failure")
        return json.loads(completed.stdout)

    def check(name, passed):
        result["checks"].append({"name": name, "passed": bool(passed)})
        if not passed:
            raise RuntimeError(f"Delivery check failed: {name}")

    try:
        dataset = command("dataset_check", ["dataset", "check", "--dataset", "data/gsm8k-qwen3-prepared"])
        check("real_dataset_eligible", dataset["valid"] and dataset["manifest"]["formal_ready"]
              and not dataset["manifest"]["contains_fixture_data"])
        result["dataset_manifest_sha256"] = dataset["manifest_sha256"]
        result["dataset_counts"] = dataset["manifest"]["counts"]
        plan = directory / "plan"
        prepared = command("prepare", ["experiment", "prepare", "--spec", "configs/experiment_5090_qwen3.json", "--output", plan])
        check("prepared_plan_uses_real_inputs", not prepared["fixture"])
        result["planned_jobs"] = {name: stage["planned"] for name, stage in prepared["stages"].items()}
        frozen = read_json(plan / "plan.json")
        check("plan_dataset_matches", frozen["dataset_manifest_sha256"] == dataset["manifest_sha256"])
        check("all_work_unexecuted", all(stage["status_counts"] == {"missing": stage["planned"]}
                                          for stage in prepared["stages"].values()))
        before = inventory(plan)
        preflight = command("preflight", ["experiment", "preflight", "--plan", plan], exits=(0, 1))
        check("two_environments_inspected", {case["name"] for case in preflight["cases"]} == {"pristine", "patched"})
        check("read_only_preflight", before == inventory(plan) and not preflight["plan_modified"])
        check("no_inference_or_performance_claim", not preflight["engine_process_started"]
              and not preflight["gpu_model_execution_verified"] and not preflight["performance_claims_allowed"])
        check("preflight_status_matches_evidence", preflight["ready"] == (not preflight["blockers"])
              and (preflight["status"] == "ready") == preflight["ready"])
        result["host_preflight"] = preflight
        result["status"] = "passed"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["elapsed_s"] = time.monotonic() - started
    write_json(directory / "validation.json", result)
    write_json(args.report, result)
    print(json.dumps({key: value for key, value in result.items() if key not in {"commands", "host_preflight"}}, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
