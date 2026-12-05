#!/usr/bin/env python3
"""Retain a complete CPU-fixture experiment and real blocked-host evidence.

Only the lifecycle's cloud execution boundary is replaced by the explicitly
labelled test runner. No server is launched or model loaded. Afterwards, a
separate *real* formal-job preflight/run proves that fixture datasets cannot
start GPU execution. No statistical values here are performance evidence.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot import __version__
from specpilot.cloud import load_job, preflight_job, prepare_job, run_job
from specpilot.io import read_json, write_json
from tests.test_experiment import run_fixture_lifecycle


def validate(directory: Path) -> dict:
    print("Running explicitly labelled CPU fixture experiment lifecycle...", flush=True)
    lifecycle = run_fixture_lifecycle(directory / "lifecycle")
    plan = read_json(directory / "lifecycle/experiment/plan.json")
    first = plan["jobs"]["calibration"][0]["job_id"]
    original = load_job(directory / "lifecycle/experiment/jobs" / first / "job.json")
    # A fresh job uses the actual current interpreter to diagnose this host.
    # The original fixture interpreters are never presented as real probes.
    inputs = directory / "blocked_host_inputs"
    inputs.mkdir()
    engine = dict(original["config"], python_executable=sys.executable,
                  adaptive_config=str(original["root"] / "adaptive.json"))
    write_json(inputs / "engine.json", engine)
    prepared = prepare_job(str(inputs / "engine.json"), str(directory / "blocked_host_job"),
                           mode=original["manifest"]["mode"], step=original["manifest"]["step"],
                           bridge_config_path=str(original["root"] / "bridge.json"),
                           trace_path=str(original["root"] / "trace.jsonl"),
                           execution=original["manifest"]["execution"])
    print("Checking the real host: fixture formal jobs must remain blocked...", flush=True)
    keys = ("CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        preflight = preflight_job(prepared["job_path"])
        write_json(directory / "actual_preflight.json", preflight)
        if preflight["ready"] or not any("fixture" in reason for reason in preflight["blockers"]):
            raise AssertionError("Formal fixture preflight unexpectedly became runnable")
        blocked = run_job(prepared["job_path"], directory / "actual_blocked_run",
                          startup_timeout_s=1,
                          request_timeout_s=original["manifest"]["execution"]["timeout_s"])
        if blocked["status"] != "blocked" or blocked["passed"] or blocked["engine_process_started"]:
            raise AssertionError("Formal fixture job did not fail closed before engine startup")
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return {"lifecycle": lifecycle,
            "actual_host_gate": {"preflight_ready": preflight["ready"], "blockers": preflight["blockers"],
                                 "run_status": blocked["status"], "engine_process_started": blocked["engine_process_started"],
                                 "cuda_visibility_disabled": True, "fixture_execution_block_verified": True},
            "artifact_checks": len(lifecycle["checks"]) + 2}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "reports/experiment_validation.json"))
    parser.add_argument("--artifacts", default=str(ROOT / "reports/experiment_validation_artifacts"))
    args = parser.parse_args()
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    directory = Path(args.artifacts).expanduser().resolve() / name
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {"schema_version": 1, "specpilot_version": __version__, "status": "running",
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
              "artifact_directory": str(directory), "gpu_model_execution_verified": False,
              "performance_claims_allowed": False,
              "scope": "CPU orchestration fixtures plus real blocked-host preflight; not model/GPU validation"}
    code = 0
    try:
        report.update(validate(directory), status="passed")
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        code = 1
    finally:
        report["elapsed_s"] = time.monotonic() - started
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["artifact_files"] = sum(path.is_file() for path in directory.rglob("*"))
        report["artifact_bytes"] = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
        write_json(directory / "validation.json", report)
        write_json(args.output, report)
    print(f"Experiment software validation: {report['status']}; elapsed={report['elapsed_s']:.3f}s", flush=True)
    if report["status"] == "failed":
        print(report["error"], file=sys.stderr)
    print(str(Path(args.output).resolve()), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
