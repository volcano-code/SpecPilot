#!/usr/bin/env python3
"""Retain actual cloud CLI preparation and blocked-host evidence, never inference.

An available GPU is diagnosed but never used for a model workload by this
validator. The negative run command is conditional on an actual blocked
preflight and additionally hides CUDA devices against a change between probes.
Inputs, raw CLI outputs, blocked-run artifacts and checks remain available.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot import __version__
from specpilot.cloud import load_job
from specpilot.io import read_json, write_json
from specpilot.rounds import strict_json_loads


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ValidationFailure(RuntimeError):
    pass


class Runner:
    def __init__(self, report: dict, directory: Path):
        self.report, self.directory = report, directory
        self.environment = dict(os.environ)
        self.environment.pop("SPECPILOT_BRIDGE_CONFIG", None)
        self.environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

    def check(self, name: str, passed: bool, evidence: object = None) -> None:
        self.report["artifact_checks"].append({"name": name, "passed": bool(passed), "evidence": evidence})
        if not passed:
            raise ValidationFailure(name)

    def command(self, name: str, command: list[str], *, expected_exit_codes=(0,),
                expect_json: bool = True, hide_cuda: bool = False, timeout_s: int = 60) -> tuple[dict | None, int]:
        entry = {"name": name, "argv": command, "expected_exit_codes": list(expected_exit_codes),
                 "exit_code": None, "passed": False, "cuda_visibility_disabled": hide_cuda}
        self.report["commands"].append(entry)
        started = time.monotonic()
        environment = dict(self.environment)
        if hide_cuda:
            environment["CUDA_VISIBLE_DEVICES"] = ""
        try:
            completed = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                                       text=True, encoding="utf-8", timeout=timeout_s, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            entry.update(error_type=type(exc).__name__, elapsed_s=time.monotonic() - started)
            raise ValidationFailure(f"{name}: command could not finish") from exc
        outputs = self.directory / "command_outputs"
        outputs.mkdir(exist_ok=True)
        stdout_path = outputs / f"{name}.stdout.txt"
        stderr_path = outputs / f"{name}.stderr.txt"
        stdout_path.write_text(completed.stdout, encoding="utf-8")
        stderr_path.write_text(completed.stderr, encoding="utf-8")
        entry.update(exit_code=completed.returncode, elapsed_s=time.monotonic() - started,
                     stdout=str(stdout_path.relative_to(self.directory)), stdout_sha256=sha256(stdout_path),
                     stderr=str(stderr_path.relative_to(self.directory)), stderr_sha256=sha256(stderr_path))
        parsed = None
        if expect_json:
            try:
                parsed = strict_json_loads(completed.stdout)
                if not isinstance(parsed, dict):
                    raise ValueError("Expected JSON object")
            except (ValueError, TypeError):
                raise ValidationFailure(f"{name}: expected a structured JSON result") from None
        elif completed.stdout.strip():
            raise ValidationFailure(f"{name}: rejected command unexpectedly emitted stdout")
        entry["passed"] = completed.returncode in expected_exit_codes
        print(f"{name}: exit={completed.returncode}, {'passed' if entry['passed'] else 'FAILED'}", flush=True)
        if not entry["passed"]:
            raise ValidationFailure(f"{name}: unexpected command exit code")
        return parsed, completed.returncode

    def cli(self, name: str, args: list[str], **kwargs) -> tuple[dict | None, int]:
        return self.command(name, [sys.executable, "-m", "specpilot", *map(str, args)], **kwargs)


def validate(runner: Runner) -> None:
    directory = runner.directory
    profile = ROOT / "configs/engine_5090_bridge_smoke.json"
    bridge = ROOT / "configs/bridge_collect_step3.json"
    job_paths = {}
    for name, mode, extra in (("target", "target", []),
                              ("static3", "static", ["--step", "3"]),
                              ("collect3", "adaptive", ["--bridge-config", str(bridge)])):
        prepared, _ = runner.cli("prepare_" + name, [
            "cloud", "prepare", "--config", str(profile), "--mode", mode,
            "--count", "3", "--output", str(directory / "jobs" / name), *extra,
        ])
        job = load_job(prepared["job_path"])
        job_paths[name] = Path(prepared["job_path"])
        runner.check("prepared_input_contract_" + name,
                     prepared["executed"] is False and prepared["gpu_model_execution_verified"] is False
                     and len(job["rows"]) == 3 and job["manifest"]["mode"] == mode,
                     {"input_sha256": prepared["input_sha256"], "workload_fixture": job["workload_fixture"]})

    portable = directory / "portable_collect3"
    shutil.copytree(job_paths["collect3"].parent, portable)
    copied = load_job(portable / "job.json")
    original = load_job(job_paths["collect3"])
    runner.check("portable_job_resolves_own_inputs",
                 copied["manifest"] == original["manifest"]
                 and Path(copied["config"]["adaptive_config"]).parent == portable.resolve()
                 and Path(copied["bridge"]["output_dir"]).parent == portable.resolve())
    tampered = directory / "tampered_collect3"
    shutil.copytree(portable, tampered)
    with (tampered / "trace.jsonl").open("ab") as handle:
        handle.write(b"\n")
    runner.cli("tampered_job_rejected", ["cloud", "preflight", "--job", str(tampered / "job.json")],
               expected_exit_codes=(2,), expect_json=False)
    runner.check("tamper_rejected_for_content_hash", "SHA256" in
                 (directory / "command_outputs/tampered_job_rejected.stderr.txt").read_text(encoding="utf-8"))

    readiness = {}
    for name, path in job_paths.items():
        preflight, code = runner.cli("preflight_" + name, [
            "cloud", "preflight", "--job", str(path),
            "--output", str(directory / "preflight" / f"{name}.json"),
        ], expected_exit_codes=(0, 1))
        readiness[name] = preflight["ready"]
        runner.check("preflight_exit_matches_readiness_" + name,
                     code == (0 if preflight["ready"] else 1)
                     and preflight["gpu_model_execution_verified"] is False)
    runner.report["actual_preflight_readiness"] = readiness

    blocked_case = next((name for name in ("collect3", "static3", "target") if not readiness[name]), None)
    runner.report["blocked_run_invoked"] = blocked_case is not None
    if blocked_case is None:
        runner.report["blocked_run_skipped_reason"] = "All actual preflights are ready; validation must not start a GPU workload."
    else:
        blocked_output = directory / "blocked_run"
        blocked, _ = runner.cli("blocked_run_retained", [
            "cloud", "run", "--job", str(job_paths[blocked_case]), "--output", str(blocked_output),
        ], expected_exit_codes=(1,), hide_cuda=True)
        runner.check("blocked_run_never_started_engine",
                     blocked["status"] == "blocked" and blocked["passed"] is False
                     and blocked["engine_process_started"] is False
                     and blocked["owned_process_http_smoke_passed"] is False
                     and not (blocked_output / "launch").exists(),
                     {"status": blocked["status"], "engine_process_started": blocked["engine_process_started"]})
        runner.check("blocked_run_retains_final_result", read_json(blocked_output / "result.json") == blocked)
        index = read_json(blocked_output / "evidence_index.json")
        listed = {row["path"] for row in index["files"]}
        runner.check("blocked_run_evidence_inventory", {"result.json", "preflight.json", "job/job.json"} <= listed)
        runner.check("blocked_run_evidence_hashes", all(
            (blocked_output / row["path"]).stat().st_size == row["bytes"]
            and sha256(blocked_output / row["path"]) == row["sha256"] for row in index["files"]),
            {"files_checked": len(index["files"])})
        runner.report["negative_run_cuda_visibility_disabled"] = True

    acceptance_dir = directory / "acceptance_prepared"
    prepared, _ = runner.command("acceptance_prepare_only", [
        sys.executable, str(ROOT / "scripts/cloud_acceptance.py"), "--prepare-only", "--count", "3",
        "--output", str(acceptance_dir),
    ], timeout_s=180)
    runner.check("acceptance_prepared_without_runs", prepared["status"] == "prepared"
                 and prepared["passed"] is False and prepared["run_calls_started"] == 0
                 and prepared["completed_engine_jobs"] == 0 and len(prepared["cases"]) == 3
                 and not (acceptance_dir / "runs").exists())
    suite_jobs = [load_job(acceptance_dir / case["job"]) for case in prepared["cases"]]
    trace_hashes = {sha256(job["root"] / "trace.jsonl") for job in suite_jobs}
    runner.check("acceptance_uses_identical_trace_bytes", trace_hashes == {prepared["shared_trace_sha256"]}
                 and sha256(acceptance_dir / "inputs/trace.jsonl") in trace_hashes)
    runner.check("acceptance_uses_same_suite_model_alias",
                 {job["config"]["served_model_name"] for job in suite_jobs} == {prepared["served_model_name"]})
    runner.check("acceptance_result_persisted", read_json(acceptance_dir / "acceptance.json") == prepared)
    runner.report["acceptance_ready"] = prepared["ready"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT / "reports/cloud_validation_artifacts"),
                        help="Artifact parent; each validation creates a new subdirectory")
    parser.add_argument("--report", default=str(ROOT / "reports/cloud_validation.json"))
    args = parser.parse_args(argv)
    recorded_at = datetime.now(timezone.utc)
    run_id = recorded_at.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    directory = Path(args.output_dir).expanduser().resolve() / run_id
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1, "specpilot_version": __version__, "recorded_at_utc": recorded_at.isoformat(),
        "scope": "Actual cloud CLI preparation, host preflight, portable inputs, tamper rejection, guarded blocked run and acceptance preparation",
        "python_version": platform.python_version(), "python_executable": sys.executable,
        "platform": platform.platform(), "artifact_directory": str(directory),
        "commands": [], "artifact_checks": [], "passed": False,
        "gpu_model_executed": False, "inference_requests_sent": False,
        "performance_speedup_measured": False, "cloud_instance_provisioned": False,
        "raw_environment_values_logged": False,
        "note": "Preflights inspect the actual host. A negative run is invoked only after a blocked preflight, with CUDA additionally hidden against a race. Ready hosts never execute cloud run here.",
    }
    started = time.monotonic()
    try:
        validate(Runner(report, directory))
        report["passed"] = True
    except (OSError, ValueError, TypeError, ImportError, RuntimeError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        report["elapsed_s"] = time.monotonic() - started
        report["command_count"] = len(report["commands"])
        report["command_pass_count"] = sum(row["passed"] for row in report["commands"])
        report["expected_nonzero_exit_count"] = sum(
            row["passed"] and row["exit_code"] not in (None, 0) for row in report["commands"])
        report["exit_code_counts"] = dict(Counter(str(row["exit_code"]) for row in report["commands"]))
        report["artifact_check_count"] = len(report["artifact_checks"])
        report["artifact_check_pass_count"] = sum(row["passed"] for row in report["artifact_checks"])
        write_json(args.report, report)
    print(json.dumps({key: report[key] for key in (
        "passed", "command_count", "command_pass_count", "expected_nonzero_exit_count",
        "artifact_check_count", "artifact_check_pass_count", "elapsed_s", "gpu_model_executed",
    )}, indent=2))
    if report.get("error"):
        print(report["error"], file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
