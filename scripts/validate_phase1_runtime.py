#!/usr/bin/env python3
"""Retain CPU fixture evidence for modern Target-only process/HTTP contracts.

Only installed-host preflight and the engine argv are substituted. The child
process, ownership checks, HTTP/SSE transport, deadlines and cleanup are real.
This validator cannot establish model provenance, inference, or GPU performance.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot import __version__
from specpilot.io import write_json
from specpilot.phase1_runtime import run_target_server


CASES = (("success", "normal"), ("wrong_version", "wrong-version"),
         ("heartbeat_timeout", "request-timeout"), ("forced_cleanup", "forced-cleanup"))
UNVERIFIED = ("source_integrity_verified", "model_revision_verified", "model_bytes_verified",
              "model_execution_verified", "gpu_execution_verified", "dependency_lock_verified",
              "performance_claims_allowed")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def validate_case(name: str, mode: str, directory: Path, model: Path, controls: Path) -> dict:
    port = free_port()
    pid_file = controls / (name + ".pid")
    request_file = controls / (name + ".request.json")
    run_dir = directory / name
    command = [sys.executable, str(ROOT / "tests/fixtures/phase1_server.py"),
               "--port", str(port), "--model-path", str(model), "--mode", mode,
               "--pid-file", str(pid_file), "--request-file", str(request_file),
               "--evidence-path", str(run_dir / "run.json")]
    preflight = {
        "ready": True, "source": "cpu_fixture", "contains_fixture_data": True,
        "gpu_probe_performed": False, **{field: False for field in UNVERIFIED},
    }
    entry = {"name": name, "fixture_mode": mode, "passed": False, "checks": [], "artifacts": []}

    def check(label: str, passed: bool) -> None:
        entry["checks"].append({"name": label, "passed": bool(passed)})

    try:
        with patch("specpilot.phase1_runtime._preflight_profile", return_value=preflight), \
             patch("specpilot.phase1_runtime._build_command", return_value=command):
            report = run_target_server(
                str(ROOT / "configs/phase1_compatibility_manifest.json"), str(model), str(run_dir),
                port=port, startup_timeout_s=3,
                request_timeout_s=0.2 if name == "heartbeat_timeout" else 1,
                shutdown_timeout_s=0.1 if name == "forced_cleanup" else 0.4,
            )
        entry["observed_status"] = report["status"]
        entry["observed_stage"] = report["stage"]
        entry["engine_exit_code"] = report["engine_exit_code"]
        check("real_child_started", type(report.get("engine_pid")) is int and pid_file.is_file())
        check("fixture_preflight_is_labeled", report["preflight"].get("contains_fixture_data") is True)
        check("no_model_or_gpu_claims", all(report.get(field) is False for field in UNVERIFIED))
        check("no_api_key_in_report", "must-not-appear-in-run-evidence" not in json.dumps(report))
        check("clean_shutdown", report.get("shutdown", {}).get("clean") is True)
        check("forced_shutdown_only_when_expected",
              report.get("shutdown", {}).get("forced") is (name == "forced_cleanup"))
        check("expected_passed_flag", report.get("passed") is (name == "success"))
        check("expected_status", report["status"] == ("passed" if name == "success" else "failed"))
        check("expected_http_evidence", report.get("http_smoke_verified") is (name in {"success", "forced_cleanup"}))
        check("expected_ownership_evidence", report.get("endpoint_ownership_verified") is (name != "wrong_version"))
        if name == "wrong_version":
            check("version_rejected_at_startup", report["stage"] == "startup"
                  and report.get("error_type") == "ValueError"
                  and report.get("error_message", "").endswith(": version"))
            check("no_inference_on_wrong_version", not request_file.exists())
        elif name == "heartbeat_timeout":
            check("absolute_request_deadline_failed", report["stage"] == "inference"
                  and report.get("error_type") == "TimeoutError")
        else:
            check("verified_finish_and_usage", report["stage"] == "shutdown"
                  and report.get("inference", {}).get("done_received") is True
                  and report.get("inference", {}).get("usage") == {
                      "prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5})
        if name != "wrong_version":
            request = json.loads(request_file.read_text(encoding="utf-8"))
            check("real_streaming_request", request.get("stream") is True
                  and request.get("stream_options", {}).get("include_usage") is True)
        for filename in ("run.json", "server.log", "profile.json"):
            path = run_dir / filename
            check("artifact:" + filename, path.is_file())
            if path.is_file():
                content = path.read_bytes()
                entry["artifacts"].append({"path": str(path.relative_to(directory.parent)),
                                           "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
        check("durable_report_matches_returned_evidence",
              json.loads((run_dir / "run.json").read_text(encoding="utf-8")) == report)
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", port))
        check("listener_released", True)
    except Exception as exc:
        entry["error_type"] = type(exc).__name__
        check("validator_completed", False)
    entry["passed"] = bool(entry["checks"]) and all(item["passed"] for item in entry["checks"])
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="New directory for retained CPU fixture evidence")
    args = parser.parse_args()
    output = Path(args.output_dir).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except OSError as exc:
        parser.error(f"output directory must be new and writable ({type(exc).__name__})")
    models = output / "fixture-model"
    models.mkdir()
    controls = output / "fixture-control"
    controls.mkdir()
    summary = {
        "schema_version": 1, "validator": "phase1-runtime-cpu-fixtures",
        "specpilot_version": __version__, "python_version": platform.python_version(),
        "contains_fixture_data": True, "gpu_execution": False,
        "model_execution_verified": False, "performance_claims_allowed": False,
        "fixture_scope": "preflight and launch argv substituted; owned process and HTTP/SSE exercised",
        "github_actions": os.environ.get("GITHUB_ACTIONS") == "true",
        "started_at_utc": now(), "finished_at_utc": None,
        "status": "running", "passed": False, "cases": [],
    }
    path = output / "phase1_runtime_validation.json"
    write_json(path, summary)
    try:
        for name, mode in CASES:
            entry = validate_case(name, mode, output / "cases", models, controls)
            summary["cases"].append(entry)
            write_json(path, summary)
            print(f"{name}: {'passed' if entry['passed'] else 'FAILED'}", flush=True)
        summary["passed"] = len(summary["cases"]) == len(CASES) and all(case["passed"] for case in summary["cases"])
        summary["status"] = "passed" if summary["passed"] else "failed"
    except KeyboardInterrupt:
        summary["status"] = "interrupted"
    except Exception as exc:
        summary.update(status="failed", error_type=type(exc).__name__)
    finally:
        summary["finished_at_utc"] = now()
        write_json(path, summary)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
