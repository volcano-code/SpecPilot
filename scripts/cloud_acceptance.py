#!/usr/bin/env python3
"""Prepare or execute a finite, three-case cloud GPU functional acceptance run.

This script provisions nothing. It operates in the current Python/cloud host,
retains a shared fixture trace, and delegates actual engine ownership to the
cloud runner. A successful run is not a performance experiment.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot import __version__
from specpilot.correctness import check_greedy_text
from specpilot.integrations.sglang import load_engine_config
from specpilot.io import write_json
from specpilot.trace import generate_trace, write_trace


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _revision(value: str | None, name: str) -> str | None:
    if value is not None and not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", value):
        raise ValueError(f"{name} override must be an immutable 40- or 64-character commit SHA")
    return value


def run_acceptance(
    config_path: str, output_dir: str, *, prepare_only: bool = False,
    request_count: int = 8, target_revision: str | None = None,
    draft_revision: str | None = None, startup_timeout_s: float = 900,
    request_timeout_s: float = 120,
) -> dict:
    """Prepare all cases, require all preflights, then execute sequentially.

    ``prepare_only`` always avoids calling ``run_job``, including on a GPU
    host. It returns ``status=prepared`` after successful preparation, with
    ``ready`` reflecting the separately recorded preflight findings.
    """
    from specpilot.cloud import prepare_job, preflight_job, run_job

    if type(prepare_only) is not bool:
        raise ValueError("prepare_only must be boolean")
    if type(request_count) is not int or not 1 <= request_count <= 256:
        raise ValueError("request_count must be an integer from 1 to 256")
    # Validate before creating any result path. The script intentionally keeps
    # the first hardware gate at B=1 and does not change a larger user's profile.
    config = load_engine_config(config_path)
    if (config["max_running_requests"] != 1
            or config["disable_overlap_schedule"] is not True
            or config["host"] != "127.0.0.1"):
        raise ValueError("Cloud acceptance requires the non-overlap B=1 profile on 127.0.0.1")
    for name, value, limit in (("startup_timeout_s", startup_timeout_s, 3600),
                               ("request_timeout_s", request_timeout_s, 600)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not 0 < value <= limit):
            raise ValueError(f"{name} must be finite and in (0, {limit}]")
    target_revision = _revision(target_revision, "target_revision")
    draft_revision = _revision(draft_revision, "draft_revision")
    if target_revision is not None:
        config["model_revision"] = target_revision
    if draft_revision is not None:
        config["draft_model_revision"] = draft_revision

    destination = Path(output_dir).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    suite_id = "cloud-" + uuid.uuid4().hex[:12]
    # All three cases keep the same alias, as required by the strict existing
    # greedy comparator. The suite suffix reduces accidental old-service reuse.
    config["served_model_name"] += "-" + suite_id
    result = {
        "schema_version": 1, "specpilot_version": __version__,
        "scope": "three_case_functional_smoke", "suite_id": suite_id,
        "started_at_utc": _now(), "finished_at_utc": None,
        "status": "preparing", "passed": False, "ready": False,
        "prepare_only": prepare_only, "workload_fixture": True,
        "performance_speedup_measured": False,
        "hardware_independently_attested": False,
        "request_count_per_case": request_count,
        "cases": [], "comparisons": [], "run_calls_started": 0,
        "completed_engine_jobs": 0, "error": None,
        "limitations": [
            "Fixture prompts and a single B=1 run establish only a functional smoke gate.",
            "Text agreement does not establish token-ID or stochastic-distribution equivalence.",
            "Timing with cuda_sync is calibration data and cannot be treated as an online speedup.",
            "Hardware evidence is recorded by each job; this script does not independently attest a GPU.",
        ],
    }
    write_json(destination / "acceptance.json", result)
    try:
        inputs = destination / "inputs"
        inputs.mkdir()
        adaptive_bytes = Path(config["adaptive_config"]).read_bytes()
        (inputs / "adaptive.json").write_bytes(adaptive_bytes)
        config["adaptive_config"] = "adaptive.json"
        engine_path = write_json(inputs / "engine.json", config)
        bridge_path = write_json(inputs / "collect3.json", {
            "schema_version": 1, "sglang_version": config["sglang_version"],
            "mode": "collect", "timing": "cuda_sync", "split": "test",
            "fixed_step": 3, "run_id": suite_id + "-collect3",
            "output_dir": "../runs/collect3/capture", "start_paused": True,
        })
        trace_path = write_trace(inputs / "trace.jsonl", generate_trace(
            "steady", request_count, 1.0, 0, "test",
            max_tokens=min(64, config["max_output_tokens"]), temperature=0,
        ))
        result["shared_trace_sha256"] = hashlib.sha256(trace_path.read_bytes()).hexdigest()
        result["shared_trace"] = "inputs/trace.jsonl"
        result["served_model_name"] = config["served_model_name"]
        cases = (("target", "target", None, None),
                 ("static3", "static", 3, None),
                 ("collect3", "adaptive", None, str(bridge_path)))
        for name, mode, step, bridge in cases:
            prepared = prepare_job(
                str(engine_path), str(destination / "jobs" / name), mode=mode,
                step=step, bridge_config_path=bridge, trace_path=str(trace_path),
            )
            result["cases"].append({
                "name": name, "mode": mode, "step": step,
                "job": f"jobs/{name}/job.json", "status": "prepared",
                "preflight_ready": False, "preflight_blockers": [],
                "run_result": None,
            })
            # Use the returned path; do not reconstruct a tool's prepared input.
            check = preflight_job(prepared["job_path"])
            write_json(destination / "preflight" / f"{name}.json", check)
            result["cases"][-1].update(
                preflight_ready=check.get("ready") is True,
                preflight_blockers=check.get("blockers", []),
            )
            write_json(destination / "acceptance.json", result)

        result["ready"] = all(case["preflight_ready"] for case in result["cases"])
        if prepare_only:
            result["status"] = "prepared"
            return result
        if not result["ready"]:
            result["status"] = "blocked"
            result["error"] = "One or more required preflights are blocked; no engine job was invoked."
            return result

        result["status"] = "running"
        for case in result["cases"]:
            name = case["name"]
            case["status"] = "running"
            result["run_calls_started"] += 1
            write_json(destination / "acceptance.json", result)
            run = run_job(
                str(destination / case["job"]), str(destination / "runs" / name),
                startup_timeout_s=startup_timeout_s, request_timeout_s=request_timeout_s,
            )
            case["status"] = run.get("status", "failed")
            case["run_result"] = f"runs/{name}/result.json"
            if run.get("passed") is not True:
                result["status"] = (case["status"] if case["status"] in
                                    {"blocked", "failed", "interrupted"} else "failed")
                result["error"] = f"{name}: {run.get('error') or 'engine job did not pass'}"
                return result
            result["completed_engine_jobs"] += 1
            write_json(destination / "acceptance.json", result)

        for name in ("static3", "collect3"):
            comparison = check_greedy_text(
                str(destination / "runs" / "target" / "requests"),
                str(destination / "runs" / name / "requests"), str(trace_path),
            )
            artifact = f"comparisons/{name}.json"
            write_json(destination / artifact, comparison)
            result["comparisons"].append({
                "reference": "target", "candidate": name, "artifact": artifact,
                "passed": comparison["passed"], "compared": comparison["compared"],
            })
        result["passed"] = all(check["passed"] for check in result["comparisons"])
        result["status"] = "passed" if result["passed"] else "failed"
        if not result["passed"]:
            result["error"] = "Greedy text or reported completion-token counts differed; inspect comparisons."
    except KeyboardInterrupt:
        result["status"] = "interrupted"
        result["error"] = "Acceptance interrupted; inspect the active job's shutdown and capture artifacts."
    except (OSError, ValueError, TypeError, ImportError, RuntimeError) as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["finished_at_utc"] = _now()
        try:
            write_json(destination / "acceptance.json", result)
        except OSError as exc:
            # Keep the original experiment error in the returned/printed report
            # when a disk failure also prevents the final file update.
            result["passed"] = False
            if result["status"] != "interrupted":
                result["status"] = "failed"
            result["finalization_errors"] = [f"acceptance.json: {type(exc).__name__}: {exc}"]
            if result["error"] is None:
                result["error"] = "Final acceptance.json could not be saved."
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/engine_5090_bridge_smoke.json"))
    parser.add_argument("--output", required=True, help="A new acceptance directory")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare and preflight; never launch an engine")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--target-revision", help="Immutable target model commit SHA override")
    parser.add_argument("--draft-revision", help="Immutable draft model commit SHA override")
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--request-timeout", type=float, default=120)
    args = parser.parse_args(argv)
    try:
        result = run_acceptance(
            args.config, args.output, prepare_only=args.prepare_only,
            request_count=args.count, target_revision=args.target_revision,
            draft_revision=args.draft_revision, startup_timeout_s=args.startup_timeout,
            request_timeout_s=args.request_timeout,
        )
    except (OSError, ValueError, TypeError, ImportError, RuntimeError) as exc:
        print(f"cloud_acceptance: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if result["status"] == "interrupted":
        return 130
    return 0 if result["passed"] or result["status"] == "prepared" else 1


if __name__ == "__main__":
    raise SystemExit(main())
