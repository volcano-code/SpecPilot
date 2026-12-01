#!/usr/bin/env python3
"""Run reproducible CPU-only CLI workflows and retain their actual evidence.

Requires the learning extra (NumPy) for the ridge CLI. No engine is launched;
all round timings come unchanged from examples/rounds.fixture.jsonl. Temporary
captures, patched source trees and fitted models are removed after validation;
the report keeps parsed command output, checks and content hashes.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import subprocess
import sys
import tempfile
import time
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot import __version__
from specpilot.integrations.sglang_patch import ORIGINAL_SHA256, UPSTREAM_BLOB_SHA
from specpilot.io import write_json
from specpilot.launcher import BRIDGE_ENV
from specpilot.observer import RoundObserver
from specpilot.rounds import load_rounds, strict_json_loads


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ValidationFailure(RuntimeError):
    pass


class Runner:
    def __init__(self, report: dict):
        self.report = report
        self.environment = dict(os.environ)
        self.environment.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                                TRANSFORMERS_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
                                OMP_NUM_THREADS="1")
        # Verify that printed baseline launch intent explicitly clears an
        # inherited bridge setting; this value is not a real configuration.
        self.environment[BRIDGE_ENV] = "cli-validation-inherited-fixture-setting"

    def check(self, label: str, passed: bool, evidence: object = None) -> None:
        self.report["artifact_checks"].append({"check": label, "passed": bool(passed), "evidence": evidence})
        if not passed:
            raise ValidationFailure(label)

    def cli(self, label: str, args: list[str], *, expected_exit: int = 0,
            expect_json: bool = True, checks: dict[str, Callable] | None = None) -> dict:
        command = [sys.executable, "-m", "specpilot", *map(str, args)]
        entry = {"id": label, "argv": command, "cwd": str(ROOT),
                 "expected_exit_code": expected_exit, "expected_json_output": expect_json,
                 "exit_code": None, "json_output": False, "parsed_output": None,
                 "checks": [], "passed": False}
        self.report["checks"].append(entry)
        started = time.monotonic()
        try:
            result = subprocess.run(command, cwd=ROOT, env=self.environment,
                                    capture_output=True, text=True, encoding="utf-8",
                                    timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            entry.update(elapsed_wall_s=time.monotonic() - started,
                         error={"type": type(exc).__name__, "message": str(exc)})
            raise ValidationFailure(f"{label}: subprocess failed") from exc
        entry.update(exit_code=result.returncode, elapsed_wall_s=time.monotonic() - started,
                     stdout_sha256=hashlib.sha256(result.stdout.encode("utf-8")).hexdigest(),
                     stdout_bytes=len(result.stdout.encode("utf-8")), stderr=result.stderr)
        if result.stdout.strip():
            try:
                parsed = strict_json_loads(result.stdout)
                if not isinstance(parsed, dict):
                    raise ValueError("CLI output is not an object")
                entry.update(json_output=True, parsed_output=parsed)
            except (ValueError, TypeError) as exc:
                entry.update(parse_error=str(exc), unparsed_stdout=result.stdout)
        parsed = entry["parsed_output"]
        entry["checks"].append({"check": "expected_exit_code", "passed": result.returncode == expected_exit})
        entry["checks"].append({"check": "expected_output_format",
                                "passed": entry["json_output"] if expect_json else not result.stdout.strip()})
        for name, predicate in (checks or {}).items():
            try:
                check = {"check": name, "passed": bool(predicate(parsed))}
            except Exception as exc:
                check = {"check": name, "passed": False, "error_type": type(exc).__name__}
            entry["checks"].append(check)
        entry["passed"] = all(item["passed"] for item in entry["checks"])
        print(f"{label}: exit={result.returncode}, checks={'passed' if entry['passed'] else 'FAILED'}", flush=True)
        if not entry["passed"]:
            raise ValidationFailure(f"{label}: CLI contract check failed")
        return parsed


def extract_source_fixture(runner: Runner, temporary: Path) -> Path:
    fixture = ROOT / "tests/fixtures/sglang_v0522_sources.json.gz"
    document = strict_json_loads(gzip.decompress(fixture.read_bytes()).decode("utf-8"))
    runner.check("source_fixture_reference", document["ref"] == "v0.5.22", document["ref"])
    root = temporary / "upstream-fixture" / "sglang"
    files = []
    for name, row in document["files"].items():
        relative = PurePosixPath(name).relative_to("python/sglang")
        if ".." in relative.parts or relative.is_absolute():
            raise ValidationFailure("unexpected upstream fixture path")
        data = row["content"].encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        git_blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        runner.check(f"source_fixture_identity:{relative}",
                     digest == row["sha256"] and git_blob == row["git_blob_sha"],
                     {"sha256": digest, "git_blob_sha": git_blob})
        if str(relative) in ORIGINAL_SHA256:
            runner.check(f"source_fixture_matches_pinned_patch:{relative}",
                         digest == ORIGINAL_SHA256[str(relative)] and git_blob == UPSTREAM_BLOB_SHA[str(relative)])
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files.append({"path": str(relative), "sha256": digest, "git_blob_sha": git_blob,
                      "bytes": len(data)})
    runner.report["source_fixture"] = {"path": str(fixture.relative_to(ROOT)), "sha256": sha256(fixture),
                                       "repository": document["repository"], "ref": document["ref"],
                                       "files": files, "executed_as_engine": False}
    return root


def validate_patch(runner: Runner, root: Path) -> None:
    def hashes():
        return {name: sha256(root / name) for name in ORIGINAL_SHA256}
    original = hashes()
    runner.cli("patch_inspect_clean", ["engine", "patch", "inspect", "--sglang-root", str(root)],
               checks={"clean": lambda p: p["state"] == "clean", "no_gpu_claim": lambda p: p["gpu_execution_verified"] is False})
    runner.cli("patch_apply_dry_run", ["engine", "patch", "apply", "--sglang-root", str(root)],
               checks={"dry_run": lambda p: p["dry_run"] is True and p["changed"] is False,
                       "planned_applied": lambda p: p["planned_state"] == "applied",
                       "source_unchanged": lambda p: hashes() == original})
    runner.cli("patch_apply_write", ["engine", "patch", "apply", "--sglang-root", str(root), "--write"],
               checks={"applied": lambda p: p["state"] == "applied" and p["changed"] is True,
                       "no_runtime_activation_claim": lambda p: p["runtime_bridge_enabled"] is False,
                       "actual_files_match_patch_report": lambda p: all(sha256(root / row["path"]) == row["patched_sha256"] for row in p["files"])})
    patched = hashes()
    runner.check("patch_changed_both_files", all(patched[name] != original[name] for name in original), patched)
    runner.cli("patch_inspect_applied", ["engine", "patch", "inspect", "--sglang-root", str(root)],
               checks={"applied": lambda p: p["state"] == "applied"})
    runner.cli("patch_revert_dry_run", ["engine", "patch", "revert", "--sglang-root", str(root)],
               checks={"dry_run": lambda p: p["dry_run"] is True and p["changed"] is False,
                       "planned_clean": lambda p: p["planned_state"] == "clean",
                       "source_unchanged": lambda p: hashes() == patched})
    runner.cli("patch_revert_write", ["engine", "patch", "revert", "--sglang-root", str(root), "--write"],
               checks={"clean": lambda p: p["state"] == "clean" and p["changed"] is True,
                       "byte_exact_restore": lambda p: hashes() == original})
    runner.cli("patch_inspect_reverted", ["engine", "patch", "inspect", "--sglang-root", str(root)],
               checks={"clean": lambda p: p["state"] == "clean"})
    runner.report["patch_lifecycle"] = {"original_sha256": original, "patched_sha256": patched,
                                        "restored_sha256": hashes(), "byte_exact_restoration": hashes() == original,
                                        "target": "temporary byte-verified upstream fixture only"}


def validate_capture_chain(runner: Runner, temporary: Path) -> None:
    fixture = ROOT / "examples/rounds.fixture.jsonl"
    rows = load_rounds(fixture, allow_fixture=True)
    runner.check("fixture_sources_and_steps", all(row.source == "fixture" for row in rows)
                 and {row.step for row in rows} == {1, 3, 5})
    runner.report["round_fixture"] = {"path": str(fixture.relative_to(ROOT)), "sha256": sha256(fixture),
                                      "source": "fixture", "rows": len(rows),
                                      "splits": dict(Counter(row.split for row in rows)),
                                      "steps": dict(Counter(str(row.step) for row in rows)),
                                      "round_timing_origin": "Artificial numbers already present in the fixture; preserved unchanged"}
    captures = []
    for step in (1, 3, 5):
        path = temporary / f"capture-step-{step}"
        selected = [row for row in rows if row.step == step]
        with RoundObserver(path, {"source": "fixture", "fixture_sha256": sha256(fixture),
                                  "scope": "Prewritten fixture rows partitioned by step; no engine"}, flush_every=1) as observer:
            for row in selected:
                if not observer.submit(row):
                    raise ValidationFailure("fixture observer unexpectedly dropped a round")
        stats = observer.stats()
        runner.check(f"fixture_observer_drained_step_{step}", stats["status"] == "closed"
                     and stats["counts"]["round_written"] == len(selected) and stats["complete_capture"] is True,
                     {"counts": stats["counts"], "source_counts_accepted": stats["source_counts_accepted"]})
        runner.cli(f"capture_audit_step_{step}", ["capture", "audit", "--run-dir", str(path)],
                   checks={"valid_fixture": lambda p: p["valid"] is True and p["source"] == "fixture",
                           "expected_rows": lambda p: p["rows"] == len(selected),
                           "not_engine_training": lambda p: p["eligible_for_training"] is False,
                           "no_gpu_claim": lambda p: p["gpu_validated"] is False})
        captures.append(path)
    merged = temporary / "dataset" / "rounds.jsonl"
    merge_args = ["capture", "merge", "--run-dirs", *map(str, captures), "--output", str(merged)]
    runner.cli("capture_merge_fixture_requires_opt_in", merge_args, expected_exit=2, expect_json=False,
               checks={"no_output_written": lambda _: not merged.exists()})
    merge = runner.cli("capture_merge_fixture", merge_args + ["--allow-fixture"],
                       checks={"fixture_preserved": lambda p: p["source"] == "fixture" and p["fixture_training_only"] is True,
                               "not_engine_training": lambda p: p["eligible_for_training"] is False,
                               "complete_rows_only": lambda p: p["rows"] == sum(row.complete_round for row in rows),
                               "output_hash_matches": lambda p: p["rows_sha256"] == sha256(merged)})
    merged_rows = load_rounds(merged, allow_fixture=True)
    expected = [row for step in (1, 3, 5) for row in rows if row.step == step and row.complete_round]
    runner.check("merged_fixture_values_preserved", merged_rows == expected)
    companion = Path(merge["captures_path"])
    runner.check("merge_companion_matches_cli", strict_json_loads(companion.read_text()) == merge)
    runner.report["merged_fixture"] = {"rows": len(merged_rows), "rows_sha256": sha256(merged),
                                       "captures_manifest_sha256": sha256(companion), "source": "fixture",
                                       "round_values_preserved": merged_rows == expected}
    runner.cli("merged_rounds_check", ["rounds", "check", "--input", str(merged), "--allow-fixture"],
               checks={"sources_preserved": lambda p: p["sources"] == {"fixture": len(merged_rows)},
                       "all_complete": lambda p: p["complete_rounds"] == len(merged_rows)})
    denied_model = temporary / "denied-table.json"
    runner.cli("fit_fixture_requires_opt_in", ["fit", "table", "--rounds", str(merged), "--output", str(denied_model)],
               expected_exit=2, expect_json=False, checks={"no_model_written": lambda _: not denied_model.exists()})
    runner.report["models"] = {}
    for method in ("table", "ridge"):
        model_path = temporary / f"{method}.json"
        model = runner.cli(f"fit_{method}_fixture", ["fit", method, "--rounds", str(merged),
                                                    "--output", str(model_path), "--allow-fixture"],
                           checks={"kind_matches": lambda p: p["kind"] == method,
                                   "fixture_metadata": lambda p: p["training"]["source"] == "fixture"
                                   and p["training"]["contains_fixture_data"] is True,
                                   "no_performance_claim": lambda p: p["training"]["performance_claims_allowed"] is False,
                                   "train_rows": lambda p: p["training"]["complete_train_rounds"] == sum(row.split == "train" for row in merged_rows)})
        runner.check(f"saved_{method}_matches_cli", strict_json_loads(model_path.read_text()) == model)
        model_hash = sha256(model_path)
        decision = runner.cli(f"policy_decide_{method}_fixture", ["policy", "decide", "--model", str(model_path),
                                                                  "--state", str(ROOT / "examples/policy_state.json")],
                              checks={"offline_only": lambda p: p["online_applied"] is False,
                                      "fixture_preserved": lambda p: p["contains_fixture_data"] is True,
                                      "model_hash_matches": lambda p: p["model_sha256"] == model_hash,
                                      "declared_candidate": lambda p: p["decision"]["step"] in (1, 3, 5)})
        runner.report["models"][method] = {"sha256": model_hash, "bytes": model_path.stat().st_size,
                                            "training_data_sha256": model["training"]["data_sha256"],
                                            "source": "fixture", "contains_fixture_data": True,
                                            "performance_claims_allowed": False, "decision": decision["decision"]}
    runner.check("table_ridge_use_same_merged_data", runner.report["models"]["table"]["training_data_sha256"]
                 == runner.report["models"]["ridge"]["training_data_sha256"])


def validate_capture_start(runner: Runner, temporary: Path) -> None:
    directory = temporary / "paused-fixture-capture"
    provenance = {"source": "fixture", "config": {"start_paused": True, "run_id": "cli-paused-fixture"}}
    with RoundObserver(directory, provenance) as observer:
        runner.check("start_observer_actually_running", observer.stats()["status"] == "running")
        started = runner.cli("capture_start_request_only", ["capture", "start", "--run-dir", str(directory)],
                             checks={"request_sent": lambda p: p["start_requested"] is True,
                                     "no_worker_acknowledgement": lambda p: p["worker_acknowledged"] is False,
                                     "no_inference": lambda p: p["inference_sent"] is False,
                                     "decode_boundary": lambda p: p["boundary"] == "next_decode_forward"})
        marker = Path(started["marker_path"])
        marker_data = strict_json_loads(marker.read_text())
        marker_hash = sha256(marker)
        runner.check("start_marker_identity", marker_data["schema_version"] == 1
                     and marker_data["run_id"] == provenance["config"]["run_id"], marker_data)
        stats = observer.stats()
        runner.check("start_did_not_record_inference", stats["counts"]["round_attempted"] == 0
                     and stats["counts"]["audit_attempted"] == 0
                     and (directory / "rounds.jsonl").read_bytes() == b""
                     and (directory / "events.jsonl").read_bytes() == b"")
        runner.cli("capture_start_duplicate_rejected", ["capture", "start", "--run-dir", str(directory)],
                   expected_exit=2, expect_json=False, checks={"marker_not_overwritten": lambda _: sha256(marker) == marker_hash})
    runner.cli("capture_start_closed_rejected", ["capture", "start", "--run-dir", str(directory)],
               expected_exit=2, expect_json=False, checks={"marker_not_overwritten": lambda _: sha256(marker) == marker_hash})
    runner.cli("capture_audit_closed_empty_fixture", ["capture", "audit", "--run-dir", str(directory)],
               checks={"valid_empty_fixture": lambda p: p["valid"] is True and p["source"] == "fixture" and p["rows"] == 0,
                       "not_training_eligible": lambda p: p["eligible_for_training"] is False and p["fixture_training_only"] is False})
    runner.report["capture_start"] = {"source": "fixture", "actual_running_observer": True,
                                      "marker_sha256": marker_hash, "start_requested": started["start_requested"],
                                      "worker_acknowledged": started["worker_acknowledged"],
                                      "inference_sent": started["inference_sent"],
                                      "rounds_recorded": observer.stats()["counts"]["round_written"],
                                      "worker_created": False}


def validate_commands(runner: Runner, destination: Path, temporary: Path) -> None:
    runner.cli("doctor_skip_torch", ["doctor", "--skip-torch", "--workdir", str(ROOT),
                                     "--output", str(destination / "environment.json")],
               checks={"torch_skipped": lambda p: p["torch"]["status"] == "skipped",
                       "model_execution_unverified": lambda p: p["sglang_model_execution_verified"] is False})
    runner.cli("engine_probe_metadata_only", ["engine", "probe", "--output", str(destination / "sglang_api.json")],
               checks={"reference_pinned": lambda p: p["reference_version"] == "0.5.22",
                       "no_gpu_claim": lambda p: p["gpu_execution_verified"] is False})
    engine_config = ROOT / "configs/engine_5090_smoke.json"
    for mode in ("target", "static", "adaptive"):
        args = ["engine", "command", "--config", str(engine_config), "--mode", mode, "--json"]
        checks = {"not_executed": lambda p: p["executed"] is False,
                  "baseline_clears_inherited_bridge": lambda p: p["environment"] == {} and BRIDGE_ENV in p["unset_environment"]}
        if mode == "target":
            checks["no_speculative_algorithm"] = lambda p: "--speculative-algorithm" not in p["argv"]
        elif mode == "static":
            args.extend(["--step", "3"])
            checks["fixed_step_three"] = lambda p: p["argv"][p["argv"].index("--speculative-num-steps") + 1] == "3"
        else:
            checks["native_adaptive_flag"] = lambda p: "--speculative-adaptive" in p["argv"]
        runner.cli(f"engine_command_{mode}_baseline", args, checks=checks)
    bridge_path = temporary / "bridge-command-config.json"
    bridge = strict_json_loads((ROOT / "configs/bridge_collect_step3.json").read_text())
    bridge["output_dir"] = str(temporary / "unlaunched-bridge-capture")
    write_json(bridge_path, bridge)
    runner.cli("engine_command_explicit_bridge", ["engine", "command", "--config", str(ROOT / "configs/engine_5090_bridge_smoke.json"),
                                                  "--mode", "adaptive", "--bridge-config", str(bridge_path), "--json"],
               checks={"not_executed": lambda p: p["executed"] is False,
                       "explicit_bridge_environment": lambda p: p["environment"] == {BRIDGE_ENV: str(bridge_path.resolve())}
                       and p["unset_environment"] == [],
                       "non_overlap": lambda p: "--disable-overlap-schedule" in p["argv"],
                       "no_capture_created": lambda p: not Path(bridge["output_dir"]).exists()})
    validate_patch(runner, extract_source_fixture(runner, temporary))
    validate_capture_chain(runner, temporary)
    validate_capture_start(runner, temporary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT / "reports"))
    args = parser.parse_args()
    destination = Path(args.output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 2, "specpilot_version": __version__,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Actual CLI subprocess contracts, source-patch lifecycle, fixture capture/merge/fit/decision, and capture-start request only",
        "reproduce": [sys.executable, "scripts/validate_cli.py", "--output-dir", str(destination)],
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "checks": [], "artifact_checks": [], "passed": False,
        "gpu_executed": False, "sglang_model_executed": False, "torch_probe_executed": False,
        "network_requests_sent": False, "performance_speedup_measured": False,
        "fixture_models_only": True, "artificial_round_timings_are_fixture": True,
        "wall_clock_fields": "Actual elapsed validation-process time only; not inference or speedup measurements",
        "temporary_artifacts_retained": False,
        "http_e2e": {"executed_in_this_script": False,
                     "coverage_owner": "scripts/validate.py and tests/test_benchmark.py, tests/test_correctness.py, tests/test_reporting.py",
                     "current_full_suite_evidence": "reports/validation.json and reports/tests.txt",
                     "note": "Prior localhost results are not copied forward as newly executed CLI evidence."},
    }
    runner = Runner(report)
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="specpilot-cli-validation-") as temporary:
            validate_commands(runner, destination, Path(temporary))
        report["passed"] = True
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    report["elapsed_wall_s"] = time.monotonic() - started
    report["summary"] = {"commands_run": len(report["checks"]),
                         "commands_passed": sum(entry["passed"] for entry in report["checks"]),
                         "expected_rejections": sum(entry["expected_exit_code"] != 0 for entry in report["checks"]),
                         "command_assertions": sum(len(entry["checks"]) for entry in report["checks"]),
                         "artifact_assertions": len(report["artifact_checks"])}
    if len(json.dumps(report, ensure_ascii=False, allow_nan=False).encode("utf-8")) > 40 * 1024 * 1024:
        raise ValidationFailure("validation report exceeds 40 MiB")
    target = destination / "cli_validation.json"
    write_json(target, report)
    print(json.dumps({"passed": report["passed"], "report": str(target), "summary": report["summary"]}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
