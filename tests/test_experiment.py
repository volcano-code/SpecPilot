"""Execute the orchestration lifecycle using explicit on-disk CPU fixtures.

Only the cloud execution boundary is replaced. Dataset preparation, job
snapshots, observer persistence, capture audit/merge, fitting, comparison,
selection freeze and resume/integrity gates all execute their production code.
No synthetic timing here is GPU or model performance evidence.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.capture import audit_capture
from specpilot.cloud import load_job
from specpilot.dataset import prepare_dataset
from specpilot.experiment import (collect_experiment, comparison_manifest, experiment_status,
                                  fit_experiment, freeze_experiment, prepare_experiment, run_stage)
from specpilot.io import read_json, write_json
from specpilot.modeling import load_predictor
from specpilot.observer import RoundObserver
from tests.test_dataset import fixture_config

PROJECT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for row in rows))


def make_fixture_spec(root: Path) -> Path:
    """Three conditions, three run replicates, two independently tuned natives."""
    root.mkdir(parents=True, exist_ok=True)
    data_dir = root / "dataset_input"
    data_dir.mkdir()
    data_config = fixture_config(data_dir)
    prepare_dataset(data_config, root / "dataset", allow_fixture=True)
    engine = read_json(PROJECT / "configs/engine_5090_bridge_smoke.json")
    engine.update(model_path="fixture-target", draft_model_path="fixture-draft",
                  model_revision=None, draft_model_revision=None, adaptive_config="adaptive.json")
    write_json(root / "engine.json", engine)
    adaptive = read_json(PROJECT / "configs/adaptive_5090.json")
    write_json(root / "adaptive.json", adaptive)
    write_json(root / "native_slow.json", {**adaptive, "update_interval": 5})
    write_json(root / "native_fast.json", {**adaptive, "update_interval": 3})
    spec = {"schema_version": 1, "engine_config": "engine.json", "dataset": "dataset",
            "pristine_python": "fixture-pristine-python", "patched_python": "fixture-patched-python",
            "seed": 5090, "repetitions": 3, "calibration_repetitions": 1,
            "requests_per_run": 2, "calibration_requests": 2, "max_tokens": 16,
            "warmup_requests": 1, "slo": {"ttft_s": 1.0, "gap_s": .2},
            "timeout_s": 10, "startup_timeout_s": 10,
            "conditions": [{"id": kind, "length_bucket": "1-16", "kind": kind,
                            "rate": 2.0, "max_workers": workers}
                           for kind, workers in (("steady", 1), ("step", 2), ("burst", 2))],
            "native_candidates": [{"id": "slow", "config": "native_slow.json"},
                                  {"id": "fast", "config": "native_fast.json"}], "policy": {}}
    return write_json(root / "experiment.json", spec)


class CPUFixtureRunner:
    """Persist explicit fixtures instead of launching a server or inferring."""

    def __init__(self, plan_dir: Path, *, fail_once: set[str] | None = None,
                 mismatch_labels: set[str] | None = None):
        self.plan_dir = plan_dir
        self.plan = read_json(plan_dir / "plan.json")
        self.jobs = {job["job_id"]: job for stage in self.plan["jobs"].values() for job in stage}
        self.fail_once = set(fail_once or ())
        self.mismatch_labels = set(mismatch_labels or ())
        self.calls = []

    def __call__(self, job_path, output_dir, **kwargs) -> dict:
        loaded = load_job(job_path)
        job_id = Path(job_path).parent.name
        job = self.jobs[job_id]
        self.calls.append(job_id)
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=False)
        snapshot = output / "job"
        snapshot.mkdir()
        for name in ("job.json", *loaded["manifest"]["inputs"]):
            (snapshot / name).write_bytes((loaded["root"] / name).read_bytes())
        trace = loaded["rows"]
        contract = loaded["manifest"]["execution"]
        if not contract["fixture"]:
            raise AssertionError("The CPU fixture runner refuses non-fixture jobs")
        status = "failed" if job_id in self.fail_once else "passed"
        self.fail_once.discard(job_id)
        label = job["label"]
        duration = {"target": 12.0, "static1": 10.0, "static3": 8.0, "static5": 9.0,
                    "native_slow": 8.5, "native_fast": 7.5, "native_pristine": 7.5,
                    "native_patched": 7.6, "noop": 7.7, "observe": 7.8,
                    "table": 7.2, "ridge": 7.0}.get(label, 12.0)
        duration *= 1 + .03 * int(job["replicate_id"][1:])
        requests = output / "requests"
        requests.mkdir()
        metadata = {"run_id": "cpu-fixture-" + job_id + "-" + output.name,
                    "status": "finished", "model": loaded["config"]["served_model_name"],
                    "trace_sha256": sha(loaded["root"] / "trace.jsonl"), "offered": len(trace),
                    "duration_s": duration, "max_workers": contract["max_workers"],
                    "timeout_s": contract["timeout_s"], "slo": contract["slo"],
                    "measurement_source": "software_fixture", "workload_sources": ["fixture"],
                    "splits": [job["split"]], "endpoint": "fixture://no-server-no-network",
                    "gpu_model_execution_verified": False, "performance_claims_allowed": False}
        write_json(requests / "metadata.json", metadata)
        outcomes, events = [], []
        for i, row in enumerate(trace):
            outcomes.append({"request_id": row["request_id"], "complete": True, "status": "complete",
                             "e2e_s": .5, "ttft_s": .1 + i * .01,
                             "max_stream_silence_s": .05, "server_ttft_s": .08,
                             "end_s": duration, "completion_tokens": 4,
                             "prompt_tokens": row["metadata"]["input_tokens"],
                             "token_count_source": "server_usage", "content_event_count": 1,
                             "measurement_source": "software_fixture"})
            text = "fixture-answer-for-" + row["metadata"]["prompt_id"]
            if label in self.mismatch_labels:
                text += "-intentional-mismatch"
            events.append({"request_id": row["request_id"], "event_index": 0, "text": text,
                           "measurement_source": "software_fixture"})
        jsonl(requests / "requests.jsonl", outcomes)
        jsonl(requests / "content_events.jsonl", events)
        write_json(output / "preflight.json", {
            "status": "software_fixture_only", "ready": False, "simulated": True,
            "environment": {"sglang_version": "fixture-0.5.22",
                            "torch": {"version": "fixture", "cuda_runtime": None, "gpus": []},
                            "nvidia_smi": {"gpus": []}},
            "tokenizer_versions": {"transformers": None, "tokenizers": None},
            "gpu_model_execution_verified": False})
        write_json(output / "readiness.json", {
            "status": "software_fixture_only", "server_started": False,
            "server_info": {"configuration": {"attention_backend": "fixture",
                                              "prefill_attention_backend": "fixture",
                                              "decode_attention_backend": "fixture"}}})
        if loaded["bridge"] is not None:
            bridge = loaded["bridge"]
            rounds = 0
            with RoundObserver(output / "capture", {"source": "fixture",
                               "purpose": "CPU orchestration integration fixture", "config": bridge},
                               flush_every=1) as observer:
                observer.audit({"event": "capture_started", "source": "fixture", "run_id": job_id})
                if bridge["mode"] == "collect":
                    for i, request in enumerate(trace):
                        for round_index in range(3):
                            step = bridge["fixed_step"]
                            context = request["metadata"]["input_tokens"] + round_index * (step + 1)
                            record = {"schema_version": 1, "run_id": job_id, "source": "fixture",
                                      "split": job["split"], "step": step, "batch_size": 1,
                                      "padded_batch_size": 1, "context_mean": float(context), "context_max": float(context),
                                      "recent_accept": 1.0 + round_index * .1, "accepted_draft_tokens": step,
                                      "committed_tokens": step + 1, "round_ms": 2 + step * .35 + i * .02 + round_index * .01,
                                      "complete_round": True, "prompt_ids": [request["metadata"]["prompt_id"]],
                                      "request_group_id": request["metadata"]["dataset_group_id"]}
                            if not observer.submit(record):
                                raise AssertionError("Fixture observer dropped a record")
                            rounds += 1
                observer.audit({"event": "bridge_summary", "source": "fixture", "disabled": False,
                                "counters": {"rows_enqueued": rounds, "rows_excluded": 0, "round_aborts": 0,
                                             "observer_errors": 0, "observer_drops": 0,
                                             "decode_started": rounds, "decode_committed": rounds}})
            audit = audit_capture(output / "capture")
            if not audit["valid"]:
                raise AssertionError(audit["reasons"])
            write_json(output / "capture_audit.json", audit)
        result = {"schema_version": 1, "status": status, "passed": status == "passed",
                  "scope": "single_host_formal_experiment", "mode": loaded["manifest"]["mode"],
                  "bridge_mode": loaded["bridge"]["mode"] if loaded["bridge"] else None,
                  "execution": contract, "workload_fixture": True,
                  "fixture": True, "execution_source": "CPUFixtureRunner", "engine_process_started": False,
                  "gpu_model_execution_verified": False, "performance_claims_allowed": False,
                  "error": "Intentional fixture failure to exercise retained retry" if status == "failed" else None}
        write_json(output / "result.json", result)
        write_json(output / "evidence_index.json", {"schema_version": 1, "source": "fixture", "files": [
            {"path": path.relative_to(output).as_posix(), "sha256": sha(path), "bytes": path.stat().st_size}
            for path in sorted(output.rglob("*")) if path.is_file()]})
        return result


def run_fixture_lifecycle(destination: Path) -> dict:
    """Retain a complete fixture experiment; used by the validation script."""
    destination.mkdir(parents=True, exist_ok=False)
    spec = make_fixture_spec(destination / "inputs")
    plan = destination / "experiment"
    prepared = prepare_experiment(spec, plan, allow_fixture=True)
    runner = CPUFixtureRunner(plan)
    checks = []

    def expect_rejection(name, callback):
        try:
            callback()
        except (ValueError, OSError, RuntimeError) as exc:
            checks.append({"name": name, "passed": True, "rejection": str(exc)})
        else:
            raise AssertionError(name + " unexpectedly passed")

    with patch("specpilot.experiment.run_job", side_effect=runner):
        expect_rejection("test_before_fit_and_freeze", lambda: run_stage(plan, "test"))
        expect_rejection("fit_before_calibration", lambda: fit_experiment(plan))
        first = read_json(plan / "plan.json")["jobs"]["calibration"][0]["job_id"]
        runner.fail_once.add(first)
        initial = run_stage(plan, "calibration", max_jobs=1)
        if initial["stages"]["calibration"]["status_counts"].get("failed") != 1:
            raise AssertionError("Intentional failed attempt was lost")
        run_stage(plan, "calibration")
        expect_rejection("fit_with_failed_calibration", lambda: fit_experiment(plan))
        calibration = run_stage(plan, "calibration", retry_failed=True)
        training = fit_experiment(plan)
        expect_rejection("test_before_freeze", lambda: run_stage(plan, "test"))
        validation = run_stage(plan, "validation")
        freeze = freeze_experiment(plan)
        expect_rejection("validation_after_freeze", lambda: run_stage(plan, "validation"))
        tested = run_stage(plan, "test")
        expect_rejection("fit_after_test", lambda: fit_experiment(plan))
        frozen_bytes = (plan / "freeze.json").read_bytes()
        try:
            (plan / "freeze.json").write_bytes(frozen_bytes + b"\n")
            expect_rejection("modified_freeze_blocks_test_resume", lambda: run_stage(plan, "test"))
        finally:
            (plan / "freeze.json").write_bytes(frozen_bytes)
        calls_before = len(runner.calls)
        resumed = run_stage(plan, "test")
        if len(runner.calls) != calls_before or resumed["executed_this_command"] != 0:
            raise AssertionError("Resume reexecuted a successful test job")
        checks.append({"name": "resume_skips_verified_success", "passed": True})
    collection = collect_experiment(plan, destination / "collected", bootstrap_samples=100)
    report = read_json(destination / "collected/against_target.json")
    if not collection["complete"] or not collection["correctness_passed"] or not collection["fixture"]:
        raise AssertionError("Test collection failed fixture correctness or completeness")
    for alias, baseline in (("target", "target"), ("best_static", "static3"), ("native", "native_pristine")):
        comparison = read_json(destination / f"collected/against_{alias}.json")
        if comparison["baseline"] != baseline or comparison["performance_claims_allowed"]:
            raise AssertionError("Collected baseline identity or fixture claim boundary is invalid")
    status = experiment_status(plan)
    for stage, expected in (("calibration", 18), ("validation", 72), ("test", 90)):
        if status["stages"][stage]["planned"] != expected or not status["stages"][stage]["complete"]:
            raise AssertionError(f"Incomplete {stage} fixture stage")
    if freeze["selected_static"] != "static3" or freeze["selected_native"] != "fast":
        raise AssertionError("Validation selection did not follow declared fixture scores")
    if not report["fixture_workload"] or report["performance_claims_allowed"]:
        raise AssertionError("Fixture comparison leaked a performance claim")
    for kind in ("table", "ridge"):
        model = load_predictor(plan / f"models/{kind}.json")
        if not model.metadata["training"]["contains_fixture_data"] or model.metadata["training"]["row_counts"]["test"]:
            raise AssertionError("Fit leaked test records or relabeled fixture data")
    state = read_json(plan / "state.json")
    history = state["jobs"][first]
    if [a["status"] for a in history] != ["failed", "passed"]:
        raise AssertionError("Retry history was overwritten")
    checks.extend([
        {"name": "all_three_stages_complete", "passed": True},
        {"name": "train_val_only_real_merge_and_fits", "passed": True},
        {"name": "validation_selects_static3_and_native_fast", "passed": True},
        {"name": "failed_attempt_retained_on_retry", "passed": True},
        {"name": "fixture_comparison_cannot_claim_speedup", "passed": True},
        {"name": "test_collection_correctness_and_three_frozen_baselines", "passed": True},
    ])
    return {"schema_version": 1, "status": "passed", "source": "software_fixture",
            "gpu_model_execution_verified": False, "performance_claims_allowed": False,
            "mocked_boundary": "specpilot.experiment.run_job only; no server process or GPU execution",
            "planned_jobs": {stage: details["planned"] for stage, details in status["stages"].items()},
            "runner_calls": len(runner.calls), "checks": checks,
            "selection": {"static": freeze["selected_static"], "native": freeze["selected_native"]},
            "test_comparison": {"usable_runs": report["usable_runs"], "fixture_workload": report["fixture_workload"]},
            "test_collection": {"complete": collection["complete"], "correctness_passed": collection["correctness_passed"],
                                "selected_static": collection["selected_static"], "selected_native": collection["selected_native"],
                                "baselines": ["target", "static3", "native_pristine"], "bootstrap_samples": 100},
            "plan": str(plan / "plan.json"), "comparison": str(destination / "collected/against_target.html"),
            "collection": str(destination / "collected/collection.json")}


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def prepare(self):
        spec = make_fixture_spec(self.root / "inputs")
        plan = self.root / "experiment"
        prepare_experiment(spec, plan, allow_fixture=True)
        return plan, CPUFixtureRunner(plan)

    def test_full_fixture_lifecycle_and_persistent_evidence(self):
        result = run_fixture_lifecycle(self.root / "lifecycle")
        self.assertEqual(result["planned_jobs"], {"calibration": 18, "validation": 72, "test": 90})
        self.assertEqual(result["runner_calls"], 181)
        self.assertEqual(result["test_comparison"]["usable_runs"], 90)
        self.assertTrue(all(item["passed"] for item in result["checks"]))
        self.assertFalse(result["gpu_model_execution_verified"])

    def test_fixture_requires_explicit_opt_in_and_two_environments(self):
        spec = make_fixture_spec(self.root / "inputs")
        with self.assertRaisesRegex(ValueError, "Fixture"):
            prepare_experiment(spec, self.root / "denied")
        value = read_json(spec)
        value["patched_python"] = value["pristine_python"]
        write_json(spec, value)
        with self.assertRaisesRegex(ValueError, "separate pristine"):
            prepare_experiment(spec, self.root / "same-python", allow_fixture=True)

    def test_plan_retains_same_trace_per_block_and_rotates_order(self):
        plan, _ = self.prepare()
        value = read_json(plan / "plan.json")
        blocks = {}
        for job in value["jobs"]["validation"]:
            key = (job["condition_id"], job["replicate_id"])
            blocks.setdefault(key, []).append(job)
        self.assertEqual(len(blocks), 9)
        starts = set()
        for jobs in blocks.values():
            self.assertEqual(len(jobs), 8)
            self.assertEqual(len({job["trace_id"] for job in jobs}), 1)
            starts.add(jobs[0]["label"])
        self.assertGreater(len(starts), 1)
        self.assertEqual({job["split"] for job in value["jobs"]["calibration"]}, {"train", "val"})
        self.assertEqual({job["split"] for job in value["jobs"]["test"]}, {"test"})

    def test_trace_input_tamper_blocks_before_runner(self):
        plan, runner = self.prepare()
        value = read_json(plan / "plan.json")
        trace = plan / next(iter(value["traces"].values()))["path"]
        trace.write_text(trace.read_text() + "\n")
        with patch("specpilot.experiment.run_job", side_effect=runner):
            with self.assertRaisesRegex(ValueError, "input changed"):
                run_stage(plan, "calibration")
        self.assertEqual(runner.calls, [])

    def test_finished_capture_tamper_blocks_resume_and_fit(self):
        plan, runner = self.prepare()
        with patch("specpilot.experiment.run_job", side_effect=runner):
            run_stage(plan, "calibration")
            state = read_json(plan / "state.json")
            first = next(iter(state["jobs"].values()))[-1]
            rounds = plan / first["path"] / "capture/rounds.jsonl"
            rounds.write_text(rounds.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                run_stage(plan, "calibration")
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                fit_experiment(plan)

    def test_trained_model_tamper_blocks_validation(self):
        plan, runner = self.prepare()
        with patch("specpilot.experiment.run_job", side_effect=runner):
            run_stage(plan, "calibration")
            fit_experiment(plan)
            model = plan / "models/table.json"
            model.write_text(model.read_text() + "\n")
            before = len(runner.calls)
            with self.assertRaisesRegex(ValueError, "trained model"):
                run_stage(plan, "validation")
            self.assertEqual(len(runner.calls), before)

    def test_incomplete_validation_cannot_freeze_and_missing_runs_are_reported(self):
        plan, runner = self.prepare()
        with patch("specpilot.experiment.run_job", side_effect=runner):
            run_stage(plan, "calibration")
            fit_experiment(plan)
            run_stage(plan, "validation", max_jobs=1)
            with self.assertRaisesRegex(ValueError, "validation is incomplete"):
                freeze_experiment(plan)
        comparison = comparison_manifest(plan, "validation")
        self.assertEqual(Counter(row["status"] for row in comparison["runs"]), {"passed": 1, "missing": 71})
        self.assertFalse((plan / "freeze.json").exists())

    def test_greedy_mismatch_prevents_freeze(self):
        plan, runner = self.prepare()
        runner.mismatch_labels.add("ridge")
        with patch("specpilot.experiment.run_job", side_effect=runner):
            run_stage(plan, "calibration")
            fit_experiment(plan)
            run_stage(plan, "validation")
            with self.assertRaisesRegex(ValueError, "Greedy validation agreement failed"):
                freeze_experiment(plan)
        correctness = read_json(plan / "validation_correctness.json")
        self.assertFalse(correctness["passed"])
        self.assertFalse((plan / "freeze.json").exists())

    def test_swapped_valid_cached_job_bundle_is_rejected_before_retry_execution(self):
        plan, runner = self.prepare()
        jobs = read_json(plan / "plan.json")["jobs"]["validation"][:2]
        runner.fail_once.update(job["job_id"] for job in jobs)
        with patch("specpilot.experiment.run_job", side_effect=runner):
            run_stage(plan, "calibration")
            fit_experiment(plan)
            run_stage(plan, "validation", max_jobs=2)
            first = plan / "jobs" / jobs[0]["job_id"]
            second = plan / "jobs" / jobs[1]["job_id"]
            temporary = plan / "swapped-job-temporary"
            first.rename(temporary)
            second.rename(first)
            temporary.rename(second)
            # Both directories still contain internally valid hashed jobs, but
            # their treatment no longer matches the predeclared experimental arm.
            load_job(first)
            load_job(second)
            before = len(runner.calls)
            result = run_stage(plan, "validation", retry_failed=True, max_jobs=1)
            self.assertEqual(len(runner.calls), before)
            self.assertEqual(result["executed_this_command"], 1)
        state = read_json(plan / "state.json")
        attempt = state["jobs"][jobs[0]["job_id"]][-1]
        self.assertEqual(attempt["status"], "failed")
        self.assertIsNotNone(attempt["error"])

    def test_validation_measured_failure_cannot_be_erased_by_successful_retry(self):
        plan, runner = self.prepare()
        job = read_json(plan / "plan.json")["jobs"]["validation"][0]
        runner.fail_once.add(job["job_id"])
        with patch("specpilot.experiment.run_job", side_effect=runner):
            run_stage(plan, "calibration")
            fit_experiment(plan)
            run_stage(plan, "validation")
            result = run_stage(plan, "validation", retry_failed=True)
            self.assertTrue(result["stages"]["validation"]["complete"])
            manifest = comparison_manifest(plan, "validation")
            self.assertEqual(len(manifest["runs"]), 73)
            self.assertEqual(Counter(row["status"] for row in manifest["runs"]), {"passed": 72, "failed": 1})
            with self.assertRaisesRegex(ValueError, "unusable|mismatched|incomplete pairing"):
                freeze_experiment(plan)
        self.assertFalse((plan / "freeze.json").exists())


if __name__ == "__main__":
    unittest.main()
