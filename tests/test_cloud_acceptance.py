"""Acceptance orchestration with real input files and explicitly fake engine jobs."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import scripts.cloud_acceptance as acceptance
from specpilot.cloud import load_job
from specpilot.io import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
PROFILE = str(ROOT / "configs/engine_5090_bridge_smoke.json")
READY = {"ready": True, "status": "ready", "blockers": []}


def _completed_cpu_artifacts(job_path, output_dir, **_kwargs):
    """Fake only engine execution; exercise real bundle loading and comparison."""
    job = load_job(job_path)
    requests = Path(output_dir) / "requests"
    requests.mkdir(parents=True)
    rows = job["rows"]
    write_json(requests / "metadata.json", {
        "trace_sha256": hashlib.sha256((job["root"] / "trace.jsonl").read_bytes()).hexdigest(),
        "offered": len(rows), "model": job["config"]["served_model_name"],
    })
    outcomes, events = [], []
    for row in rows:
        identifier = row["request_id"]
        outcomes.append({"request_id": identifier, "complete": True, "status": "complete",
                         "content_event_count": 1, "completion_tokens": 1})
        events.append({"request_id": identifier, "event_index": 0,
                       "text": "cpu-fixture-" + identifier})
    for name, records in (("requests.jsonl", outcomes), ("content_events.jsonl", events)):
        (requests / name).write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    return {"status": "passed", "passed": True, "error": None}


class CloudAcceptanceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_prepare_only_never_runs_even_when_preflight_is_ready(self):
        with patch("specpilot.cloud.preflight_job", return_value=READY) as preflight, \
                patch("specpilot.cloud.run_job") as run:
            result = acceptance.run_acceptance(PROFILE, str(self.root / "prepared"), prepare_only=True)
        run.assert_not_called()
        self.assertEqual(preflight.call_count, 3)
        self.assertEqual(result["status"], "prepared")
        self.assertTrue(result["ready"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["run_calls_started"], 0)
        self.assertEqual(read_json(self.root / "prepared/acceptance.json"), result)

    def test_all_preflights_are_checked_and_blocked_host_never_runs(self):
        blocked = {"ready": False, "status": "blocked", "blockers": ["fixture GPU unavailable"]}
        with patch("specpilot.cloud.preflight_job", return_value=blocked) as preflight, \
                patch("specpilot.cloud.run_job") as run:
            result = acceptance.run_acceptance(PROFILE, str(self.root / "blocked"))
        run.assert_not_called()
        self.assertEqual(preflight.call_count, 3)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["run_calls_started"], 0)
        self.assertEqual([case["name"] for case in result["cases"]], ["target", "static3", "collect3"])
        self.assertTrue(all(case["preflight_blockers"] for case in result["cases"]))

    def test_first_failed_job_prevents_later_engine_jobs(self):
        failure = {"status": "failed", "passed": False, "error": "fixture startup failure"}
        with patch("specpilot.cloud.preflight_job", return_value=READY), \
                patch("specpilot.cloud.run_job", return_value=failure) as run:
            result = acceptance.run_acceptance(PROFILE, str(self.root / "failed"))
        self.assertEqual(run.call_count, 1)
        self.assertEqual(result["status"], "failed")
        self.assertIn("fixture startup failure", result["error"])
        self.assertEqual(result["run_calls_started"], 1)
        self.assertEqual(result["completed_engine_jobs"], 0)
        self.assertEqual([case["status"] for case in result["cases"]], ["failed", "prepared", "prepared"])

    def test_three_cpu_artifacts_pass_actual_strict_greedy_comparisons(self):
        directory = self.root / "completed"
        with patch("specpilot.cloud.preflight_job", return_value=READY), \
                patch("specpilot.cloud.run_job", side_effect=_completed_cpu_artifacts) as run:
            result = acceptance.run_acceptance(PROFILE, str(directory))
        self.assertEqual(run.call_count, 3)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["completed_engine_jobs"], 3)
        self.assertEqual(len(result["comparisons"]), 2)
        for comparison in result["comparisons"]:
            self.assertTrue(comparison["passed"])
            self.assertEqual(comparison["compared"], 8)
            saved = read_json(directory / comparison["artifact"])
            self.assertEqual(saved["trace_sha256"], result["shared_trace_sha256"])
        traces = [(directory / case["job"]).parent / "trace.jsonl" for case in result["cases"]]
        self.assertEqual(len({path.read_bytes() for path in traces}), 1)
        aliases = {load_job(directory / case["job"])["config"]["served_model_name"]
                   for case in result["cases"]}
        self.assertEqual(aliases, {result["served_model_name"]})
        self.assertTrue(result["workload_fixture"])
        self.assertFalse(result["performance_speedup_measured"])
        self.assertFalse(result["hardware_independently_attested"])

    def test_invalid_request_timeout_is_rejected_before_creating_output(self):
        directory = self.root / "invalid-timeout"
        with self.assertRaisesRegex(ValueError, "request_timeout_s"):
            acceptance.run_acceptance(PROFILE, str(directory), request_timeout_s=601)
        self.assertFalse(directory.exists())

    def test_final_disk_failure_retains_original_experiment_error(self):
        original_write = acceptance.write_json

        def fail_final(path, value):
            if Path(path).name == "acceptance.json" and value.get("finished_at_utc") is not None:
                raise OSError("fixture disk failure")
            return original_write(path, value)

        with patch("specpilot.cloud.preflight_job", side_effect=RuntimeError("original probe failure")), \
                patch.object(acceptance, "write_json", side_effect=fail_final):
            result = acceptance.run_acceptance(PROFILE, str(self.root / "disk-failure"))
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["passed"])
        self.assertIn("original probe failure", result["error"])
        self.assertIn("fixture disk failure", result["finalization_errors"][0])


if __name__ == "__main__":
    unittest.main()
