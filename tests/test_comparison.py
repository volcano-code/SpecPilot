"""Replicate fixtures validate inference/accounting, never GPU performance."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.comparison import compare_runs, paired_bootstrap, write_comparison
from specpilot.reporting import build_report


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.next_id = 0

    def run_entry(self, label, replicate, *, stage="test", condition="steady-b1", duration=10,
                  ttft=0.4, failures=0, missing=0, token_missing=False, status="passed",
                  environment=None):
        self.next_id += 1
        directory = self.root / f"run-{self.next_id}"
        directory.mkdir()
        expected = {"trace_sha256": "a" * 64, "model": "served-fixture", "offered": 4,
                    "max_workers": 4, "timeout_s": 120.0,
                    "slo": {"ttft_s": 1.0, "gap_s": 0.2}}
        metadata = {**expected, "run_id": f"independent-{self.next_id}", "status": "finished",
                    "duration_s": duration, "measurement_source": "http",
                    "workload_sources": ["fixture"], "splits": ["val" if stage == "validation" else "test"],
                    "endpoint": "http://fixture"}
        (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        rows = []
        for index in range(4 - missing):
            failed = index < failures
            rows.append({"request_id": f"request-{index}", "complete": not failed,
                         "status": "timeout" if failed else "complete", "e2e_s": 1.0,
                         "ttft_s": None if failed else ttft, "end_s": duration,
                         "max_stream_silence_s": 0.1, "server_ttft_s": 0.2,
                         "completion_tokens": None if token_missing and index == 0 else 8,
                         "token_count_source": "server_usage"})
        (directory / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return {"label": label, "condition_id": condition, "replicate_id": str(replicate),
                "stage": stage, "pair_id": f"{stage}/{condition}/{replicate}", "run_dir": str(directory),
                "status": status, "expected": expected,
                "environment": environment or {"gpu": "fixture", "torch": "fixture", "model_revision": "a" * 40}}

    def manifest(self, count=3):
        runs = []
        for replicate in range(count):
            runs.append(self.run_entry("target", replicate, duration=10 + replicate, ttft=0.5 + 0.05 * replicate))
            runs.append(self.run_entry("candidate", replicate, duration=(10 + replicate) * 0.8,
                                       ttft=(0.5 + 0.05 * replicate) * 0.8))
        return {"schema_version": 1, "baseline": "target", "runs": runs}

    def compare(self, manifest):
        return compare_runs(manifest, bootstrap_samples=200, seed=17)

    def comparison(self, report):
        return report["groups"][0]["comparisons"][0]

    def test_three_paired_runs_use_run_units_and_direction_aware_effects(self):
        report = self.compare(self.manifest())
        comparison = self.comparison(report)
        self.assertEqual(report["usable_runs"], 6)
        self.assertEqual(comparison["complete_pairs"], 3)
        goodput = comparison["metrics"]["goodput_rps"]
        self.assertEqual(goodput["paired_runs"], 3)
        self.assertEqual(goodput["sampling_unit"], "paired_independent_run")
        self.assertAlmostEqual(goodput["relative_improvement_pct"], 25)
        self.assertEqual(goodput["ci_status"], "available")
        self.assertAlmostEqual(goodput["confidence_interval"]["relative_improvement_pct"][0], 25)
        ttft = comparison["metrics"]["ttft_p95_s"]
        self.assertAlmostEqual(ttft["relative_improvement_pct"], 20)
        self.assertLess(ttft["mean_difference"], 0)
        self.assertGreater(ttft["favorable_change"], 0)
        self.assertTrue(any("Fewer than ten" in warning for warning in ttft["warnings"]))
        self.assertFalse(report["performance_claims_allowed"])
        self.assertTrue(report["fixture_workload"])

    def test_seed_repeats_identical_intervals(self):
        first = paired_bootstrap([1, 2, 4, 6], [2, 1, 6, 8], bootstrap_samples=300, seed=71)
        second = paired_bootstrap([1, 2, 4, 6], [2, 1, 6, 8], bootstrap_samples=300, seed=71)
        self.assertEqual(first, second)

    def test_two_runs_are_descriptive_only(self):
        metric = self.comparison(self.compare(self.manifest(2)))["metrics"]["goodput_rps"]
        self.assertEqual(metric["ci_status"], "insufficient_replicates")
        self.assertIsNone(metric["confidence_interval"])
        self.assertIsNotNone(metric["relative_improvement_pct"])

    def test_missing_planned_job_suppresses_interval_without_inventing_zero(self):
        manifest = self.manifest(4)
        manifest["runs"][-1]["run_dir"] = None
        manifest["runs"][-1]["status"] = "missing"
        report = self.compare(manifest)
        metric = self.comparison(report)["metrics"]["goodput_rps"]
        self.assertEqual(metric["eligible_pairs"], 3)
        self.assertEqual(metric["expected_pairs"], 4)
        self.assertEqual(metric["ci_status"], "incomplete_pair_coverage")
        self.assertIsNone(metric["confidence_interval"])
        arm = next(arm for arm in report["groups"][0]["arms"] if arm["label"] == "candidate")
        self.assertEqual(arm["metrics"]["goodput_rps"]["count"], 3)
        self.assertEqual(arm["run_status_counts"]["missing"], 1)

    def test_completed_request_errors_count_against_goodput_and_disable_latency_ci(self):
        manifest = self.manifest()
        manifest["runs"][-1] = self.run_entry("candidate", 2, failures=1)
        report = self.compare(manifest)
        metric = self.comparison(report)["metrics"]
        self.assertEqual(metric["goodput_rps"]["ci_status"], "available")
        self.assertEqual(metric["ttft_p95_s"]["ci_status"], "incomplete_pair_coverage")
        record = report["runs"][-1]
        self.assertTrue(record["usable"])
        self.assertEqual(record["summary"]["error"], 1)
        self.assertAlmostEqual(record["metrics"]["goodput_rps"], 0.3)
        self.assertIsNone(record["metrics"]["ttft_p95_s"])

    def test_missing_request_outcomes_retained_but_run_is_not_usable(self):
        manifest = self.manifest()
        manifest["runs"][-1] = self.run_entry("candidate", 2, missing=1)
        report = self.compare(manifest)
        self.assertEqual(report["runs"][-1]["summary"]["missing_outcomes"], 1)
        self.assertFalse(report["runs"][-1]["usable"])
        self.assertEqual(self.comparison(report)["metrics"]["goodput_rps"]["ci_status"], "incomplete_pair_coverage")

    def test_failed_orchestrator_job_with_finished_http_is_not_silently_passed(self):
        manifest = self.manifest()
        manifest["runs"][-1]["status"] = "failed"
        report = self.compare(manifest)
        self.assertEqual(report["runs"][-1]["status"], "failed")
        self.assertIsNotNone(report["runs"][-1]["summary"])
        self.assertFalse(report["runs"][-1]["usable"])

    def test_partial_token_coverage_only_suppresses_token_comparison(self):
        manifest = self.manifest()
        manifest["runs"][-1] = self.run_entry("candidate", 2, token_missing=True)
        comparison = self.comparison(self.compare(manifest))
        self.assertEqual(comparison["metrics"]["goodput_rps"]["ci_status"], "available")
        self.assertIsNone(comparison["metrics"]["output_tokens_per_s"]["confidence_interval"])
        self.assertEqual(comparison["metrics"]["output_tokens_per_s"]["eligible_pairs"], 2)

    def test_zero_baseline_does_not_produce_infinity_or_drop_undefined_draws(self):
        metric = paired_bootstrap([0, 0, 0], [1, 2, 3], bootstrap_samples=200)
        self.assertIsNone(metric["relative_improvement_pct"])
        self.assertIsNone(metric["confidence_interval"]["relative_improvement_pct"])
        self.assertEqual(metric["confidence_interval"]["undefined_relative_resamples"], 200)
        self.assertIsNotNone(metric["confidence_interval"]["mean_difference"])
        json.dumps(metric, allow_nan=False)
        partial = paired_bootstrap([0, 0, 1], [1, 2, 3], bootstrap_samples=200)
        self.assertGreater(partial["confidence_interval"]["undefined_relative_resamples"], 0)
        self.assertIsNone(partial["confidence_interval"]["relative_improvement_pct"])

    def test_explicit_pairing_is_required(self):
        manifest = self.manifest()
        for run in manifest["runs"]:
            run.pop("pair_id")
        comparison = self.comparison(self.compare(manifest))
        self.assertEqual(comparison["complete_pairs"], 0)
        self.assertIsNone(comparison["metrics"]["goodput_rps"]["confidence_interval"])
        self.assertIn("explicit_pair_id_missing_or_mismatched", comparison["pairs"][0]["issues"])

    def test_actual_trace_hash_must_match_frozen_expected(self):
        manifest = self.manifest()
        entry = manifest["runs"][-1]
        metadata_path = Path(entry["run_dir"]) / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["trace_sha256"] = "b" * 64
        metadata_path.write_text(json.dumps(metadata))
        report = self.compare(manifest)
        self.assertFalse(report["runs"][-1]["usable"])
        self.assertIn("expected_metadata_mismatch:trace_sha256", report["runs"][-1]["issues"])

    def test_even_valid_different_trace_pair_is_not_matched(self):
        manifest = self.manifest()
        entry = manifest["runs"][-1]
        metadata_path = Path(entry["run_dir"]) / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["trace_sha256"] = entry["expected"]["trace_sha256"] = "b" * 64
        metadata_path.write_text(json.dumps(metadata))
        comparison = self.comparison(self.compare(manifest))
        self.assertEqual(comparison["complete_pairs"], 2)
        self.assertIn("trace_or_measurement_protocol_mismatch", comparison["pairs"][-1]["issues"])

    def test_environment_drift_prevents_pooled_ci(self):
        manifest = self.manifest()
        for entry in manifest["runs"][-2:]:
            entry["environment"]["gpu"] = "different-device"
        comparison = self.comparison(self.compare(manifest))
        self.assertEqual(comparison["complete_pairs"], 3)
        self.assertFalse(comparison["controlled_context_consistent"])
        self.assertEqual(comparison["metrics"]["goodput_rps"]["ci_status"], "controlled_context_mismatch")

    def test_recorded_environment_must_match_manifest_environment(self):
        manifest = self.manifest()
        entry = manifest["runs"][-1]
        path = Path(entry["run_dir"]) / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["comparison_environment"] = {"gpu": "different"}
        path.write_text(json.dumps(metadata))
        record = self.compare(manifest)["runs"][-1]
        self.assertIn("recorded_environment_identity_mismatch", record["issues"])
        self.assertFalse(record["usable"])

    def test_duplicate_run_directory_cannot_become_replication(self):
        manifest = self.manifest()
        manifest["runs"][-1]["run_dir"] = manifest["runs"][-3]["run_dir"]
        with self.assertRaisesRegex(ValueError, "directory cannot be reused"):
            self.compare(manifest)

    def test_copied_run_id_cannot_become_replication(self):
        manifest = self.manifest()
        first = Path(manifest["runs"][0]["run_dir"]) / "metadata.json"
        last = Path(manifest["runs"][-1]["run_dir"]) / "metadata.json"
        metadata = json.loads(last.read_text())
        metadata["run_id"] = json.loads(first.read_text())["run_id"]
        last.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "Duplicate benchmark run_id"):
            self.compare(manifest)

    def test_duplicate_pair_identifier_cannot_hide_replicate_identity(self):
        manifest = self.manifest()
        manifest["runs"][-1]["pair_id"] = manifest["runs"][1]["pair_id"]
        with self.assertRaisesRegex(ValueError, "pair_id cannot identify multiple"):
            self.compare(manifest)

    def test_duplicate_planned_entry_rejected(self):
        manifest = self.manifest()
        manifest["runs"].append(copy.deepcopy(manifest["runs"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate planned"):
            self.compare(manifest)

    def test_validation_and_test_are_never_pooled(self):
        manifest = self.manifest()
        for replicate in range(3):
            manifest["runs"].append(self.run_entry("target", replicate, stage="validation"))
            manifest["runs"].append(self.run_entry("candidate", replicate, stage="validation"))
        report = self.compare(manifest)
        self.assertEqual({group["stage"] for group in report["groups"]}, {"validation", "test"})
        for group in report["groups"]:
            self.assertEqual(group["comparisons"][0]["complete_pairs"], 3)

    def test_wrong_raw_split_cannot_be_relabelled_validation(self):
        manifest = self.manifest()
        for entry in manifest["runs"]:
            entry["stage"] = "validation"
        report = self.compare(manifest)
        self.assertEqual(report["usable_runs"], 0)
        self.assertIn("benchmark_split_does_not_match_comparison_stage", report["runs"][0]["issues"])

    def test_evidence_mutation_during_read_rejected(self):
        manifest = self.manifest(1)

        def changing_report(directory):
            report = build_report(directory)
            path = Path(directory) / "requests.jsonl"
            path.write_text(path.read_text() + "\n")
            return report

        with patch("specpilot.comparison.build_report", side_effect=changing_report):
            report = self.compare(manifest)
        self.assertEqual(report["usable_runs"], 0)
        self.assertIn("benchmark_evidence_changed_during_read", report["runs"][0]["issues"][0])

    def test_missing_baseline_arm_is_an_explicit_incomplete_comparison(self):
        manifest = self.manifest()
        manifest["runs"] = [entry for entry in manifest["runs"] if entry["label"] == "candidate"]
        report = self.compare(manifest)
        self.assertFalse(report["groups"][0]["baseline_present"])
        self.assertEqual(self.comparison(report)["complete_pairs"], 0)

    def test_json_html_outputs_preserve_failures_and_escape_labels(self):
        manifest = self.manifest()
        for entry in manifest["runs"]:
            if entry["label"] == "candidate":
                entry["label"] = '<img src="x" onerror="bad()">'
        output = self.root / "comparison.html"
        report = write_comparison(manifest, output, bootstrap_samples=100)
        text = output.read_text()
        self.assertNotIn('<img src="x"', text)
        self.assertIn("&lt;img", text)
        self.assertNotIn("<script", text)
        self.assertNotIn("<link", text)
        self.assertIn("Every planned run", text)
        self.assertIn("GPU execution unverified", text)
        self.assertTrue(report["fixture_workload"])
        saved = write_comparison(manifest, self.root / "comparison.json", bootstrap_samples=100)
        self.assertEqual(json.loads((self.root / "comparison.json").read_text()), saved)

    def test_file_manifest_resolves_relative_run_directories(self):
        manifest = self.manifest()
        for entry in manifest["runs"]:
            entry["run_dir"] = Path(entry["run_dir"]).name
        path = self.root / "manifest.json"
        path.write_text(json.dumps(manifest))
        report = compare_runs(path, bootstrap_samples=100)
        self.assertEqual(report["usable_runs"], 6)

    def test_malformed_expected_protocol_fails_before_inference(self):
        manifest = self.manifest()
        manifest["runs"][0]["expected"].pop("timeout_s")
        with self.assertRaisesRegex(ValueError, "expected object must contain exactly"):
            self.compare(manifest)
        for invalid in (True, float("nan"), 0, 1):
            with self.subTest(confidence=invalid):
                with self.assertRaises(ValueError):
                    paired_bootstrap([1, 1, 1], [2, 2, 2], confidence=invalid)

    def test_missing_hardware_identity_cannot_pass_matching(self):
        manifest = self.manifest()
        manifest["runs"][0]["environment"] = {}
        with self.assertRaisesRegex(ValueError, "environment identity"):
            self.compare(manifest)

    def test_extreme_ratio_does_not_emit_nonfinite_json(self):
        metric = paired_bootstrap([1e-308] * 3, [1e308] * 3, bootstrap_samples=100)
        self.assertIsNone(metric["relative_improvement_pct"])
        self.assertIsNone(metric["confidence_interval"]["relative_improvement_pct"])
        json.dumps(metric, allow_nan=False)

    def test_malformed_existing_evidence_is_retained_as_invalid_job(self):
        manifest = self.manifest()
        path = Path(manifest["runs"][-1]["run_dir"]) / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["slo"] = []
        path.write_text(json.dumps(metadata))
        report = self.compare(manifest)
        self.assertEqual(report["runs"][-1]["status"], "invalid")
        self.assertIn("invalid_benchmark_evidence", report["runs"][-1]["issues"][0])


if __name__ == "__main__":
    unittest.main()
