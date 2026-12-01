"""Small deterministic log fixtures test accounting, not GPU performance."""

import json
from pathlib import Path
import tempfile
import unittest

from specpilot.reporting import build_report, write_report


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, rows, *, offered=None, status="finished"):
        (self.root / "metadata.json").write_text(json.dumps({
            "offered": len(rows) if offered is None else offered, "status": status,
            "duration_s": 10.0, "measurement_source": "http", "gpu_verified": False,
            "workload_sources": ["fixture"], "model": "<script>bad()</script>",
            "trace_sha256": "a" * 64,
            "endpoint": "http://local-fixture", "slo": {"ttft_s": 1.0, "gap_s": 0.2},
        }))
        (self.root / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def row(self, request_id, **overrides):
        result = {"request_id": request_id, "complete": True, "status": "complete",
                  "completion_tokens": 20, "token_count_source": "server_usage",
                  "ttft_s": 0.5, "server_ttft_s": 0.1, "e2e_s": 2.0,
                  "end_s": 2.0, "max_content_gap_s": 0.1, "final_stall_s": 0.05,
                  "max_stream_silence_s": 0.1, "client_lag_s": 0.4}
        result.update(overrides)
        return result

    def test_goodput_uses_all_offered_and_drain_duration(self):
        rows = [self.row("good"), self.row("late", ttft_s=1.5),
                self.row("stalled", final_stall_s=0.4, max_stream_silence_s=0.4),
                self.row("error", complete=False, status="timeout", ttft_s=None)]
        self.fixture(rows, offered=5)
        report = build_report(self.root)
        self.assertEqual(report["offered"], 5)
        self.assertEqual(report["complete"], 3)
        self.assertEqual(report["error"], 2)
        self.assertEqual(report["missing_outcomes"], 1)
        self.assertEqual(report["good_requests"], 1)
        self.assertEqual(report["goodput_rps"], 0.1)
        self.assertEqual(report["slo_attainment_offered"], 0.2)
        self.assertEqual(report["output_tokens_per_s"], 6)

    def test_partial_usage_never_becomes_whole_run_token_rate(self):
        self.fixture([self.row("with_usage"), self.row("without_usage", completion_tokens=None, token_count_source=None)])
        report = build_report(self.root)
        self.assertEqual(report["token_count_coverage"], 0.5)
        self.assertEqual(report["known_completion_tokens"], 20)
        self.assertIsNone(report["output_tokens_per_s"])

    def test_untrusted_or_boolean_token_counts_are_not_usage(self):
        self.fixture([self.row("characters", token_count_source="character_count"),
                      self.row("boolean", completion_tokens=True)])
        report = build_report(self.root)
        self.assertEqual(report["token_count_coverage"], 0)
        self.assertIsNone(report["output_tokens_per_s"])

    def test_missing_latencies_are_not_zeros_and_percentiles_are_explicit(self):
        self.fixture([self.row("one", ttft_s=1.0), self.row("two", ttft_s=3.0),
                      self.row("failure", complete=False, status="http_error", ttft_s=None)])
        metric = build_report(self.root)["latencies_all_observed_s"]["ttft_s"]
        self.assertEqual(metric["count"], 2)
        self.assertEqual(metric["p50"], 2)
        self.assertAlmostEqual(metric["p95"], 2.9)
        self.assertAlmostEqual(metric["p99"], 2.98)

    def test_html_is_self_contained_and_escapes_server_and_request_text(self):
        self.fixture([self.row("<img src=x onerror=bad()>")])
        report = write_report(self.root, self.root / "report.html")
        text = (self.root / "report.html").read_text()
        self.assertNotIn("<script>bad()", text)
        self.assertNotIn("<img src=x", text)
        self.assertIn("&lt;script&gt;", text)
        self.assertIn("&lt;img src=x", text)
        self.assertNotIn("<script src=", text)
        self.assertNotIn("<link ", text)
        self.assertIn("GPU execution unverified", text)
        self.assertIn("a" * 64, text)
        self.assertEqual(report["trace_sha256"], "a" * 64)
        self.assertTrue(report["fixture_workload"])
        self.assertFalse(report["gpu_verified"])

    def test_duplicate_outcomes_are_rejected(self):
        self.fixture([self.row("same"), self.row("same")])
        with self.assertRaises(ValueError):
            build_report(self.root)

    def test_json_report_and_incomplete_run_notice(self):
        self.fixture([self.row("one")], offered=2, status="running")
        report = write_report(self.root, self.root / "out.json")
        saved = json.loads((self.root / "out.json").read_text())
        self.assertEqual(saved, report)
        self.assertEqual(saved["trace_sha256"], "a" * 64)
        self.assertEqual(report["status_counts"]["missing_outcome"], 1)
        self.assertTrue(any("incomplete" in warning for warning in report["warnings"]))


if __name__ == "__main__":
    unittest.main()
