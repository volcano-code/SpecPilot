"""Verify meaningful command contracts without a GPU or network dependency."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.cli import main


class CLITests(unittest.TestCase):
    def invoke(self, args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_trace_example_and_check(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            code, output, error = self.invoke(["trace", "example", "--count", "5", "--kind", "burst",
                                               "--output", str(trace)])
            self.assertEqual(code, 0, error)
            self.assertTrue(json.loads(output)["fixture"])
            self.assertEqual(len(trace.read_text().splitlines()), 5)
            code, output, error = self.invoke(["trace", "check", str(trace)])
            self.assertEqual(code, 0, error)
            self.assertEqual(json.loads(output)["records"], 5)

    def test_memory_preserves_unknown_overhead(self):
        code, output, error = self.invoke(["memory", "--batch", "16", "--input-tokens", "8192",
                                           "--output-tokens", "512"])
        self.assertEqual(code, 0, error)
        result = json.loads(output)
        self.assertEqual(result["components_gib"]["target_kv"], 17)
        self.assertIsNone(result["total_estimate_gib"])
        self.assertEqual(result["capacity_status"], "estimated_exceeds_capacity")

    def test_bad_values_return_actionable_nonzero(self):
        code, output, error = self.invoke(["memory", "--batch", "0"])
        self.assertEqual(code, 2)
        self.assertEqual(output, "")
        self.assertIn("batch", error)
        self.assertNotIn("Traceback", error)

    def test_require_gpu_is_an_explicit_gate(self):
        with patch("specpilot.environment.diagnose", return_value={"gpu_ready": False}) as diagnose:
            code, output, error = self.invoke(["doctor", "--require-gpu", "--skip-torch"])
            self.assertEqual(code, 1, error)
            self.assertFalse(json.loads(output)["gpu_ready"])
            diagnose.assert_called_once_with(".", probe_torch=False)

    def test_missing_file_fails_without_traceback(self):
        code, output, error = self.invoke(["trace", "check", "/definitely/not/a/trace.jsonl"])
        self.assertEqual(code, 2)
        self.assertIn("specpilot:", error)


if __name__ == "__main__":
    unittest.main()
