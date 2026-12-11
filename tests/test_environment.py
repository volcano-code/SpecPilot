import json
import subprocess
import unittest
from unittest.mock import patch

from specpilot.environment import _probe_nvidia, _probe_torch, diagnose


class EnvironmentTests(unittest.TestCase):
    def test_no_gpu_is_not_reported_as_ready(self):
        with patch("specpilot.environment._probe_nvidia", return_value={"status": "not_found", "gpus": []}), \
             patch("specpilot.environment._probe_torch", return_value={
                 "status": "not_installed", "cuda_available": False, "gpus": [], "reason": "not installed"}):
            result = diagnose()
        self.assertFalse(result["gpu_ready"])
        self.assertEqual(result["scope"], "current_execution_environment")
        self.assertEqual(result["reason"], "not installed")
        self.assertFalse(result["sglang_model_execution_verified"])
        self.assertIn("disk", result)
        json.dumps(result, allow_nan=False)

    def test_skipped_torch_never_imports(self):
        with patch("specpilot.environment._probe_nvidia", return_value={"status": "ok", "gpus": [{"name": "RTX 5090"}]}), \
             patch("specpilot.environment._probe_torch") as probe:
            result = diagnose(probe_torch=False)
        probe.assert_not_called()
        self.assertFalse(result["gpu_ready"])
        self.assertEqual(result["torch"]["status"], "skipped")

    def test_cuda_visibility_is_not_an_engine_execution_claim(self):
        with patch("specpilot.environment._probe_nvidia", return_value={"status": "not_found", "gpus": []}), \
             patch("specpilot.environment._probe_torch", return_value={
                 "status": "ok", "cuda_available": True, "gpus": [{"name": "fixture"}], "reason": None}):
            result = diagnose()
        self.assertTrue(result["gpu_ready"])
        self.assertFalse(result["sglang_model_execution_verified"])

    def test_nvidia_output_and_no_shell(self):
        done = subprocess.CompletedProcess([], 0, '0, NVIDIA GeForce RTX 5090, 32607, 30000, 580.65.06\n', '')
        with patch("specpilot.environment.shutil.which", return_value="/usr/bin/nvidia-smi"), \
             patch("specpilot.environment.subprocess.run", return_value=done) as run:
            result = _probe_nvidia()
        self.assertEqual(result["gpus"][0]["memory_total_mib"], 32607)
        self.assertIsInstance(run.call_args.args[0], list)
        self.assertNotIn("shell", run.call_args.kwargs)
        self.assertLessEqual(run.call_args.kwargs["timeout"], 20)

    def test_bad_or_timed_out_gpu_probes_report_failures(self):
        with patch("specpilot.environment.shutil.which", return_value="/usr/bin/nvidia-smi"), \
             patch("specpilot.environment.subprocess.run", return_value=
                   subprocess.CompletedProcess([], 0, "0, GPU, NaN, 0, driver\n", "")):
            self.assertEqual(_probe_nvidia()["status"], "invalid_output")
        with patch("specpilot.environment.importlib.util.find_spec", return_value=object()), \
             patch("specpilot.environment.subprocess.run", side_effect=subprocess.TimeoutExpired("python", 20)):
            result = _probe_torch()
        self.assertEqual(result["status"], "timeout")
        self.assertFalse(result["cuda_available"])


if __name__ == "__main__":
    unittest.main()
