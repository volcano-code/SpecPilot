"""Public CLI behavior for dry runs, blocked probes and durable run failures."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/phase1_compatibility_manifest.json"


class Phase1CLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "model"
        self.model.mkdir()

    def invoke(self, action, *args, manifest=MANIFEST):
        return subprocess.run([sys.executable, "-m", "specpilot", "phase1", action,
                               "--manifest", str(manifest), "--model-path", str(self.model), *args],
                              cwd=ROOT, capture_output=True, text=True, timeout=15, check=False)

    def test_command_is_explicitly_unexecuted(self):
        completed = self.invoke("command")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertFalse(result["executed"])
        self.assertFalse(result["model_download_started"])
        self.assertIn("--served-model-name", result["argv"])

    def test_skipped_gpu_preflight_returns_blocked_with_no_gpu_diagnostic(self):
        completed = self.invoke("preflight", "--skip-gpu-probe")
        self.assertEqual(completed.returncode, 1, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertFalse(result["ready"])
        self.assertFalse(result["gpu_probe_performed"])
        self.assertIsNone(result["gpu_diagnostic"])

    def test_preflight_does_not_ignore_host_argument(self):
        completed = self.invoke("preflight", "--skip-gpu-probe", "--host", "0.0.0.0")
        self.assertEqual(completed.returncode, 2)
        self.assertIn("127.0.0.1", completed.stderr)

    def test_nonfinite_run_timeout_is_input_error_without_output(self):
        output = self.root / "run"
        completed = self.invoke("run", "--output", str(output), "--startup-timeout", "nan")
        self.assertEqual(completed.returncode, 2)
        self.assertIn("finite", completed.stderr)
        self.assertFalse(output.exists())

    def test_run_profile_error_is_retained_and_has_nonzero_exit(self):
        manifest = self.root / "invalid.json"
        manifest.write_text("{}")
        output = self.root / "run"
        completed = self.invoke("run", "--output", str(output), manifest=manifest)
        self.assertEqual(completed.returncode, 1, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result, json.loads((output / "run.json").read_text()))
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
