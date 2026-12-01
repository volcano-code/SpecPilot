import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from specpilot.launcher import launch_engine

CONFIG = str(Path(__file__).resolve().parents[1] / "configs/engine_5090_smoke.json")


class LauncherTests(unittest.TestCase):
    def probe(self, compatible=True):
        return subprocess.CompletedProcess([], 0, json.dumps({
            "installed": compatible, "version_matches_reference": compatible,
            "launch_graph_fields_match": compatible, "adaptive_protocol_matches": compatible,
            "version": "0.5.22", "reference_version": "0.5.22",
        }), "")

    def test_mismatch_never_starts_engine(self):
        with tempfile.TemporaryDirectory() as directory, patch("specpilot.launcher.subprocess.run", return_value=self.probe(False)), patch("specpilot.launcher.subprocess.Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                launch_engine(CONFIG, "target", str(Path(directory) / "run"))
            popen.assert_not_called()

    def test_old_probe_cannot_certify_a_different_version(self):
        probe = self.probe()
        result = json.loads(probe.stdout)
        result["version"] = "0.5.21"
        result["reference_version"] = "0.5.21"
        probe.stdout = json.dumps(result)
        with tempfile.TemporaryDirectory() as directory, patch("specpilot.launcher.subprocess.run", return_value=probe), patch("specpilot.launcher.subprocess.Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                launch_engine(CONFIG, "target", directory)
            popen.assert_not_called()

    def test_prior_launch_evidence_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory, patch("specpilot.launcher.subprocess.run", return_value=self.probe()), patch("specpilot.launcher.subprocess.Popen") as popen:
            prior = Path(directory) / "launch.json"
            prior.write_text("original", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty"):
                launch_engine(CONFIG, "target", directory)
            self.assertEqual(prior.read_text(), "original")
            popen.assert_not_called()

    def test_exit_and_config_recorded_without_gpu_claim(self):
        with tempfile.TemporaryDirectory() as directory, patch("specpilot.launcher.subprocess.run", return_value=self.probe()), patch("specpilot.launcher.subprocess.Popen") as popen, patch("sys.stdout", new_callable=io.StringIO):
            process = popen.return_value
            process.stdout = io.StringIO("fixture process log\n")
            process.wait.return_value = 7
            self.assertEqual(launch_engine(CONFIG, "static", directory, step=3), 7)
            manifest = json.loads((Path(directory) / "launch.json").read_text())
            self.assertEqual(manifest["exit_code"], 7)
            self.assertFalse(manifest["gpu_execution_verified"])
            self.assertEqual(manifest["static_step"], 3)
            self.assertEqual((Path(directory) / "server.log").read_text(), "fixture process log\n")


if __name__ == "__main__":
    unittest.main()
