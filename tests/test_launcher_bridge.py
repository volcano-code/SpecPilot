"""Launch boundaries: explicit policy, immutable inputs, and graceful parent stop."""

import io
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from specpilot.launcher import BRIDGE_ENV, _stop_owned_process, launch_engine

ROOT = Path(__file__).resolve().parents[1]
PROFILE = str(ROOT / "configs/engine_5090_bridge_smoke.json")


class BridgeLauncherTests(unittest.TestCase):
    def probe(self, state="applied"):
        return subprocess.CompletedProcess([], 0, json.dumps({
            "installed": True, "version_matches_reference": True,
            "launch_graph_fields_match": True, "adaptive_protocol_matches": True,
            "version": "0.5.22", "reference_version": "0.5.22",
            "bridge_source_patch": {"state": state},
        }), "")

    def bridge_file(self, directory):
        path = Path(directory) / "bridge.json"
        path.write_text(json.dumps({"run_id": "unit-collect", "fixed_step": 1,
                                    "output_dir": "capture"}))
        return str(path)

    def test_inherited_policy_is_removed_from_baseline_and_probe(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {BRIDGE_ENV: "unrelated.json"}), patch("specpilot.launcher.subprocess.run", return_value=self.probe()) as probe, patch("specpilot.launcher.subprocess.Popen") as popen, patch("sys.stdout", new_callable=io.StringIO):
            popen.return_value.stdout = io.StringIO("fixture\n")
            popen.return_value.wait.return_value = 0
            self.assertEqual(launch_engine(PROFILE, "adaptive", directory), 0)
            self.assertNotIn(BRIDGE_ENV, probe.call_args.kwargs["env"])
            self.assertNotIn(BRIDGE_ENV, popen.call_args.kwargs["env"])
            manifest = json.loads((Path(directory) / "launch.json").read_text())
            self.assertIsNone(manifest["bridge_mode"])
            self.assertTrue(manifest["log_relay_complete"])

    def test_bridge_is_copied_and_explicitly_passed_to_same_engine(self):
        with tempfile.TemporaryDirectory() as directory, patch("specpilot.launcher.subprocess.run", return_value=self.probe()), patch("specpilot.launcher.subprocess.Popen") as popen, patch("sys.stdout", new_callable=io.StringIO):
            bridge = self.bridge_file(directory)
            destination = Path(directory) / "launch"
            popen.return_value.stdout = io.StringIO("fixture\n")
            popen.return_value.wait.return_value = 0
            launch_engine(PROFILE, "adaptive", str(destination), bridge_config_path=bridge)
            snapshot = destination / "bridge_config.json"
            passed = popen.call_args.kwargs["env"][BRIDGE_ENV]
            self.assertEqual(passed, str(snapshot.resolve()))
            copied = json.loads(snapshot.read_text())
            self.assertEqual(copied["fixed_step"], 1)
            self.assertEqual(copied["output_dir"], str(Path(directory) / "capture"))
            argv = popen.call_args.args[0]
            self.assertIn("--disable-overlap-schedule", argv)
            manifest = json.loads((destination / "launch.json").read_text())
            self.assertEqual(manifest["bridge_mode"], "collect")
            self.assertFalse(manifest["gpu_execution_verified"])

    def test_unpatched_installation_cannot_start_bridge(self):
        with tempfile.TemporaryDirectory() as directory, patch("specpilot.launcher.subprocess.run", return_value=self.probe("clean")), patch("specpilot.launcher.subprocess.Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "exact source patch"):
                launch_engine(PROFILE, "adaptive", str(Path(directory) / "launch"),
                              bridge_config_path=self.bridge_file(directory))
            popen.assert_not_called()

    def test_overlap_and_target_modes_fail_before_engine_probe(self):
        cases = [(str(ROOT / "configs/engine_5090_smoke.json"), "adaptive"),
                 (PROFILE, "target")]
        for profile, mode in cases:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory, patch("specpilot.launcher.subprocess.run") as probe:
                with self.assertRaisesRegex(ValueError, "non|disable_overlap|adaptive"):
                    launch_engine(profile, mode, str(Path(directory) / "launch"),
                                  bridge_config_path=self.bridge_file(directory))
                probe.assert_not_called()

    def test_parent_is_asked_to_drain_before_group_is_touched(self):
        process = Mock(pid=9876)
        process.poll.return_value = None
        process.wait.return_value = 0
        with patch("specpilot.launcher.os.killpg") as group:
            result = _stop_owned_process(process)
        process.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=40)
        group.assert_not_called()
        self.assertFalse(result["forced_group_kill"])

    @unittest.skipUnless(os.name == "posix", "process-group fallback is POSIX-specific")
    def test_forced_group_kill_requires_graceful_timeout(self):
        process = Mock(pid=9876)
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("fixture", 40), -9]
        with patch("specpilot.launcher.os.killpg") as group:
            result = _stop_owned_process(process)
        process.terminate.assert_called_once_with()
        group.assert_called_once_with(9876, signal.SIGKILL)
        self.assertTrue(result["forced_group_kill"])

    def test_capture_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory, patch("specpilot.launcher.subprocess.run", return_value=self.probe()), patch("specpilot.launcher.subprocess.Popen") as popen:
            bridge = self.bridge_file(directory)
            capture = Path(directory) / "capture"
            capture.mkdir()
            (capture / "observer.json").write_text("prior")
            with self.assertRaisesRegex(ValueError, "Capture output"):
                launch_engine(PROFILE, "adaptive", str(Path(directory) / "launch"), bridge_config_path=bridge)
            self.assertEqual((capture / "observer.json").read_text(), "prior")
            popen.assert_not_called()

    def test_broken_console_does_not_abandon_server_pipe(self):
        console = Mock()
        console.write.side_effect = BrokenPipeError("fixture disconnected console")
        with tempfile.TemporaryDirectory() as directory, patch("specpilot.launcher.subprocess.run", return_value=self.probe()), patch("specpilot.launcher.subprocess.Popen") as popen, patch("sys.stdout", console):
            popen.return_value.stdout = io.StringIO("first\nsecond\nthird\n")
            popen.return_value.wait.return_value = 0
            launch_engine(PROFILE, "target", directory)
            self.assertEqual((Path(directory) / "server.log").read_text(), "first\nsecond\nthird\n")
            manifest = json.loads((Path(directory) / "launch.json").read_text())
            self.assertEqual(manifest["log_relay_errors"], ["console:BrokenPipeError"])
            self.assertFalse(manifest["log_relay_complete"])


if __name__ == "__main__":
    unittest.main()
