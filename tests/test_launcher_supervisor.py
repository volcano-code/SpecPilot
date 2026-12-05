"""Exercise supervised ownership using real CPU processes, never a GPU model."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from specpilot.io import write_json
from specpilot.launcher import _stop_owned_process, launch_engine


ROOT = Path(__file__).resolve().parents[1]
PROFILE = str(ROOT / "configs/engine_5090_smoke.json")
CHILD = r'''
from pathlib import Path
import signal
import sys
import time
root = Path(sys.argv[1])
def stop(signum, frame):
    (root / "stopped").write_text(str(signum))
    print("CPU fixture graceful stop", flush=True)
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
print("CPU fixture ready", flush=True)
(root / "ready").write_text("ready")
while True:
    time.sleep(0.02)
'''


@unittest.skipUnless(os.name == "posix", "Cloud supervision requires POSIX process ownership")
class SupervisedLauncherTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.processes = []
        self.addCleanup(self.cleanup_processes)

    def cleanup_processes(self):
        for process in self.processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)

    def probe(self):
        return subprocess.CompletedProcess([], 0, json.dumps({
            "installed": True, "version_matches_reference": True,
            "launch_graph_fields_match": True, "adaptive_protocol_matches": True,
            "version": "0.5.22", "reference_version": "0.5.22",
        }), "")

    def ready(self, process):
        self.processes.append(process)
        deadline = time.monotonic() + 5
        while not (self.root / "ready").exists():
            if process.poll() is not None or time.monotonic() >= deadline:
                self.fail("Owned CPU process did not reach its signal-ready boundary")
            time.sleep(0.01)
        self.assertIsNone(process.poll())

    def launch(self, supervisor, *, command=None):
        argv = command or [sys.executable, "-u", "-c", CHILD, str(self.root)]
        with patch("specpilot.launcher.subprocess.run", return_value=self.probe()), \
             patch("specpilot.launcher.build_launch_command", return_value=argv), \
             patch("sys.stdout", new_callable=io.StringIO):
            return launch_engine(PROFILE, "target", str(self.root / "launch"),
                                 supervisor=supervisor)

    def manifest(self):
        return json.loads((self.root / "launch/launch.json").read_text())

    def test_supervisor_owns_engine_and_drains_gracefully_without_signaling_sibling(self):
        sibling = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                   start_new_session=True)
        self.processes.append(sibling)

        def supervise(process):
            self.ready(process)
            self.assertEqual(os.getpgid(process.pid), process.pid)
            self.assertNotEqual(os.getpgid(process.pid), os.getpgrp())

        self.assertEqual(self.launch(supervise), 0)
        manifest = self.manifest()
        self.assertTrue(manifest["supervisor_requested"])
        self.assertTrue(manifest["supervisor_completed"])
        self.assertEqual(manifest["engine_pid"], self.processes[-1].pid)
        self.assertEqual(manifest["exit_code"], 0)
        self.assertEqual(manifest["engine_exit_code"], 0)
        self.assertEqual(manifest["shutdown"]["method"], "parent_sigterm")
        self.assertTrue(manifest["log_relay_complete"])
        self.assertEqual(manifest["cleanup_errors"], [])
        self.assertIsNone(sibling.poll())
        self.assertTrue((self.root / "stopped").exists())
        self.assertIn("graceful stop", (self.root / "launch/server.log").read_text())
        self.assertFalse(manifest["gpu_execution_verified"])

    def test_callback_exception_is_preserved_after_real_engine_cleanup(self):
        original = ValueError("cloud request failed")

        def supervise(process):
            self.ready(process)
            raise original

        with self.assertRaises(ValueError) as raised:
            self.launch(supervise)
        self.assertIs(raised.exception, original)
        manifest = self.manifest()
        self.assertFalse(manifest["supervisor_completed"])
        self.assertEqual(manifest["error_type"], "ValueError")
        self.assertEqual(manifest["exit_code"], 1)
        self.assertEqual(manifest["engine_exit_code"], 0)
        self.assertIsNotNone(manifest["finished_at_utc"])
        self.assertTrue((self.root / "stopped").exists())

    def test_callback_ctrl_c_is_preserved_and_manifest_records_interruption(self):
        original = KeyboardInterrupt()

        def supervise(process):
            self.ready(process)
            raise original

        with self.assertRaises(KeyboardInterrupt) as raised:
            self.launch(supervise)
        self.assertIs(raised.exception, original)
        manifest = self.manifest()
        self.assertTrue(manifest["interrupted"])
        self.assertEqual(manifest["exit_code"], 130)
        self.assertEqual(manifest["engine_exit_code"], 0)
        self.assertTrue(manifest["log_relay_complete"])

    def test_premature_engine_exit_cannot_pass_supervised_run(self):
        def supervise(process):
            self.processes.append(process)
            self.assertEqual(process.wait(timeout=5), 7)

        with self.assertRaisesRegex(RuntimeError, "exited before shutdown"):
            self.launch(supervise, command=[sys.executable, "-c", "raise SystemExit(7)"])
        manifest = self.manifest()
        self.assertTrue(manifest["supervisor_completed"])
        self.assertEqual(manifest["engine_exit_code"], 7)
        self.assertEqual(manifest["exit_code"], 1)
        self.assertEqual(manifest["shutdown"]["method"], "already_exited")

    def test_forced_engine_cleanup_does_not_become_success(self):
        def forced_stop(process):
            process.kill()
            process.wait(timeout=5)
            return {"method": "timeout_group_kill", "graceful_requested": True,
                    "forced_group_kill": True}

        with patch("specpilot.launcher._stop_owned_process", side_effect=forced_stop):
            with self.assertRaisesRegex(RuntimeError, "graceful shutdown"):
                self.launch(self.ready)
        manifest = self.manifest()
        self.assertTrue(manifest["shutdown"]["forced_group_kill"])
        self.assertNotEqual(manifest["exit_code"], 0)
        self.assertEqual(manifest["engine_exit_code"], -9)

    def test_nonzero_sigterm_handler_exit_cannot_pass_supervised_run(self):
        failing_handler = CHILD.replace("raise SystemExit(0)", "raise SystemExit(7)")
        with self.assertRaisesRegex(RuntimeError, "error during shutdown"):
            self.launch(self.ready, command=[sys.executable, "-u", "-c", failing_handler,
                                             str(self.root)])
        manifest = self.manifest()
        self.assertTrue(manifest["supervisor_completed"])
        self.assertEqual(manifest["shutdown"]["method"], "parent_sigterm")
        self.assertFalse(manifest["shutdown"]["forced_group_kill"])
        self.assertEqual(manifest["engine_exit_code"], 7)
        self.assertEqual(manifest["exit_code"], 1)
        self.assertTrue(manifest["log_relay_complete"])

    def test_cleanup_error_does_not_replace_callback_failure(self):
        original = ValueError("original supervision failure")

        def supervise(process):
            self.ready(process)
            raise original

        def fail_after_stopping(process):
            _stop_owned_process(process)
            raise RuntimeError("cleanup fixture failure")

        with patch("specpilot.launcher._stop_owned_process", side_effect=fail_after_stopping):
            with self.assertRaises(ValueError) as raised:
                self.launch(supervise)
        self.assertIs(raised.exception, original)
        manifest = self.manifest()
        self.assertEqual(manifest["cleanup_errors"], ["shutdown:RuntimeError"])
        self.assertEqual(manifest["engine_exit_code"], 0)
        self.assertEqual(manifest["error_type"], "ValueError")

    def test_manifest_write_error_does_not_replace_callback_failure(self):
        original = ValueError("original supervision failure")

        def supervise(process):
            self.ready(process)
            raise original

        def persist(path, value):
            if Path(path).name == "launch.json" and value.get("finished_at_utc"):
                raise OSError("fixture disk failure")
            return write_json(path, value)

        with patch("specpilot.launcher.write_json", side_effect=persist):
            with self.assertRaises(ValueError) as raised:
                self.launch(supervise)
        self.assertIs(raised.exception, original)
        self.assertTrue((self.root / "stopped").exists())
        self.assertTrue(any("manifest could not be finalized" in note
                            for note in original.__notes__))


if __name__ == "__main__":
    unittest.main()
