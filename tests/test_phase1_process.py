"""Actual child/session cleanup tests; no inference runtime or GPU required."""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from specpilot import phase1_process as process_api


CHILD = """
import os, signal, sys, time
from pathlib import Path
if sys.argv[2] == 'ignore':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()))
while True:
    time.sleep(1)
"""

PARENT = """
import os, signal, subprocess, sys, time
from pathlib import Path
mode, ready, child_code, child_signal, new_group = sys.argv[1:]
child = subprocess.Popen([sys.executable, '-c', child_code, ready, child_signal],
                         process_group=0 if new_group == 'yes' else -1)
deadline = time.monotonic() + 5
while not Path(ready).exists():
    if time.monotonic() >= deadline:
        raise SystemExit(3)
    time.sleep(0.01)
if mode == 'early_exit':
    raise SystemExit(0)
if mode == 'graceful':
    def stop(sig, frame):
        child.terminate()
        child.wait(timeout=2)
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
Path(ready + '.parent').write_text(str(os.getpid()))
while True:
    time.sleep(1)
"""


@unittest.skipUnless(process_api.process_support()["supported"],
                     "Requires Linux procfs and pidfds")
class Phase1ProcessTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.children = []
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        for process in self.children:
            process_api.stop_owned_process(process, 0.2)

    def _launch(self, code, *args):
        process = process_api.start_owned_process(
            [sys.executable, "-c", code, *args],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.children.append(process)
        return process

    def _await_file(self, path):
        deadline = time.monotonic() + 5
        while not path.exists():
            if time.monotonic() >= deadline:
                self.fail("Fixture child did not start within deadline")
            time.sleep(0.01)
        return int(path.read_text())

    def _parent(self, mode="normal", child_signal="normal", new_group="no"):
        ready = Path(self.directory.name) / f"child-{len(self.children)}"
        process = self._launch(PARENT, mode, str(ready), CHILD, child_signal, new_group)
        child_pid = self._await_file(ready)
        if mode != "early_exit":
            self._await_file(Path(str(ready) + ".parent"))
        return process, child_pid

    def assertNotLive(self, pid):
        try:
            identity = process_api._identity(pid)
        except (FileNotFoundError, ProcessLookupError):
            return
        self.assertFalse(identity.live, f"Fixture process {pid} remains live")

    def test_start_creates_owned_session(self):
        process = self._launch("import time; time.sleep(60)")
        self.assertEqual(os.getsid(process.pid), process.pid)
        self.assertEqual(os.getpgid(process.pid), process.pid)
        self.assertNotEqual(os.getsid(0), process.pid)

    def test_normal_parent_and_worker_are_cleaned(self):
        process, child_pid = self._parent()
        result = process_api.stop_owned_process(process, 1)
        self.assertTrue(result["clean"])
        self.assertFalse(result["forced"])
        self.assertEqual(result["remaining_pids"], [])
        self.assertNotLive(child_pid)
        self.assertIsNotNone(process.poll())

    def test_graceful_parent_can_drain_its_child(self):
        process, child_pid = self._parent("graceful")
        result = process_api.stop_owned_process(process, 1)
        self.assertTrue(result["clean"])
        self.assertFalse(result["forced"])
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["term_signalled"], 1)
        self.assertNotLive(child_pid)

    def test_early_parent_exit_does_not_leave_orphan(self):
        process, child_pid = self._parent("early_exit")
        self.assertEqual(process.wait(timeout=5), 0)
        self.assertTrue(process_api._identity(child_pid).live)
        result = process_api.stop_owned_process(process, 1)
        self.assertTrue(result["clean"])
        self.assertFalse(result["forced"])
        self.assertEqual(result["method"], "orphan_session_sigterm")
        self.assertNotLive(child_pid)

    def test_ignoring_term_orphan_is_killed_within_bound(self):
        process, child_pid = self._parent("early_exit", "ignore")
        process.wait(timeout=5)
        started = time.monotonic()
        result = process_api.stop_owned_process(process, 0.1)
        self.assertLess(time.monotonic() - started, 3)
        self.assertTrue(result["clean"])
        self.assertTrue(result["forced"])
        self.assertGreater(result["kill_signalled"], 0)
        self.assertNotLive(child_pid)

    def test_workers_in_another_group_of_owned_session_are_cleaned(self):
        process, child_pid = self._parent("early_exit", "ignore", "yes")
        process.wait(timeout=5)
        self.assertEqual(os.getpgid(child_pid), child_pid)
        self.assertEqual(os.getsid(child_pid), process.pid)
        result = process_api.stop_owned_process(process, 0.1)
        self.assertTrue(result["clean"])
        self.assertNotLive(child_pid)

    def test_term_ignoring_leader_is_killed(self):
        ready = Path(self.directory.name) / "leader"
        process = self._launch(CHILD, str(ready), "ignore")
        self._await_file(ready)
        result = process_api.stop_owned_process(process, 0.1)
        self.assertTrue(result["clean"])
        self.assertTrue(result["forced"])
        self.assertEqual(result["exit_code"], -signal.SIGKILL)

    def test_already_exited_leader_and_repeat_shutdown_are_safe(self):
        process = self._launch("pass")
        process.wait(timeout=5)
        result = process_api.stop_owned_process(process, 0.1)
        self.assertEqual(result["method"], "already_exited")
        self.assertTrue(result["clean"])
        self.assertEqual(process_api.stop_owned_process(process, 0.1), result)

    def test_unmanaged_process_in_caller_group_is_never_signalled(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            self.assertEqual(os.getpgid(process.pid), os.getpgrp())
            with self.assertRaisesRegex(ValueError, "not created"):
                process_api.stop_owned_process(process, 0.1)
            self.assertIsNone(process.poll())
        finally:
            process.terminate()
            process.wait(timeout=5)

    def test_reused_pid_observation_is_not_signalled(self):
        process = self._launch("import time; time.sleep(60)")
        owned = getattr(process, process_api._MARKER)
        member = process_api._identity(process.pid)
        with patch.object(process_api, "_identity", return_value=replace(member, started=member.started + 1)), \
                patch.object(signal, "pidfd_send_signal") as send:
            self.assertFalse(process_api._signal_member(member, owned, signal.SIGTERM))
            send.assert_not_called()

    def test_failed_identity_handshake_cleans_an_observed_owned_session(self):
        ready = Path(self.directory.name) / "handshake-child"
        captured = []
        real_popen, real_identity = subprocess.Popen, process_api._identity
        changed = False

        def launch(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            captured.append(process)
            return process

        def observe(pid):
            nonlocal changed
            value = real_identity(pid)
            if captured and pid == captured[0].pid and not changed:
                self._await_file(Path(str(ready) + ".parent"))
                changed = True
                # The session identity is known, but a failed process-group
                # handshake must still clean its already-created worker.
                return replace(value, pgid=os.getpgrp())
            return value

        with patch.object(subprocess, "Popen", side_effect=launch), \
                patch.object(process_api, "_identity", side_effect=observe):
            with self.assertRaisesRegex(RuntimeError, "own session"):
                process_api.start_owned_process(
                    [sys.executable, "-c", PARENT, "normal", str(ready), CHILD, "normal", "no"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.children.extend(captured)
        self.assertIsNotNone(captured[0].poll())
        self.assertNotLive(int(ready.read_text()))

    def test_launch_rejects_shell_and_foreign_session_options(self):
        for kwargs in ({"shell": True}, {"start_new_session": False},
                       {"preexec_fn": os.setsid}, {"process_group": os.getpgrp()}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                process_api.start_owned_process([sys.executable, "-c", "pass"], **kwargs)

    def test_nonfinite_and_nonpositive_deadlines_are_rejected(self):
        for value in (float("inf"), float("nan"), -1, 0, True, "1"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                process_api.stop_owned_process(object(), value)


if __name__ == "__main__":
    unittest.main()
