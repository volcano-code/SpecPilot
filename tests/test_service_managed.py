"""Real state locks and restart preservation without a model or container daemon."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from specpilot.service import ServiceConfig
from specpilot.service_managed import _state_lock, run_managed
from .test_service_access import access_data


class ManagedServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = self.root / "config.json"
        self.raw = {"upstream_base_url": "http://127.0.0.1:30000", "model": "fixture",
                    "access": access_data(), "operational_log": {"max_bytes": 1024, "backup_count": 2}}
        self.config.write_text(json.dumps(self.raw))

    def test_restart_gets_new_directory_and_preserves_prior_evidence(self):
        paths = []
        def execute(config, destination, **options):
            self.assertIsInstance(config, ServiceConfig)
            self.assertFalse(destination.exists())
            self.assertEqual(options, {"host": "127.0.0.1", "port": 18080})
            destination.mkdir(mode=0o700)
            (destination / "sentinel").write_bytes(b"original audit evidence")
            paths.append(destination)
            return 0
        with patch("specpilot.service_managed.run_service", side_effect=execute):
            self.assertEqual(run_managed(self.config, self.root / "state"), 0)
            self.assertEqual(run_managed(self.config, self.root / "state"), 0)
        self.assertNotEqual(*paths)
        self.assertEqual(len(list((self.root / "state/runs").iterdir())), 2)
        for path in paths:
            self.assertEqual((path / "sentinel").read_bytes(), b"original audit evidence")

    def test_managed_policy_is_loaded_once_and_local_profile_is_refused(self):
        from specpilot.service import load_service_config
        validated = load_service_config(self.config)
        def load_once(_):
            self.config.write_text("{}")
            return validated
        with patch("specpilot.service_managed.load_service_config", side_effect=load_once) as load:
            with patch("specpilot.service_managed.run_service", return_value=7) as runner:
                self.assertEqual(run_managed(self.config, self.root / "state"), 7)
                self.assertIs(runner.call_args.args[0], validated)
                self.assertEqual(load.call_count, 1)
        for mutation in ({"access": {"mode": "local"}}, {"operational_log": None}):
            value = {**self.raw, **mutation}
            if value.get("operational_log") is None:
                value.pop("operational_log")
            self.config.write_text(json.dumps(value))
            state = self.root / "rejected"
            with self.assertRaises(ValueError):
                run_managed(self.config, state)
            self.assertFalse(state.exists())

    def test_active_owner_is_exclusive_and_same_lock_inode_survives(self):
        state = self.root / "state"
        with _state_lock(state):
            inode = (state / "service.lock").stat().st_ino
            with self.assertRaisesRegex(RuntimeError, "active owner"):
                with _state_lock(state):
                    self.fail("second owner acquired state")
        with _state_lock(state):
            self.assertEqual((state / "service.lock").stat().st_ino, inode)

    def test_crashed_process_releases_lock_without_removing_history(self):
        state = self.root / "state"
        code = ("from specpilot.service_managed import _state_lock; import sys,time; "
                "ctx=_state_lock(sys.argv[1]); ctx.__enter__(); print('locked',flush=True); time.sleep(20)")
        process = subprocess.Popen([sys.executable, "-c", code, str(state)],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self.assertEqual(process.stdout.readline().strip(), "locked")
            with self.assertRaises(RuntimeError):
                with _state_lock(state):
                    pass
            process.kill()
            process.wait(timeout=3)
            with _state_lock(state) as runs:
                self.assertEqual(runs, state / "runs")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=3)
            process.stdout.close()
            process.stderr.close()

    def test_symlink_shared_directory_and_hardlinked_lock_are_rejected(self):
        target = self.root / "target"
        target.mkdir(mode=0o700)
        linked = self.root / "linked"
        linked.symlink_to(target, target_is_directory=True)
        with self.assertRaises(ValueError):
            with _state_lock(linked):
                pass
        state = self.root / "state"
        state.mkdir(mode=0o755)
        with self.assertRaises(ValueError):
            with _state_lock(state):
                pass
        self.assertEqual(state.stat().st_mode & 0o777, 0o755)
        state.chmod(0o700)
        sentinel = self.root / "sentinel"
        sentinel.write_bytes(b"keep")
        sentinel.chmod(0o600)
        os.link(sentinel, state / "service.lock")
        with self.assertRaises(ValueError):
            with _state_lock(state):
                pass
        self.assertEqual(sentinel.read_bytes(), b"keep")

    def test_exception_releases_lock_and_invalid_listener_creates_nothing(self):
        state = self.root / "state"
        with patch("specpilot.service_managed.run_service", side_effect=RuntimeError("fixture")):
            with self.assertRaises(RuntimeError):
                run_managed(self.config, state)
        with _state_lock(state):
            pass
        for options in ({"host": "0.0.0.0"}, {"port": True}, {"port": 0}):
            with self.assertRaises(ValueError):
                run_managed(self.config, self.root / "invalid", **options)
        self.assertFalse((self.root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
