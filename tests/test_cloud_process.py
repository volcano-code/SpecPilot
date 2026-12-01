"""Real CPU listeners exercise Linux endpoint ownership; no model is executed."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from specpilot.cloud_process import assert_listener_owned


LISTENER = r'''
import json
from pathlib import Path
import socket
import sys
import time
with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    Path(sys.argv[1]).write_text(json.dumps({"port": listener.getsockname()[1]}))
    while True:
        time.sleep(0.02)
'''

PARENT = r'''
import signal
import subprocess
import sys
import time
child = subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]], start_new_session=True)
def stop(signum, frame):
    child.terminate()
    child.wait(timeout=5)
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
while True:
    time.sleep(0.02)
'''


@unittest.skipUnless(sys.platform == "linux", "Endpoint ownership uses Linux procfs")
class CloudProcessTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.processes = []
        self.addCleanup(self.cleanup_processes)

    def cleanup_processes(self):
        for process in reversed(self.processes):
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            if process.stdout:
                process.stdout.close()

    def start(self, command):
        process = subprocess.Popen(command, start_new_session=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True)
        self.processes.append(process)
        return process

    def listener(self, *, descendant=False):
        marker = self.root / f"listener-{len(self.processes)}.json"
        command = ([sys.executable, "-c", PARENT, LISTENER, str(marker)] if descendant else
                   [sys.executable, "-c", LISTENER, str(marker)])
        process = self.start(command)
        deadline = time.monotonic() + 5
        while not marker.exists():
            if process.poll() is not None:
                self.fail("CPU listener exited: " + process.stdout.read())
            if time.monotonic() >= deadline:
                self.fail("CPU listener did not start")
            time.sleep(0.01)
        # The file may be visible between creation and the small JSON write.
        while True:
            try:
                port = json.loads(marker.read_text())["port"]
                break
            except json.JSONDecodeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        return process, port

    def test_direct_listener_is_owned_by_live_root(self):
        process, port = self.listener()
        result = assert_listener_owned(process, port)
        self.assertTrue(result["verified"])
        self.assertEqual(result["pid"], process.pid)
        self.assertEqual(result["listener_inode_count"], 1)
        self.assertEqual(list(result["listener_owners"].values()), [[process.pid]])
        self.assertFalse(result["source_independently_attested"])

    def test_listener_in_descendant_new_session_is_still_owned(self):
        process, port = self.listener(descendant=True)
        result = assert_listener_owned(process, port)
        self.assertTrue(result["verified"])
        self.assertGreaterEqual(result["processes_inspected"], 2)
        owners = set(pid for values in result["listener_owners"].values() for pid in values)
        self.assertNotIn(process.pid, owners)
        self.assertTrue(owners)

    def test_unrelated_listener_is_rejected_while_owned_loader_is_alive(self):
        listener, port = self.listener()
        loader = self.start([sys.executable, "-c", "import time; time.sleep(30)"])
        self.assertIsNone(loader.poll())
        with self.assertRaisesRegex(RuntimeError, "ownership could not be verified"):
            assert_listener_owned(loader, port)
        self.assertIsNone(loader.poll())
        self.assertIsNone(listener.poll())

    def test_early_engine_exit_is_rejected_before_endpoint_inspection(self):
        process = self.start([sys.executable, "-c", "raise SystemExit(0)"])
        process.wait(timeout=5)
        with patch("specpilot.cloud_process._listener_inodes") as listener_table:
            with self.assertRaisesRegex(RuntimeError, "not alive"):
                assert_listener_owned(process, 30000)
        listener_table.assert_not_called()

    def test_unreadable_owned_fds_fail_closed(self):
        process, port = self.listener()
        original = Path.iterdir

        def forbidden(path):
            if str(path) == f"/proc/{process.pid}/fd":
                raise PermissionError("fixture procfs permission failure")
            return original(path)

        with patch.object(Path, "iterdir", forbidden):
            with self.assertRaisesRegex(RuntimeError, "PermissionError"):
                assert_listener_owned(process, port)
        self.assertIsNone(process.poll())

    def test_unreadable_listener_table_fails_closed(self):
        process, port = self.listener()
        original = Path.read_text

        def forbidden(path, *args, **kwargs):
            if str(path) == "/proc/net/tcp":
                raise PermissionError("fixture procfs permission failure")
            return original(path, *args, **kwargs)

        with patch.object(Path, "read_text", forbidden):
            with self.assertRaisesRegex(RuntimeError, "PermissionError"):
                assert_listener_owned(process, port)


if __name__ == "__main__":
    unittest.main()
