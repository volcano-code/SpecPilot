"""Real process/localhost integration; only host preflight and argv are fixtures."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from specpilot.phase1_runtime import run_target_server


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/phase1_compatibility_manifest.json"
SERVER = ROOT / "tests/fixtures/phase1_server.py"


@unittest.skipUnless(sys.platform.startswith("linux"), "process ownership requires Linux procfs")
class Phase1RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.model = self.base / "model"
        self.model.mkdir()
        self.output = self.base / "run"
        self.pid_file = self.base / "fixture.pid"
        self.request_file = self.base / "request.json"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.addCleanup(self.cleanup_fixture)

    def fixture_command(self, mode):
        return [sys.executable, str(SERVER), "--port", str(self.port),
                "--model-path", str(self.model.resolve()), "--mode", mode,
                "--pid-file", str(self.pid_file), "--request-file", str(self.request_file),
                "--evidence-path", str(self.output / "run.json")]

    def cleanup_fixture(self):
        if not self.pid_file.exists():
            return
        pid = int(self.pid_file.read_text())
        try:
            if os.getsid(pid) == pid:
                os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def assert_fixture_stopped(self):
        if self.pid_file.exists():
            pid = int(self.pid_file.read_text())
            stat_path = Path(f"/proc/{pid}/stat")
            if stat_path.exists():
                state = stat_path.read_text().rsplit(")", 1)[1].split()[0]
                self.assertIn(state, {"Z", "X"}, "fixture must not remain alive")
        # No listener survives successful or failed shutdown.
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", self.port))

    def run_fixture(self, mode="normal", **kwargs):
        def build(profile, model_path, *, host, port, python_executable):
            self.assertEqual(host, "127.0.0.1")
            self.assertEqual(port, self.port)
            return self.fixture_command(mode)

        preflight = {"ready": True, "gpu_probe_performed": False,
                     "model_execution_verified": False, "source_integrity_verified": False,
                     "model_revision_verified": False, "model_bytes_verified": False}
        options = {"startup_timeout_s": 2, "request_timeout_s": 0.5, "shutdown_timeout_s": 0.3}
        options.update(kwargs)
        with patch("specpilot.phase1_runtime._preflight_profile", return_value=preflight), \
             patch("specpilot.phase1_runtime._build_command", side_effect=build):
            result = run_target_server(str(MANIFEST), str(self.model), str(self.output),
                                       port=self.port, **options)
        self.assertEqual(json.loads((self.output / "run.json").read_text()), result)
        self.assertFalse(result["model_execution_verified"])
        self.assertFalse(result["performance_claims_allowed"])
        self.assert_fixture_stopped()
        return result

    def test_owned_real_sse_server_passes_without_claiming_gpu_execution(self):
        result = self.run_fixture()
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["status"], "passed")
        self.assertTrue(result["http_smoke_verified"])
        self.assertTrue(result["endpoint_ownership_verified"])
        self.assertTrue(result["shutdown"]["clean"])
        self.assertFalse(result["shutdown"]["forced"])
        request = json.loads(self.request_file.read_text())
        self.assertTrue(request["stream"])
        self.assertEqual(request["model"], "specpilot-target-only")
        self.assertNotIn("must-not-appear-in-run-evidence", json.dumps(result))

    def test_server_version_mismatch_fails_before_inference(self):
        result = self.run_fixture("wrong-version")
        self.assertFalse(result["passed"])
        self.assertFalse(self.request_file.exists())

    def test_live_model_mismatch_fails_before_inference(self):
        result = self.run_fixture("wrong-model")
        self.assertFalse(result["passed"])
        self.assertFalse(self.request_file.exists())

    def test_truncated_stream_fails_with_retained_evidence(self):
        result = self.run_fixture("truncated-sse")
        self.assertFalse(result["passed"])
        self.assertFalse(result["http_smoke_verified"])
        self.assertNotEqual(result["status"], "passed")

    def test_empty_stream_content_is_not_success(self):
        result = self.run_fixture("empty-content")
        self.assertFalse(result["passed"])
        self.assertFalse(result["http_smoke_verified"])

    def test_requested_usage_must_be_received(self):
        result = self.run_fixture("missing-usage")
        self.assertFalse(result["passed"])
        self.assertFalse(result["http_smoke_verified"])

    def test_early_child_exit_is_reported_and_reaped(self):
        result = self.run_fixture("early-exit")
        self.assertFalse(result["passed"])
        self.assertEqual(result["engine_exit_code"], 27)
        self.assertTrue((self.output / "server.log").is_file())

    def test_startup_deadline_stops_child(self):
        started = time.monotonic()
        result = self.run_fixture("startup-timeout", startup_timeout_s=0.3)
        self.assertFalse(result["passed"])
        self.assertLess(time.monotonic() - started, 2)

    def test_heartbeat_stream_cannot_extend_request_deadline(self):
        started = time.monotonic()
        result = self.run_fixture("request-timeout", request_timeout_s=0.2)
        self.assertFalse(result["passed"])
        self.assertFalse(result["http_smoke_verified"])
        self.assertLess(time.monotonic() - started, 2)

    def test_forced_cleanup_prevents_success_even_after_valid_stream(self):
        result = self.run_fixture("forced-cleanup", shutdown_timeout_s=0.1)
        self.assertFalse(result["passed"])
        self.assertNotEqual(result["status"], "passed")
        self.assertTrue(result["http_smoke_verified"])
        self.assertTrue(result["shutdown"]["forced"])
        self.assertTrue(result["shutdown"]["clean"])

    def test_occupied_port_is_refused_without_launching_a_child(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", self.port))
            occupied.listen()
            with patch("specpilot.phase1_runtime._preflight_profile", return_value={"ready": True}), \
                 patch("specpilot.phase1_runtime._build_command", return_value=self.fixture_command("normal")):
                result = run_target_server(str(MANIFEST), str(self.model), str(self.output),
                                           port=self.port, startup_timeout_s=0.3,
                                           request_timeout_s=0.2, shutdown_timeout_s=0.2)
            self.assertFalse(result["passed"])
            self.assertFalse(self.pid_file.exists(), "adapter must not start a child on an occupied port")
            self.assertEqual(json.loads((self.output / "run.json").read_text()), result)
            self.assertEqual(occupied.getsockname()[1], self.port)

    def test_blocked_preflight_keeps_evidence_and_does_not_launch(self):
        with patch("specpilot.phase1_runtime._preflight_profile", return_value={"ready": False}), \
             patch("specpilot.phase1_runtime._build_command", return_value=self.fixture_command("normal")):
            result = run_target_server(str(MANIFEST), str(self.model), str(self.output), port=self.port)
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(self.pid_file.exists())
        self.assertEqual(json.loads((self.output / "run.json").read_text()), result)

    def test_sigterm_interrupts_isolated_adapter_and_stops_server(self):
        command = self.fixture_command("request-timeout") + ["--adapter-run", "--output-dir", str(self.output)]
        driver = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  start_new_session=True)
        try:
            deadline = time.monotonic() + 4
            while not self.request_file.exists() and driver.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(self.request_file.exists(), "isolated adapter did not reach the stream")
            driver.send_signal(signal.SIGTERM)
            _, stderr = driver.communicate(timeout=4)
            self.assertNotEqual(driver.returncode, 0, stderr.decode())
            result = json.loads((self.output / "run.json").read_text())
            self.assertFalse(result["passed"])
            self.assertEqual(result["status"], "interrupted")
            self.assert_fixture_stopped()
        finally:
            if driver.poll() is None:
                driver.kill()
            driver.communicate(timeout=2)


if __name__ == "__main__":
    unittest.main()
