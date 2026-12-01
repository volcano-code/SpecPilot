"""Cloud orchestration on CPU fixtures; no test here executes SGLang or a GPU."""

from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

from specpilot.cloud import _wait_ready, load_job, prepare_job, run_job
from specpilot.integrations.sglang import load_engine_config
from specpilot.io import read_json, write_json
from specpilot.observer import RoundObserver
from tests.test_observer import record

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/engine_5090_bridge_smoke.json"
BRIDGE = ROOT / "configs/bridge_collect_step3.json"


class _CloudHTTPFixture(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.seen.append(("GET", self.path, None))
        value = dict(self.server.info)
        if self.server.change_info is not None:
            self.server.change_info(value, sum(row[0] == "GET" for row in self.server.seen))
        payload = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append(("POST", self.path, body))
        if body.get("stream") and self.server.on_stream is not None:
            self.server.on_stream()
        if not body.get("stream"):
            payload = json.dumps({"model": body["model"], "id": "cpu-fixture",
                                  "choices": [{"text": "Fixture output", "finish_reason": "stop"}],
                                  "usage": {"completion_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        values = [
            {"choices": [{"index": 0, "text": "Fixture output", "finish_reason": None}]},
            {"choices": [{"index": 0, "text": "", "finish_reason": "stop"}]},
            {"choices": [], "usage": {"completion_tokens": 2}},
        ]
        payload = "".join("data: " + json.dumps(value) + "\n\n" for value in values)
        if not self.server.incomplete:
            payload += "data: [DONE]\n\n"
        self.wfile.write(payload.encode())
        self.wfile.flush()


@contextmanager
def _server(port, info, *, seen, change_info=None, on_stream=None, incomplete=False):
    server = ThreadingHTTPServer(("127.0.0.1", port), _CloudHTTPFixture)
    server.daemon_threads = True
    server.info, server.seen, server.change_info = info, seen, change_info
    server.on_stream, server.incomplete = on_stream, incomplete
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class CloudJobTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sequence = 0

    def prepare(self, *, mode="target", bridge=False, port=30000, trace_path=None):
        self.sequence += 1
        config = load_engine_config(PROFILE)
        config["port"] = port
        source = self.root / f"source-{self.sequence}.json"
        write_json(source, config)
        return Path(prepare_job(str(source), str(self.root / f"job-{self.sequence}"), mode=mode,
                               bridge_config_path=str(BRIDGE) if bridge else None,
                               trace_path=trace_path, request_count=1)["job_path"])

    def available_port(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            return probe.getsockname()[1]

    def update_input(self, job_path, name, update):
        target = job_path.parent / name
        value = read_json(target)
        update(value)
        write_json(target, value)
        manifest = read_json(job_path)
        manifest["inputs"][name] = hashlib.sha256(target.read_bytes()).hexdigest()
        write_json(job_path, manifest)

    def assert_index(self, directory):
        manifest = read_json(directory / "evidence_index.json")
        names = {item["path"] for item in manifest["files"]}
        self.assertIn("result.json", names)
        self.assertIn("preflight.json", names)
        self.assertNotIn("evidence_index.json", names)
        for item in manifest["files"]:
            payload = (directory / item["path"]).read_bytes()
            self.assertEqual(item["bytes"], len(payload))
            self.assertEqual(item["sha256"], hashlib.sha256(payload).hexdigest())
        self.assertFalse(manifest["source_independently_attested"])

    def fake_launch(self, *, seen, change_info=None, capture_case="valid", incomplete=False,
                    forced_shutdown=False):
        """CPU HTTP/observer fixture through the real supervisor callback contract."""
        def launch(config_path, mode, output_dir, *, step=None, bridge_config_path=None,
                   supervisor=None):
            self.assertTrue(callable(supervisor))
            config = load_engine_config(config_path)
            info = {"version": config["sglang_version"], "model_path": config["model_path"],
                    "served_model_name": config["served_model_name"],
                    "speculative_algorithm": None if mode == "target" else "EAGLE3",
                    "speculative_adaptive": mode == "adaptive",
                    "speculative_draft_model_path": config["draft_model_path"],
                    "speculative_num_steps": step if step is not None else config["initial_steps"]}
            observer, bridge, counters = None, None, {"rows": 0, "acknowledged": False}
            if bridge_config_path is not None and capture_case != "missing":
                from specpilot.bridge_config import load_bridge_config
                bridge = load_bridge_config(bridge_config_path)
                provenance = {"source": "engine", "config": dict(bridge),
                              "test_fixture": True,
                              "capabilities": {"load_format": "auto", "draft_load_format": "auto",
                                               "simulate_accept_length": 0}}
                if capture_case == "wrong_provenance":
                    provenance["config"]["mode"] = "observe"
                if capture_case == "dummy":
                    provenance["capabilities"]["load_format"] = "dummy"
                observer = RoundObserver(bridge["output_dir"], provenance, flush_every=1)

            def on_stream():
                if observer is None:
                    return
                marker = read_json(Path(bridge["output_dir"]) / "START.json")
                self.assertEqual(marker["run_id"], bridge["run_id"])
                if not counters["acknowledged"] and capture_case != "no_ack":
                    observer.audit({"event": "capture_started", "source": "engine",
                                    "run_id": "unrelated-run" if capture_case == "wrong_ack" else bridge["run_id"]})
                    counters["acknowledged"] = True
                if capture_case != "zero_rows":
                    observer.submit(record(counters["rows"], source="engine", run_id=bridge["run_id"],
                                           step=bridge["fixed_step"], split=bridge["split"]))
                    counters["rows"] += 1

            process = SimpleNamespace(pid=12001, returncode=None, poll=lambda: None)
            try:
                with _server(config["port"], info, seen=seen, change_info=change_info,
                             on_stream=on_stream, incomplete=incomplete):
                    supervisor(process)
            finally:
                if observer is not None:
                    count = counters["rows"]
                    observer.audit({"event": "bridge_summary", "source": "engine", "disabled": False,
                                    "counters": {"rows_enqueued": count, "rows_excluded": 0,
                                                 "round_aborts": 0, "observer_errors": 0, "observer_drops": 0,
                                                 "decode_started": count, "decode_committed": count}})
                    observer.close()
                write_json(Path(output_dir) / "launch.json", {
                    "exit_code": 0, "log_relay_complete": True,
                    "shutdown": {"method": "cpu_fixture_cleanup", "forced_group_kill": forced_shutdown,
                                 "graceful_requested": not forced_shutdown},
                    "gpu_execution_verified": False, "test_fixture": True,
                })
            return 0
        return launch

    def run_fixture(self, *, bridge=False, capture_case="valid", change_info=None,
                    incomplete=False, forced_shutdown=False):
        job = self.prepare(mode="adaptive" if bridge else "target", bridge=bridge,
                           port=self.available_port())
        destination, seen = self.root / f"run-{self.sequence}", []
        with patch("specpilot.cloud.preflight_job", return_value={"ready": True, "fixture": True}), \
                patch("specpilot.cloud.assert_listener_owned", return_value={"verified": True, "fixture": True}, create=True), \
                patch("specpilot.cloud.launch_engine", side_effect=self.fake_launch(
                    seen=seen, change_info=change_info, capture_case=capture_case,
                    incomplete=incomplete, forced_shutdown=forced_shutdown)):
            result = run_job(job, str(destination), startup_timeout_s=2, request_timeout_s=2)
        self.assert_index(destination)
        self.assertEqual(read_json(destination / "result.json"), result)
        self.assertFalse(result["gpu_model_execution_verified"])
        self.assertFalse(result["performance_speedup_measured"])
        return result, destination, seen

    def test_job_moves_with_all_hashed_config_dependencies(self):
        job_path = self.prepare(mode="adaptive", bridge=True)
        original = load_job(job_path)
        destination = self.root / "moved-with-spaces"
        shutil.copytree(job_path.parent, destination)
        shutil.rmtree(job_path.parent)
        loaded = load_job(destination)
        self.assertEqual(loaded["manifest"]["inputs"], original["manifest"]["inputs"])
        self.assertEqual(loaded["config"]["adaptive_config"], str(destination / "adaptive.json"))
        self.assertEqual(loaded["bridge"]["output_dir"], str(destination / "capture"))
        self.assertTrue(loaded["bridge"]["start_paused"])

    def test_external_trace_bytes_are_preserved_for_correctness_hashes(self):
        source = self.root / "source-trace.jsonl"
        payload = (b'{ "request_id": "one", "arrival_s": 0, "prompt": "fixture", '
                   b'"max_tokens": 4, "temperature": 0, "split": "smoke", "metadata": {"source":"fixture"} }\n')
        source.write_bytes(payload)
        job = self.prepare(trace_path=str(source))
        self.assertEqual((job.parent / "trace.jsonl").read_bytes(), payload)
        self.assertEqual(load_job(job)["manifest"]["inputs"]["trace.jsonl"], hashlib.sha256(payload).hexdigest())

    def test_hash_tamper_is_rejected_before_output_or_launch(self):
        job = self.prepare()
        (job.parent / "adaptive.json").write_text("{}\n")
        destination = self.root / "tampered-run"
        with patch("specpilot.cloud.launch_engine") as launch:
            with self.assertRaisesRegex(ValueError, "SHA256"):
                run_job(job, str(destination))
            launch.assert_not_called()
        self.assertFalse(destination.exists())

    def test_rehashed_external_config_dependencies_are_still_rejected(self):
        job = self.prepare()
        self.update_input(job, "engine.json", lambda value: value.update(adaptive_config=str(ROOT / "configs/adaptive_5090.json")))
        with self.assertRaisesRegex(ValueError, "hashed local"):
            load_job(job)
        job = self.prepare(mode="adaptive", bridge=True)
        self.update_input(job, "bridge.json", lambda value: value.update(output_dir="../outside"))
        with self.assertRaisesRegex(ValueError, "hashed local"):
            load_job(job)

    def test_symlinked_hashed_input_is_rejected_even_if_bytes_match(self):
        job = self.prepare()
        source = job.parent / "trace.jsonl"
        external = self.root / "outside.jsonl"
        external.write_bytes(source.read_bytes())
        source.unlink()
        source.symlink_to(external)
        with self.assertRaisesRegex(ValueError, "file type"):
            load_job(job)

    def test_previous_job_and_run_evidence_are_not_overwritten(self):
        job = self.prepare()
        original = job.read_bytes()
        with self.assertRaises(FileExistsError):
            prepare_job(str(PROFILE), str(job.parent), mode="target")
        self.assertEqual(job.read_bytes(), original)
        destination = self.root / "old-run"
        destination.mkdir()
        prior = destination / "result.json"
        prior.write_text("prior evidence")
        with patch("specpilot.cloud.preflight_job") as preflight, patch("specpilot.cloud.launch_engine") as launch:
            with self.assertRaises(FileExistsError):
                run_job(job, str(destination))
            preflight.assert_not_called()
            launch.assert_not_called()
        self.assertEqual(prior.read_text(), "prior evidence")

    def test_real_preflight_without_visible_cuda_blocks_and_retains_evidence(self):
        job, destination = self.prepare(), self.root / "cpu-blocked"
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}), patch("specpilot.cloud.launch_engine") as launch:
            result = run_job(job, str(destination))
            launch.assert_not_called()
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(result["engine_process_started"])
        self.assertFalse(result["passed"])
        self.assertFalse(result["gpu_model_execution_verified"])
        self.assertFalse(read_json(destination / "preflight.json")["ready"])
        self.assertEqual(read_json(destination / "result.json"), result)
        self.assert_index(destination)

    def test_busy_port_sends_no_requests_and_never_launches(self):
        seen = []
        with _server(0, {}, seen=seen) as server:
            job = self.prepare(port=server.server_address[1])
            destination = self.root / "busy-port"
            with patch("specpilot.cloud.preflight_job", return_value={"ready": True, "fixture": True}), \
                    patch("specpilot.cloud.launch_engine") as launch:
                result = run_job(job, str(destination))
                launch.assert_not_called()
            self.assertEqual(seen, [])
        self.assertEqual(result["status"], "failed")
        self.assertIn("port", result["error"])
        self.assert_index(destination)

    def test_wrong_existing_server_identity_is_rejected_before_inference(self):
        def different_model(value, count):
            value["model_path"] = "unrelated/model"
        result, _, seen = self.run_fixture(change_info=different_model)
        self.assertEqual(result["status"], "failed")
        self.assertIn("model identity", result["error"])
        self.assertFalse(any(method == "POST" for method, _, _ in seen))

    def test_successful_http_smoke_does_not_override_version_or_mode_mismatch(self):
        for field, mismatch in (("version", "0.5.21"), ("speculative_algorithm", "EAGLE3")):
            def change(value, count, field=field, mismatch=mismatch):
                if count >= 2:
                    value[field] = mismatch
            with self.subTest(field=field):
                result, destination, seen = self.run_fixture(change_info=change)
                self.assertTrue(read_json(destination / "smoke.json")["ok"])
                self.assertEqual(result["status"], "failed")
                self.assertFalse(result["owned_process_http_smoke_passed"])
                posts = [body for method, _, body in seen if method == "POST"]
                self.assertEqual(len(posts), 1)
                self.assertFalse(posts[0]["stream"])

    def test_real_http_smoke_streaming_report_and_evidence_finish_without_gpu_claim(self):
        result, destination, seen = self.run_fixture()
        self.assertEqual(result["status"], "passed", result["error"])
        self.assertTrue(result["passed"])
        self.assertTrue(result["owned_process_http_smoke_passed"])
        self.assertEqual(read_json(destination / "requests/summary.json")["complete"], 1)
        self.assertTrue((destination / "report.html").is_file())
        self.assertEqual(sum(method == "POST" for method, _, _ in seen), 2)

    def test_actual_owned_cpu_http_process_through_actual_launcher(self):
        """Only GPU/API prerequisite probes and SGLang argv are substituted."""
        job = self.prepare(port=self.available_port())
        destination = self.root / "actual-process-run"
        config = load_job(job)["config"]
        info = {"version": config["sglang_version"], "model_path": config["model_path"],
                "served_model_name": config["served_model_name"], "speculative_algorithm": None}
        code = '''
import json, signal, sys, threading
from http.server import ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tests.test_cloud import _CloudHTTPFixture
server = ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), _CloudHTTPFixture)
server.daemon_threads = True
server.info = json.loads(sys.argv[3])
server.seen = []
server.change_info = None
server.on_stream = None
server.incomplete = False
def stop(signum, frame):
    threading.Thread(target=server.shutdown, daemon=True).start()
signal.signal(signal.SIGTERM, stop)
print("CPU HTTP fixture ready; no SGLang or GPU execution", flush=True)
try:
    server.serve_forever(poll_interval=0.01)
finally:
    server.server_close()
    Path(sys.argv[4]).write_text("CPU fixture closed after SIGTERM\\n")
'''
        arguments = [sys.executable, "-c", code, str(ROOT), str(config["port"]),
                     json.dumps(info), str(destination / "fixture_shutdown.txt")]
        probe = subprocess.CompletedProcess([], 0, json.dumps({
            "installed": True, "version_matches_reference": True,
            "launch_graph_fields_match": True, "version": config["sglang_version"],
            "reference_version": config["sglang_version"], "fixture": True,
        }), "")
        with patch("specpilot.cloud.preflight_job", return_value={"ready": True, "fixture": True}), \
                patch("specpilot.launcher.subprocess.run", return_value=probe), \
                patch("specpilot.launcher.build_launch_command", return_value=arguments):
            result = run_job(job, str(destination), startup_timeout_s=5, request_timeout_s=3)
        self.assertEqual(result["status"], "passed", result["error"])
        self.assertTrue(result["owned_process_http_smoke_passed"])
        self.assertFalse(result["gpu_model_execution_verified"])
        self.assertFalse(result["performance_speedup_measured"])
        launch = read_json(destination / "launch/launch.json")
        self.assertTrue(launch["supervisor_completed"])
        self.assertTrue(launch["log_relay_complete"])
        self.assertEqual(launch["shutdown"]["method"], "parent_sigterm")
        self.assertFalse(launch["shutdown"]["forced_group_kill"])
        self.assertEqual(launch["engine_exit_code"], 0)
        self.assertEqual(read_json(destination / "requests/summary.json")["complete"], 1)
        self.assertTrue((destination / "report.html").is_file())
        self.assertTrue((destination / "fixture_shutdown.txt").is_file())
        self.assert_index(destination)

    def test_incomplete_requests_and_forced_shutdown_cannot_pass(self):
        for options in ({"incomplete": True}, {"forced_shutdown": True}):
            with self.subTest(options=options):
                result, _, _ = self.run_fixture(**options)
                self.assertEqual(result["status"], "failed")
                self.assertFalse(result["passed"])

    def test_bridge_start_marker_then_closed_audit_gate(self):
        result, destination, _ = self.run_fixture(bridge=True)
        self.assertEqual(result["status"], "passed", result["error"])
        self.assertFalse(read_json(destination / "capture_start.json")["worker_acknowledged"])
        audit_stage = next(stage for stage in result["stages"] if stage["name"] == "capture_audit")
        self.assertTrue(audit_stage["worker_acknowledged"])
        self.assertTrue(audit_stage["passed"])
        self.assertEqual(audit_stage["complete_rows"], 1)
        self.assertEqual(read_json(destination / "capture/observer.json")["status"], "closed")

    def test_capture_without_acknowledgment_or_synchronized_rows_is_rejected(self):
        for case in ("no_ack", "zero_rows", "missing"):
            with self.subTest(case=case):
                result, _, _ = self.run_fixture(bridge=True, capture_case=case)
                self.assertEqual(result["status"], "failed")
                self.assertFalse(result["passed"])

    def test_other_run_acknowledgment_mismatched_config_and_dummy_rows_are_rejected(self):
        for case in ("wrong_ack", "wrong_provenance", "dummy"):
            with self.subTest(case=case):
                result, _, _ = self.run_fixture(bridge=True, capture_case=case)
                self.assertEqual(result["status"], "failed")
                self.assertFalse(result["passed"])

    def test_readiness_timeout_is_bounded_and_exit_does_not_send_requests(self):
        config = load_engine_config(PROFILE)
        process = Mock(returncode=None)
        process.poll.return_value = None
        with patch("specpilot.cloud.server_info", side_effect=URLError("CPU fixture unavailable")):
            started = time.monotonic()
            with self.assertRaisesRegex(TimeoutError, "startup exceeded"):
                _wait_ready(process, "http://127.0.0.1:30000", config, "target", None, 0.02)
            self.assertLess(time.monotonic() - started, 1)
        process.poll.return_value, process.returncode = 7, 7
        with patch("specpilot.cloud.server_info") as query:
            with self.assertRaisesRegex(RuntimeError, "code 7"):
                _wait_ready(process, "http://127.0.0.1:30000", config, "target", None, 1)
            query.assert_not_called()


if __name__ == "__main__":
    unittest.main()
