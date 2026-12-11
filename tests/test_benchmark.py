"""Real local HTTP tests. These fixtures do not execute a model or a GPU."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from specpilot.benchmark import run_benchmark
from specpilot.trace import write_trace


class FixtureHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.server.seen_lock:
            self.server.seen.append({"body": body, "path": self.path,
                                     "time": time.monotonic(), "auth": self.headers.get("Authorization")})
        mode = body["prompt"]
        if mode == "http_error":
            # A server/proxy can reflect Authorization in its error response.
            payload = (self.headers.get("Authorization", "") + " private body").encode()
            self.send_response(503)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def send(data: str | bytes, *, fragment: bool = False):
            encoded = data.encode("utf-8") if isinstance(data, str) else data
            if fragment:
                for index in range(0, len(encoded), 2):
                    self.wfile.write(encoded[index:index + 2])
                    self.wfile.flush()
            else:
                self.wfile.write(encoded)
                self.wfile.flush()

        def event(text=None, finish=None):
            send("data: " + json.dumps({"choices": [{"index": 0, "text": text,
                    "finish_reason": finish}]}, ensure_ascii=False) + "\n\n")

        try:
            if mode == "invalid_json":
                send("data: {bad json}\n\n")
                return
            if mode == "stream_error":
                send("event: error\ndata: " + json.dumps({"error": {"message": self.headers.get("Authorization")}}) + "\n\n")
                return
            if mode == "slow_first":
                time.sleep(0.12)
            if mode == "multiline":
                send(b"\xef\xbb\xbf: heartbeat\r\n\r\n", fragment=True)
                send('event: message\r\ndata: {"choices": [\r\ndata: {"index": 0, "text": "甲乙丙", "finish_reason": null}]}\r\n\r\n', fragment=True)
                time.sleep(0.035)
                event("丁戊")
            else:
                event("many words in one burst")
            if mode == "blocked_after_content":
                self.server.content_sent.set()
                self.server.release_stream.wait(timeout=3)
            if mode == "timeout":
                time.sleep(0.20)
                return
            if mode == "heartbeat_timeout":
                for _ in range(30):
                    send(": heartbeat\n\n")
                    time.sleep(0.012)
                return
            if mode == "unfinished":
                event("", "stop")
                return
            if mode == "unframed_done":
                event("", "stop")
                send("data: [DONE]")
                return
            if mode == "done_without_finish":
                send("data: [DONE]\n\n")
                return
            event("", "length" if mode == "length_finish" else "stop")
            if mode == "multiline":
                time.sleep(0.025)
            if mode != "no_usage":
                send('data: {"choices": [], "usage": {"completion_tokens": 7}}\n\n')
            send("data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


class HTTPBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        cls.server.daemon_threads = True
        cls.server.seen, cls.server.seen_lock = [], threading.Lock()
        cls.server.content_sent, cls.server.release_stream = threading.Event(), threading.Event()
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def run_modes(self, modes, arrivals=None, **kwargs):
        trace = self.root / "trace.jsonl"
        write_trace(trace, [{"request_id": f"r{index}", "arrival_s": (arrivals or [0.0] * len(modes))[index],
                            "prompt": mode, "max_tokens": 32, "temperature": 0,
                            "split": "test", "metadata": {"source": "fixture"}}
                           for index, mode in enumerate(modes)])
        report = run_benchmark(trace, self.url, "local-fixture-no-gpu", self.root / "run", **kwargs)
        rows = [json.loads(line) for line in (self.root / "run/requests.jsonl").read_text().splitlines()]
        return report, {row["request_id"]: row for row in rows}

    def test_split_utf8_multiline_heartbeat_burst_usage_after_finish(self):
        report, rows = self.run_modes(["multiline"], slo_gap_s=0.1)
        row = rows["r0"]
        self.assertTrue(row["complete"])
        self.assertTrue(row["done_received"])
        self.assertEqual(row["finish_reason"], "stop")
        self.assertEqual(row["completion_tokens"], 7)
        self.assertEqual(row["content_event_count"], 2)
        self.assertGreater(row["max_content_gap_s"], 0.02)
        self.assertGreater(row["final_stall_s"], 0.015)
        events = [json.loads(line) for line in (self.root / "run/content_events.jsonl").read_text().splitlines()]
        self.assertEqual([event["text"] for event in events], ["甲乙丙", "丁戊"])
        self.assertTrue(all(event["token_count"] is None for event in events))
        self.assertTrue(all(event["workload_source"] == "fixture" for event in events))
        self.assertFalse(report["gpu_verified"])
        self.assertTrue(report["fixture_workload"])
        self.assertEqual(report["token_count_coverage"], 1)
        self.assertAlmostEqual(report["output_tokens_per_s"], 7 / report["duration_s"])
        self.assertEqual(report["trace_sha256"], hashlib.sha256((self.root / "trace.jsonl").read_bytes()).hexdigest())
        with self.server.seen_lock:
            received = self.server.seen[-1]
        self.assertEqual(received["path"], "/v1/completions")
        self.assertEqual(received["body"]["stream_options"], {"include_usage": True})

    def test_missing_usage_keeps_success_and_tokens_unavailable(self):
        report, rows = self.run_modes(["no_usage"])
        self.assertTrue(rows["r0"]["complete"])
        self.assertIsNone(rows["r0"]["completion_tokens"])
        self.assertEqual(report["complete"], 1)
        self.assertEqual(report["token_count_coverage"], 0)
        self.assertIsNone(report["output_tokens_per_s"])

    def test_failures_and_incomplete_streams_stay_in_offered(self):
        report, rows = self.run_modes(["http_error", "unfinished", "unframed_done", "done_without_finish", "invalid_json", "stream_error", "length_finish"])
        self.assertEqual(report["offered"], 7)
        self.assertEqual(report["complete"], 1)
        self.assertEqual(report["error"], 6)
        self.assertEqual(rows["r0"]["status"], "http_error")
        self.assertEqual(rows["r0"]["http_status"], 503)
        for key in ("r1", "r2", "r3"):
            self.assertEqual(rows[key]["status"], "incomplete_stream")
        self.assertEqual(rows["r4"]["status"], "protocol_error")
        self.assertEqual(rows["r5"]["status"], "protocol_error")
        self.assertEqual(rows["r6"]["finish_reason"], "length")
        self.assertLessEqual(report["slo_attainment_offered"], 1 / 7)

    def test_timeout_includes_partial_content_and_final_stall(self):
        report, rows = self.run_modes(["timeout"], timeout_s=0.075)
        row = rows["r0"]
        self.assertEqual(row["status"], "timeout")
        self.assertEqual(row["content_event_count"], 1)
        self.assertIsNotNone(row["ttft_s"])
        self.assertGreater(row["final_stall_s"], 0.04)
        self.assertEqual(report["good_requests"], 0)

    def test_heartbeats_do_not_extend_total_deadline(self):
        start = time.monotonic()
        _, rows = self.run_modes(["heartbeat_timeout"], timeout_s=0.07)
        self.assertEqual(rows["r0"]["status"], "timeout")
        self.assertLess(time.monotonic() - start, 0.25)

    def test_open_loop_arrivals_are_preserved_when_worker_is_busy(self):
        report, rows = self.run_modes(["slow_first", "no_usage"], arrivals=[0, 0.02], max_workers=1)
        first, second = rows["r0"], rows["r1"]
        self.assertEqual(second["planned_arrival_s"], 0.02)
        self.assertLess(second["queued_at_s"], first["end_s"])
        self.assertGreater(second["client_lag_s"], 0.06)
        self.assertGreater(second["ttft_s"], second["server_ttft_s"] + 0.06)
        self.assertEqual(report["offered"], 2)
        self.assertEqual(report["complete"], 2)

    def test_completed_outcome_is_visible_before_later_arrival(self):
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self.run_modes, ["no_usage", "no_usage"], arrivals=[0.0, 1.2])
            path = self.root / "run/requests.jsonl"
            deadline = time.monotonic() + 0.9
            text = ""
            while time.monotonic() < deadline:
                if path.exists():
                    text = path.read_text()
                    if text.endswith("\n"):
                        break
                time.sleep(0.005)
            self.assertTrue(text.endswith("\n"), "completed request was buffered until later arrivals")
            self.assertFalse(future.done())
            self.assertEqual(json.loads(text)["request_id"], "r0")
            metadata = json.loads((self.root / "run/metadata.json").read_text())
            self.assertEqual(metadata["status"], "running")
            self.assertEqual(metadata["offered"], 2)
            report, _ = future.result(timeout=4)
            self.assertEqual(report["observed_outcomes"], 2)

    def test_content_event_is_flushed_while_stream_is_still_open(self):
        self.server.content_sent.clear()
        self.server.release_stream.clear()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self.run_modes, ["blocked_after_content"], timeout_s=5)
            try:
                self.assertTrue(self.server.content_sent.wait(timeout=1))
                events_path = self.root / "run/content_events.jsonl"
                deadline = time.monotonic() + 0.6
                text = ""
                while time.monotonic() < deadline:
                    if events_path.exists():
                        text = events_path.read_text()
                        if text.endswith("\n"):
                            break
                    time.sleep(0.005)
                self.assertTrue(text.endswith("\n"), "content event was buffered until stream completion")
                self.assertEqual(json.loads(text)["event_index"], 0)
                self.assertFalse(future.done())
                self.assertEqual((self.root / "run/requests.jsonl").read_text(), "")
            finally:
                self.server.release_stream.set()
            report, _ = future.result(timeout=4)
            self.assertEqual(report["complete"], 1)

    def test_queue_timeout_is_logged_without_sending(self):
        _, rows = self.run_modes(["timeout", "no_usage"], max_workers=1, timeout_s=0.055)
        self.assertEqual(rows["r1"]["status"], "client_queue_timeout")
        self.assertIsNone(rows["r1"]["send_s"])
        self.assertFalse(rows["r1"]["complete"])

    def test_api_key_and_error_response_body_not_saved(self):
        api_key = "test-fixture-secret-92a632"
        self.run_modes(["http_error", "stream_error"], api_key=api_key)
        for path in (self.root / "run").rglob("*"):
            if not path.is_file():
                continue
            text = path.read_text()
            self.assertNotIn(api_key, text)
            self.assertNotIn("private body", text)

    def test_invalid_url_credentials_and_existing_output_are_rejected(self):
        self.run_modes(["no_usage"])
        trace = self.root / "trace.jsonl"
        with self.assertRaises(ValueError):
            run_benchmark(trace, "http://name:password@example.com", "model", self.root / "bad")
        with self.assertRaises(FileExistsError):
            run_benchmark(trace, self.url, "model", self.root / "run")


if __name__ == "__main__":
    unittest.main()
