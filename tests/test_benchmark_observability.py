"""Actual client lifecycle checks, including faults the HTTP peer can cause."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

from specpilot.benchmark import run_benchmark
from specpilot.observability import ObservationError, RequestJournal, replay_observations
from specpilot.trace import write_trace
from tests.test_benchmark import FixtureHandler


class _Handler(FixtureHandler):
    def do_POST(self):
        if self.path.startswith("/batch/"):
            self.rfile.read(int(self.headers["Content-Length"]))
            content = 'data: {"choices":[{"index":0,"text":"x","finish_reason":null}]}\n\n'
            finish = 'data: {"choices":[{"index":0,"text":"","finish_reason":"stop"}]}\n\n'
            body = (content * 10 + finish + 'data: [DONE]\n\n').encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        if not self.path.startswith("/trickle/"):
            return super().do_POST()
        self.rfile.read(int(self.headers["Content-Length"]))
        self.close_connection = True
        try:
            self.wfile.write(b"HTTP/1.1 200 OK\r\nX-Slow-Header: ")
            self.wfile.flush()
            # Each read would finish within a socket timeout. A total-deadline
            # watchdog must still stop this unfinished header block.
            for _ in range(100):
                self.wfile.write(b"x")
                self.wfile.flush()
                time.sleep(.02)
            self.wfile.write(b"\r\nContent-Type: text/event-stream\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


class BenchmarkObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.server.daemon_threads = True
        cls.server.seen, cls.server.seen_lock = [], threading.Lock()
        cls.server.content_sent, cls.server.release_stream = threading.Event(), threading.Event()
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.release_stream.set()
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def plan(self, modes, *, arrival=0):
        path = self.root / "trace.jsonl"
        write_trace(path, [{"request_id": f"private-logical-request-{index}", "arrival_s": arrival,
                            "prompt": mode, "max_tokens": 32, "temperature": 0,
                            "split": "test", "metadata": {"source": "fixture"}}
                           for index, mode in enumerate(modes)])
        return path

    def run_modes(self, modes, **kwargs):
        report = run_benchmark(self.plan(modes), self.url, "cpu-fixture", self.root / "run", **kwargs)
        rows = [json.loads(line) for line in (self.root / "run/requests.jsonl").read_text().splitlines()]
        replay = replay_observations(self.root / "run/observations")
        return report, rows, replay

    def test_existing_measurements_match_independent_event_replay(self):
        report, rows, replay = self.run_modes(["multiline"])
        self.assertTrue(replay["passed"])
        row, request = rows[0], replay["requests"][0]
        self.assertEqual(row["observation_request_id"], request["request_id"])
        self.assertEqual(row["observation_attempt_id"], request["attempts"][0]["attempt_id"])
        self.assertEqual(request["outcome"], "completed")
        self.assertEqual(request["content_event_count"], 2)
        self.assertEqual(request["completion_tokens"], 7)
        for old, new in (("server_ttft_s", "http_first_content_s"), ("server_e2e_s", "http_e2e_s"),
                         ("ttft_s", "planned_first_content_s"), ("e2e_s", "planned_e2e_s"),
                         ("client_queue_s", "client_queue_s"), ("final_stall_s", "final_stream_stall_s")):
            self.assertAlmostEqual(row[old], request[new], places=8)
        self.assertTrue(report["observations"]["capture_complete"])
        self.assertFalse(replay["gpu_execution_verified"])
        self.assertFalse(replay["round_linkage_available"])
        self.assertFalse(replay["eligible_for_training"])
        self.assertEqual(replay["known_completion_tokens"], 7)

    def test_partial_timeout_preserves_observations_without_claiming_tokens(self):
        _, rows, replay = self.run_modes(["timeout"], timeout_s=.10)
        self.assertTrue(replay["capture_complete"])
        request = replay["requests"][0]
        self.assertEqual(rows[0]["status"], "timeout")
        self.assertEqual(request["outcome"], "timeout")
        self.assertEqual(request["content_event_count"], 1)
        self.assertIsNotNone(request["http_first_content_s"])
        self.assertIsNotNone(request["final_stream_stall_s"])
        self.assertIsNone(request["completion_tokens"])
        self.assertIsNone(request["max_content_gap_s"])
        self.assertIsNone(replay["output_tokens_per_s"])
        self.assertEqual(replay["latencies_completed_s"]["http_first_content_s"]["count"], 0)

    def test_expired_queue_has_no_attempt_or_second_http_request(self):
        with self.server.seen_lock:
            seen_before = len(self.server.seen)
        _, rows, replay = self.run_modes(["timeout", "no_usage"], max_workers=1, timeout_s=.10)
        self.assertTrue(replay["passed"])
        request = next(r for r in replay["requests"] if r["request_id"] == rows[1]["observation_request_id"])
        self.assertEqual(request["outcome"], "client_queue_timeout")
        self.assertEqual(request["attempts"], [])
        self.assertIsNone(rows[1]["observation_attempt_id"])
        self.assertEqual(replay["counts"]["requests_registered"], 2)
        self.assertEqual(replay["counts"]["attempts_started"], 1)
        with self.server.seen_lock:
            self.assertEqual(len(self.server.seen), seen_before + 1)

    def test_same_prompt_has_distinct_local_request_and_attempt_identities(self):
        _, rows, replay = self.run_modes(["no_usage", "no_usage"])
        self.assertEqual(len({r["observation_request_id"] for r in rows}), 2)
        self.assertEqual(len({r["observation_attempt_id"] for r in rows}), 2)
        self.assertEqual(replay["counts"]["requests_completed"], 2)
        self.assertIsNone(replay["output_tokens_per_s"])
        self.assertEqual(replay["token_count_coverage"], 0)
        raw = (self.root / "run/observations/events.jsonl").read_text()
        self.assertNotIn("private-logical-request", raw)
        self.assertNotIn("many words in one burst", raw)
        self.assertNotIn("no_usage", raw)

    def test_slow_response_headers_respect_one_total_deadline(self):
        start = time.monotonic()
        report = run_benchmark(self.plan(["unused"]), self.url + "/trickle", "cpu-fixture",
                               self.root / "run", timeout_s=.15)
        elapsed = time.monotonic() - start
        replay = replay_observations(self.root / "run/observations")
        self.assertLess(elapsed, 1.2, "trickled headers restarted the deadline")
        self.assertEqual(report["complete"], 0)
        self.assertTrue(replay["passed"])
        self.assertEqual(replay["requests"][0]["outcome"], "timeout")
        self.assertIsNone(replay["requests"][0]["http_first_content_s"])
        self.assertIsNone(replay["requests"][0]["attempts"][0]["http_status"])

    def test_recorder_budget_failure_cannot_produce_a_finished_benchmark(self):
        def bounded(*args, **kwargs):
            return RequestJournal(*args, **kwargs, max_events=3)
        with mock.patch("specpilot.benchmark.RequestJournal", side_effect=bounded):
            with self.assertRaises(ObservationError):
                self.run_modes(["no_usage"])
        metadata = json.loads((self.root / "run/metadata.json").read_text())
        self.assertEqual(metadata["status"], "failed")
        replay = replay_observations(self.root / "run/observations")
        self.assertFalse(replay["passed"])
        self.assertFalse(replay["capture_complete"])
        self.assertFalse((self.root / "run/summary.json").exists())

    def test_content_log_persistence_failure_is_not_an_http_result(self):
        original_open = Path.open

        class FailingWriter:
            def __init__(self, stream, fail_operation):
                self.stream, self.fail_operation = stream, fail_operation

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return self.stream.__exit__(*args)

            def write(self, data):
                if self.fail_operation == "write":
                    raise OSError("fixture content storage failure")
                return self.stream.write(data)

            def flush(self):
                if self.fail_operation == "flush":
                    raise OSError("fixture content storage failure")
                return self.stream.flush()

        for operation in ("write", "flush"):
            with self.subTest(operation=operation):
                output = self.root / operation

                def fault_open(path, mode="r", *args, **kwargs):
                    stream = original_open(path, mode, *args, **kwargs)
                    if path == output / "content_events.jsonl" and mode == "x":
                        return FailingWriter(stream, operation)
                    return stream

                with mock.patch.object(Path, "open", fault_open):
                    with self.assertRaisesRegex(ObservationError, "content persistence failed"):
                        run_benchmark(self.plan(["no_usage"]), self.url, "cpu-fixture", output)
                self.assertEqual(json.loads((output / "metadata.json").read_text())["status"], "failed")
                replay = replay_observations(output / "observations")
                self.assertFalse(replay["passed"])
                self.assertFalse(replay["capture_complete"])
                self.assertEqual(replay["counts"]["content_events"], 1)
                self.assertEqual(replay["counts"]["requests_finished"], 0)
                self.assertEqual((output / "requests.jsonl").read_text(), "")
                self.assertFalse((output / "summary.json").exists())

    def test_buffered_frames_check_deadline_after_a_slow_content_sink(self):
        original_emit = RequestJournal.emit

        def slow_content(journal, kind, *args, **kwargs):
            result = original_emit(journal, kind, *args, **kwargs)
            if kind == "content_observed":
                # This first synchronous write cannot be preempted. Later
                # already-buffered frames must not be consumed after its delay.
                time.sleep(1.1)
            return result

        with mock.patch.object(RequestJournal, "emit", slow_content):
            run_benchmark(self.plan(["unused"]), self.url + "/batch", "cpu-fixture",
                          self.root / "run", timeout_s=1)
        replay = replay_observations(self.root / "run/observations")
        self.assertTrue(replay["passed"])
        self.assertEqual(replay["requests"][0]["outcome"], "timeout")
        self.assertEqual(replay["counts"]["content_events"], 1)
        self.assertEqual(len((self.root / "run/content_events.jsonl").read_text().splitlines()), 1)
        self.assertIsNone(replay["output_tokens_per_s"])

    def test_interruption_preserves_unsent_offers_as_incomplete(self):
        plan = self.plan(["no_usage"], arrival=1)
        with mock.patch("specpilot.benchmark.time.sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                run_benchmark(plan, self.url, "cpu-fixture", self.root / "run")
        replay = replay_observations(self.root / "run/observations")
        self.assertFalse(replay["passed"])
        self.assertEqual(replay["counts"]["requests_registered"], 1)
        self.assertEqual(replay["counts"]["requests_incomplete"], 1)
        self.assertEqual(replay["counts"]["attempts_started"], 0)
        self.assertIsNone(replay["requests"][0]["planned_e2e_s"])
        self.assertEqual(json.loads((self.root / "run/metadata.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
