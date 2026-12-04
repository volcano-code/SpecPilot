"""Real localhost protocol fixtures; these tests never execute a model or GPU."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from specpilot import phase1_http
from specpilot.observability import RequestJournal, replay_observations
from specpilot.phase1_http import ObservationRecordingError, Phase1HTTPError, health, request_json, stream_chat


def chunk(content=None, finish=None, **overrides):
    value = {"id": "chatcmpl-fixture", "object": "chat.completion.chunk",
             "model": "fixture-no-gpu", "choices": [{"index": 0,
             "delta": {"role": None, "content": content, "reasoning_content": None},
             "finish_reason": finish}]}
    value.update(overrides)
    return value


class FixtureHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, data, fragment=False):
        data = data.encode("utf-8") if isinstance(data, str) else data
        if fragment:
            for octet in data:
                self.wfile.write(bytes([octet]))
                self.wfile.flush()
        else:
            self.wfile.write(data)
            self.wfile.flush()

    def do_GET(self):
        mode = urlsplit(self.path).query
        try:
            if mode == "slow_header":
                self._send(b"HTTP/1.1 200 OK\r\nX-Slow: ")
                for _ in range(80):
                    self._send(b"a")
                    time.sleep(0.015)
                self._send(b"\r\nContent-Length: 2\r\n\r\n{}")
                return
            if mode == "redirect":
                self.send_response(302)
                self.send_header("Location", "/redirect-target")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path == "/redirect-target":
                self.server.redirect_followed = True
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Connection", "close")
            if mode == "truncated_length":
                self.send_header("Content-Length", "2000")
            self.end_headers()
            self.close_connection = True
            if self.path.startswith("/health"):
                self._send(self.server.health_body)
            elif mode == "slow_body":
                self._send('{"slow":"')
                for _ in range(80):
                    self._send("a")
                    time.sleep(0.015)
                self._send('"}')
            else:
                bodies = {"duplicate": b'{"version":"a","version":"b"}',
                          "nan": b'{"value":NaN}', "overflow": b'{"x":[1e999]}',
                          "array": b'[]', "bad_utf8": b'{"x":"\xff"}',
                          "large": b'{"x":"' + b'a' * 2048 + b'"}'}
                self._send(bodies.get(mode, b'{"version":"fixture"}'))
        except (OSError, ValueError):
            pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        mode = payload["messages"][0]["content"]
        self.server.last_payload = payload
        try:
            self.send_response(503 if mode == "http_error" else 200)
            self.send_header("Content-Type", "application/json" if mode == "bad_content_type" else "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            if mode == "http_error":
                self._send("secret-fixture-token")
                return

            def event(value, fragment=False):
                self._send("data: " + json.dumps(value, ensure_ascii=False) + ("\r\r" if mode in ("cr_only", "cr_idle_after_done") else "\n\n"), fragment)

            if mode == "error":
                self._send('event: error\ndata: {"error":"secret-fixture-token"}\n\n')
                return
            if mode == "json_error":
                self._send('data: {"error":{"message":"secret-fixture-token"}}\n\n')
                return
            if mode == "bad_json":
                self._send('data: {oops-secret-fixture-token}\n\n')
                return
            if mode == "duplicate_json":
                self._send('data: {"id":"a","id":"b"}\n\n')
                return
            if mode == "oversize_line":
                self._send("data: " + "a" * 2048 + "\n\n")
                return
            if mode == "bad_utf8":
                self._send(b'data: {"x":"\xff"}\n\n')
                return
            if mode == "heartbeat":
                for _ in range(80):
                    self._send(": heartbeat\n\n")
                    time.sleep(0.015)
                return
            if mode == "role_heartbeat":
                role = chunk("")
                role["choices"][0]["delta"]["role"] = "assistant"
                event(role)
                self._send(": heartbeat\n\n")
                return
            if mode == "partial_error":
                event(chunk("private-response-fragment"))
                self._send('event: error\ndata: {"error":"secret-fixture-token"}\n\n')
                return
            if mode == "empty":
                event(chunk(" ", "stop"))
            elif mode == "wrong_model":
                event(chunk("OK", model="wrong-model"))
            elif mode == "wrong_index":
                bad = chunk("OK"); bad["choices"][0]["index"] = 1
                event(bad)
            elif mode == "tool_call":
                bad = chunk(); bad["choices"][0]["delta"] = {"tool_calls": [{"id": "x"}]}
                event(bad)
            elif mode == "fragmented":
                self._send(b"\xef\xbb\xbf: heartbeat\r\n\r\n", True)
                raw = json.dumps(chunk("甲乙"), ensure_ascii=False)
                # Multi-line data remains one JSON value; split UTF-8 bytes too.
                self._send("data: " + raw[:1] + "\r\ndata: " + raw[1:] + "\r\n\r\n", True)
                event(chunk("丙"), True)
            else:
                event(chunk("OK"))
            if mode == "changed_id":
                event(chunk("!", id="different-id"))
            if mode not in ("no_finish", "empty"):
                event(chunk(finish="length" if mode == "length" else "content_filter" if mode == "bad_finish" else "stop"))
            if mode == "after_finish":
                event(chunk("unexpected"))
            if mode in ("usage", "bad_usage", "zero_usage", "duplicate_usage"):
                tokens = 9 if mode == "bad_usage" else 0 if mode == "zero_usage" else 2
                value = chunk(choices=[], usage={"prompt_tokens": 3, "completion_tokens": tokens, "total_tokens": 3 + tokens})
                event(value)
                if mode == "duplicate_usage":
                    event(value)
            if mode == "unfinished":
                return
            if mode == "unframed_done":
                self._send("data: [DONE]")
                return
            self._send("data: [DONE]" + ("\r\r" if mode in ("cr_only", "cr_idle_after_done") else "\n\n"))
            if mode in ("idle_after_done", "cr_idle_after_done"):
                time.sleep(1)
        except (OSError, ValueError):
            pass


class Phase1HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        cls.server.daemon_threads = True
        cls.server.health_body = b""
        cls.server.redirect_followed = False
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def stream(self, mode, timeout_s=2, stream_options=None, journal=None):
        payload = {
            "model": "fixture-no-gpu", "messages": [{"role": "user", "content": mode}],
            "max_tokens": 8, "stream": True}
        if stream_options is not None:
            payload["stream_options"] = stream_options
        return stream_chat(self.url, timeout_s=timeout_s, payload=payload, journal=journal)

    def journal(self, **kwargs):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        result = RequestJournal(Path(temporary.name) / "observations", run_id="test-http", producer="fixture", **kwargs)
        self.addCleanup(result.close, completed=False)
        return result

    def events(self, journal):
        return [json.loads(line) for line in (journal.output_dir / "events.jsonl").read_text().splitlines()]

    def test_observations_replay_success_with_opaque_ids_and_client_only_scope(self):
        journal = self.journal()
        self.stream("usage", stream_options={"include_usage": True}, journal=journal)
        report = journal.close()
        self.assertTrue(report["passed"], report)
        self.assertEqual(report, replay_observations(journal.output_dir))
        self.assertEqual(report["counts"]["requests_registered"], 1)
        self.assertEqual(report["counts"]["attempts_started"], 1)
        request = report["requests"][0]
        attempt = request["attempts"][0]
        self.assertEqual(request["outcome"], "completed")
        self.assertEqual(attempt["completion_tokens"], 2)
        self.assertEqual(attempt["content_event_count"], 1)
        self.assertIsNone(request["planned_ns"])
        self.assertIsNone(request["queued_ns"])
        self.assertIsNone(request["client_queue_s"])
        self.assertIsNone(request["planned_first_content_s"])
        self.assertGreaterEqual(attempt["http_e2e_s"], attempt["http_first_content_s"])
        records = self.events(journal)
        self.assertEqual(records[0]["data"]["completion_rule"], "content_finish_usage_done")
        self.assertRegex(request["request_id"], r"^[a-f0-9]{32}$")
        self.assertRegex(attempt["attempt_id"], r"^[a-f0-9]{32}$")
        raw = json.dumps(records)
        for forbidden in ("chatcmpl-fixture", "fixture-no-gpu", "127.0.0.1", "messages", "OK"):
            self.assertNotIn(forbidden, raw)

    def test_partial_protocol_failure_retains_content_without_server_text(self):
        journal = self.journal()
        with self.assertRaises(Phase1HTTPError):
            self.stream("partial_error", journal=journal)
        report = journal.close()
        self.assertTrue(report["capture_complete"], report)
        self.assertEqual(report["counts"]["requests_failed"], 1)
        attempt = report["requests"][0]["attempts"][0]
        self.assertEqual(attempt["outcome"], "protocol_error")
        self.assertEqual(attempt["content_event_count"], 1)
        self.assertIsNotNone(attempt["http_first_content_s"])
        self.assertFalse(attempt["done_observed"])
        raw = json.dumps(self.events(journal))
        self.assertNotIn("secret-fixture-token", raw)
        self.assertNotIn("private-response-fragment", raw)

    def test_role_only_and_heartbeat_do_not_become_first_content(self):
        journal = self.journal()
        with self.assertRaisesRegex(Phase1HTTPError, r"before \[DONE\]"):
            self.stream("role_heartbeat", journal=journal)
        report = journal.close()
        attempt = report["requests"][0]["attempts"][0]
        self.assertTrue(report["capture_complete"], report)
        self.assertEqual(attempt["outcome"], "incomplete_stream")
        self.assertEqual(attempt["content_event_count"], 0)
        self.assertIsNone(attempt["first_content_ns"])
        self.assertIsNone(attempt["http_first_content_s"])
        self.assertIsNone(attempt["final_stream_stall_s"])

    def test_done_before_context_exit_timeout_does_not_emit_completed(self):
        journal = self.journal()
        original = phase1_http._response

        @contextmanager
        def late_timeout(*args, **kwargs):
            with original(*args, **kwargs) as response:
                yield response
                raise TimeoutError("simulated deadline at response-context exit")

        with patch("specpilot.phase1_http._response", late_timeout), self.assertRaises(TimeoutError):
            self.stream("normal", journal=journal)
        report = journal.close()
        attempt = report["requests"][0]["attempts"][0]
        self.assertTrue(attempt["done_observed"])
        self.assertEqual(attempt["finish_reason"], "stop")
        self.assertEqual(attempt["outcome"], "timeout")
        self.assertEqual(report["counts"]["requests_completed"], 0)
        self.assertTrue(report["capture_complete"], report)

    def test_missing_requested_usage_keeps_done_and_failed_terminal(self):
        journal = self.journal()
        with self.assertRaisesRegex(Phase1HTTPError, "requested usage"):
            self.stream("normal", stream_options={"include_usage": True}, journal=journal)
        report = journal.close()
        attempt = report["requests"][0]["attempts"][0]
        self.assertTrue(attempt["done_observed"])
        self.assertEqual(attempt["outcome"], "protocol_error")
        self.assertIsNone(attempt["completion_tokens"])
        self.assertTrue(report["capture_complete"], report)

    def test_http_error_headers_are_retained_before_failed_terminal(self):
        journal = self.journal()
        with self.assertRaisesRegex(Phase1HTTPError, "503"):
            self.stream("http_error", journal=journal)
        report = journal.close()
        attempt = report["requests"][0]["attempts"][0]
        self.assertEqual(attempt["http_status"], 503)
        self.assertEqual(attempt["outcome"], "http_error")
        self.assertTrue(report["capture_complete"], report)
        self.assertNotIn("secret-fixture-token", json.dumps(self.events(journal)))

    def test_sink_budget_failure_is_not_hidden_by_transport_or_terminal(self):
        journal = self.journal(max_events=4)
        with self.assertRaisesRegex(ObservationRecordingError, "Request observation recording failed"):
            self.stream("normal", journal=journal)
        report = journal.close(completed=False)
        self.assertFalse(report["passed"], report)
        self.assertFalse(report["capture_complete"])
        self.assertEqual(report["counts"]["content_events"], 1)
        self.assertEqual(report["counts"]["attempts_finished"], 0)
        self.assertEqual(report["counts"]["requests_finished"], 0)
        self.assertEqual(len(self.events(journal)), 4)

    def test_invalid_payload_does_not_record_an_attempt(self):
        journal = self.journal()
        with self.assertRaises(ValueError):
            stream_chat(self.url, timeout_s=1, payload={"stream": False}, journal=journal)
        report = journal.close()
        self.assertEqual(report["counts"]["attempts_started"], 0)
        self.assertEqual(report["counts"]["requests_registered"], 0)
        self.assertFalse(report["capture_complete"])

    def test_health_empty_and_plain_bodies_are_status_checks(self):
        for raw in (b"", b"OK", b"{}"):
            with self.subTest(raw=raw):
                self.server.health_body = raw
                self.assertEqual(health(self.url, timeout_s=1), {"http_status": 200, "response_bytes": len(raw)})

    def test_json_roundtrip_ignores_environment_proxy(self):
        with patch.dict("os.environ", {"HTTP_PROXY": "http://127.0.0.1:1", "http_proxy": "http://127.0.0.1:1", "NO_PROXY": "", "no_proxy": ""}):
            self.assertEqual(request_json(self.url, "/server_info", timeout_s=1), (200, {"version": "fixture"}))

    def test_json_rejects_duplicate_nonfinite_invalid_utf8_and_nonobjects(self):
        for mode in ("duplicate", "nan", "overflow", "array", "bad_utf8"):
            with self.subTest(mode=mode), self.assertRaises(Phase1HTTPError):
                request_json(self.url, "/server_info?" + mode, timeout_s=1)

    def test_redirect_is_not_followed(self):
        with self.assertRaisesRegex(Phase1HTTPError, "302"):
            request_json(self.url, "/server_info?redirect", timeout_s=1)
        self.assertFalse(self.server.redirect_followed)

    def test_total_deadline_cuts_off_slow_response_headers(self):
        start = time.monotonic()
        with self.assertRaises(TimeoutError):
            request_json(self.url, "/server_info?slow_header", timeout_s=0.12)
        self.assertLess(time.monotonic() - start, 0.8)

    def test_total_deadline_cuts_off_slow_response_body(self):
        start = time.monotonic()
        with self.assertRaises(TimeoutError):
            request_json(self.url, "/server_info?slow_body", timeout_s=0.12)
        self.assertLess(time.monotonic() - start, 0.8)

    def test_total_deadline_cuts_off_stream_heartbeats(self):
        start = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.stream("heartbeat", timeout_s=0.12)
        self.assertLess(time.monotonic() - start, 0.8)

    def test_timeout_requires_finite_positive_bounded_number(self):
        for value in (True, False, 0, -1, float("nan"), float("inf"), 3601, "2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                health(self.url, timeout_s=value)

    def test_non_loopback_and_ambiguous_urls_are_rejected(self):
        for url in ("http://localhost:1234", "http://0.0.0.0:1234", "http://127.0.0.2:1234", "https://127.0.0.1:1234", "http://user@127.0.0.1:1234", "http://127.0.0.1", self.url + "/prefix", self.url + "?q=1", self.url + "#frag"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                health(url, timeout_s=1)

    def test_unsafe_request_paths_are_rejected(self):
        for path in ("relative", "//other", "/x\r\nInjected: yes", "/x#fragment"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                request_json(self.url, path, timeout_s=1)

    def test_response_size_is_bounded(self):
        with patch("specpilot.phase1_http.MAX_RESPONSE_BYTES", 1024), self.assertRaises(Phase1HTTPError):
            request_json(self.url, "/server_info?large", timeout_s=1)

    def test_incomplete_http_body_cannot_pass_as_complete_json(self):
        with self.assertRaises(Phase1HTTPError):
            request_json(self.url, "/server_info?truncated_length", timeout_s=1)

    def test_complete_stream_returns_only_sanitized_evidence(self):
        result = self.stream("normal")
        self.assertEqual(result["response_text_sha256"], hashlib.sha256(b"OK").hexdigest())
        self.assertEqual(result["response_text_length"], 2)
        self.assertEqual(result["finish_reason"], "stop")
        self.assertTrue(result["done_received"])
        self.assertNotIn("content", result)
        self.assertNotIn("model_execution_verified", result)

    def test_utf8_bom_crlf_multiline_data_and_split_bytes(self):
        result = self.stream("fragmented")
        self.assertEqual(result["response_text_sha256"], hashlib.sha256("甲乙丙".encode()).hexdigest())
        self.assertEqual(result["response_text_length"], 3)

    def test_cr_only_sse_line_terminators(self):
        self.assertTrue(self.stream("cr_only")["done_received"])

    def test_done_closes_stream_without_waiting_for_transport_eof(self):
        start = time.monotonic()
        self.assertTrue(self.stream("idle_after_done", timeout_s=0.4)["done_received"])
        self.assertLess(time.monotonic() - start, 0.4)

    def test_cr_only_done_does_not_wait_for_an_optional_lf_or_eof(self):
        self.assertTrue(self.stream("cr_idle_after_done", timeout_s=0.4)["done_received"])

    def test_length_finish_is_reported_without_performance_claim(self):
        self.assertEqual(self.stream("length")["finish_reason"], "length")

    def test_usage_summary_after_finish(self):
        self.assertEqual(self.stream("usage")["usage"], {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})

    def test_explicitly_requested_usage_must_arrive_before_done(self):
        with self.assertRaisesRegex(Phase1HTTPError, "requested usage"):
            self.stream("normal", stream_options={"include_usage": True})
        result = self.stream("usage", stream_options={"include_usage": True})
        self.assertEqual(result["usage"]["completion_tokens"], 2)

    def test_stream_options_are_validated_before_connect(self):
        for options in ([], "usage", {"include_usage": 1}, {"include_usage": None},
                        {"include_usage": "true"}, {"continuous_usage_stats": True},
                        {"continuous_usage_stats": 0}, {"unknown": False}):
            with self.subTest(options=options), patch("specpilot.phase1_http._response") as response:
                with self.assertRaises(ValueError):
                    self.stream("normal", stream_options=options)
                response.assert_not_called()

    def test_usage_must_match_budget_and_appear_once(self):
        for mode in ("bad_usage", "zero_usage", "duplicate_usage"):
            with self.subTest(mode=mode), self.assertRaises(Phase1HTTPError):
                self.stream(mode)

    def test_done_and_finish_are_both_required(self):
        for mode in ("unfinished", "unframed_done", "no_finish"):
            with self.subTest(mode=mode), self.assertRaises(Phase1HTTPError):
                self.stream(mode)

    def test_text_must_be_nonempty_and_textual(self):
        for mode in ("empty", "tool_call"):
            with self.subTest(mode=mode), self.assertRaises(Phase1HTTPError):
                self.stream(mode)

    def test_stream_model_and_completion_identity_are_stable(self):
        for mode in ("wrong_model", "changed_id", "wrong_index"):
            with self.subTest(mode=mode), self.assertRaises(Phase1HTTPError):
                self.stream(mode)

    def test_stream_errors_do_not_disclose_reflected_server_data(self):
        for mode in ("error", "json_error", "bad_json", "duplicate_json"):
            with self.subTest(mode=mode), self.assertRaises(Phase1HTTPError) as ctx:
                self.stream(mode)
            self.assertNotIn("secret-fixture-token", str(ctx.exception))

    def test_bad_content_type_and_invalid_utf8_are_rejected(self):
        for mode in ("bad_content_type", "bad_utf8"):
            with self.subTest(mode=mode), self.assertRaises(Phase1HTTPError):
                self.stream(mode)

    def test_choices_after_finish_and_failure_finish_are_rejected(self):
        for mode in ("after_finish", "bad_finish"):
            with self.subTest(mode=mode), self.assertRaises(Phase1HTTPError):
                self.stream(mode)

    def test_sse_line_size_is_bounded(self):
        with patch("specpilot.phase1_http.MAX_LINE_CHARS", 1024), self.assertRaises(Phase1HTTPError):
            self.stream("oversize_line")

    def test_stream_request_contract_is_checked_before_connect(self):
        for payload in ({}, {"stream": False}, {"stream": True, "model": "fixture", "max_tokens": True}, {"stream": True, "model": "", "max_tokens": 1}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                stream_chat(self.url, timeout_s=1, payload=payload)


if __name__ == "__main__":
    unittest.main()
