"""Real localhost protocol fixtures; these tests never execute a model or GPU."""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from specpilot.phase1_http import Phase1HTTPError, health, request_json, stream_chat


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
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if mode == "bad_content_type" else "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def event(value, fragment=False):
                self._send("data: " + json.dumps(value, ensure_ascii=False) + ("\r\r" if mode == "cr_only" else "\n\n"), fragment)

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
            self._send("data: [DONE]" + ("\r\r" if mode == "cr_only" else "\n\n"))
            if mode == "idle_after_done":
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

    def stream(self, mode, timeout_s=2, stream_options=None):
        payload = {
            "model": "fixture-no-gpu", "messages": [{"role": "user", "content": mode}],
            "max_tokens": 8, "stream": True}
        if stream_options is not None:
            payload["stream_options"] = stream_options
        return stream_chat(self.url, timeout_s=timeout_s, payload=payload)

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
