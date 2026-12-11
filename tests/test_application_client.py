"""Actual HTTP/TLS application exchanges; no model or GPU is executed."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import ssl
import subprocess
import tempfile
import unittest
from unittest import mock
import uuid

from specpilot.application_client import ApplicationClient, MAX_REQUEST_BYTES, validate_payload
from specpilot.observability import RequestJournal, replay_observations
from specpilot.phase1_http import ObservationRecordingError


TOKEN = "private-application-bearer-canary"
ANSWER = "private-response-canary-甲乙"
GATEWAY_ID = "a" * 32


def _chunk(content=None, finish=None, **extra):
    return {"id": "private-upstream-response-id", "object": "chat.completion.chunk",
            "model": "fixture-model", "choices": [{"index": 0,
            "delta": {"role": "assistant", "content": content}, "finish_reason": finish}], **extra}


def _frame(value):
    return ("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode()


class ApplicationClientTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.certificates = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.certificates.cleanup)
        cls.cert_root = Path(cls.certificates.name)
        for name, san in (("trusted", "IP:127.0.0.1"), ("wrong-host", "DNS:other.invalid")):
            subprocess.run([
                "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
                "-subj", "/CN=SpecPilot fixture", "-addext", "subjectAltName=" + san,
                "-keyout", str(cls.cert_root / (name + ".key")),
                "-out", str(cls.cert_root / (name + ".pem")),
            ], check=True, capture_output=True, timeout=20)

    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.received = []
        self.writers = set()
        self.tasks = set()
        self.first_sent = asyncio.Event()
        self.peer_closed = asyncio.Event()
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.servers = [self.server]
        self.url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"

    async def asyncTearDown(self):
        for server in self.servers:
            server.close()
            await server.wait_closed()
        for writer in list(self.writers):
            writer.close()
        for task in list(self.tasks):
            task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)

    async def _handle(self, reader, writer):
        task = asyncio.current_task()
        self.tasks.add(task)
        self.writers.add(writer)
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
            lines = raw.split(b"\r\n")
            headers = {key.lower(): value.strip() for key, value in
                       (line.split(b":", 1) for line in lines[1:] if b":" in line)}
            payload = json.loads(await reader.readexactly(int(headers[b"content-length"])))
            mode = payload["messages"][0]["content"]
            self.received.append({"path": lines[0].split()[1], "headers": headers, "payload": payload})
            if mode == "slow_headers":
                writer.write(b"HTTP/1.1 200 OK\r\nX-Unfinished: ")
                await writer.drain()
                self.first_sent.set()
                if await reader.read(1) == b"":
                    self.peer_closed.set()
                return
            status = b"429 Too Many Requests" if mode == "http_error" else (
                b"307 Temporary Redirect" if mode == "redirect" else b"200 OK")
            correlation = b"" if mode == "missing_gateway" else (
                b"X-SpecPilot-Request-ID: private-header-canary\r\n" if mode == "bad_gateway" else
                b"X-SpecPilot-Request-ID: " + GATEWAY_ID.encode() + b"\r\n")
            if mode == "duplicate_gateway":
                correlation *= 2
            optional = b"Content-Encoding: gzip\r\n" if mode == "encoded" else (
                b"Set-Cookie: session=private-cookie-canary; Path=/\r\n" if mode == "cookie" else
                b"Location: /redirect-target\r\n" if mode == "redirect" else b"")
            content_type = b"application/json" if mode == "wrong_content_type" else b"text/event-stream"
            writer.write(b"HTTP/1.1 " + status + b"\r\nContent-Type: " + content_type + b"\r\n"
                         + correlation + optional + b"Connection: close\r\n\r\n")
            if mode in {"http_error", "redirect"}:
                writer.write(b"private-reflected-error-canary")
                await writer.drain()
                return
            if mode == "invalid_utf8":
                writer.write(b'data: {"invalid":"\xff"}\n\n')
                await writer.drain()
                return
            if mode == "oversize_line":
                writer.write(b"data: " + b"x" * 65537 + b"\n\n")
                await writer.drain()
                return
            if mode == "bad_finish_same_frame":
                writer.write(_frame(_chunk(ANSWER, "tool_calls")))
                await writer.drain()
                return
            if mode == "wrong_model":
                writer.write(_frame(_chunk(ANSWER, model="private-wrong-model")))
                await writer.drain()
                return
            if mode == "heartbeat":
                while True:
                    writer.write(b": heartbeat\n\n")
                    await writer.drain()
                    await asyncio.sleep(.01)
            first = _frame(_chunk(ANSWER[:-1]))
            if mode == "fragmented":
                for byte in b"\xef\xbb\xbf: heartbeat\r\n\r\n" + first:
                    writer.write(bytes([byte]))
                    await writer.drain()
                    await asyncio.sleep(0)
            else:
                writer.write(first)
                await writer.drain()
            self.first_sent.set()
            if mode == "blocked":
                if await reader.read(1) == b"":
                    self.peer_closed.set()
                return
            if mode == "partial":
                return
            if mode == "stream_error":
                writer.write(b'event: error\ndata: {"message":"private-error-canary"}\n\n')
                await writer.drain()
                return
            tail = _frame(_chunk(ANSWER[-1])) + _frame(_chunk(finish="stop"))
            if mode != "missing_usage":
                tail += _frame(_chunk(choices=[], usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}))
            tail += b"data: [DONE]" + (b"" if mode == "unframed_done" else b"\n\n")
            if mode == "cr_idle_after_done":
                tail = tail.replace(b"\n\n", b"\r\r")
            writer.write(tail)
            await writer.drain()
            if mode in {"idle_after_done", "cr_idle_after_done"}:
                if await reader.read(1) == b"":
                    self.peer_closed.set()
        except (ConnectionError, asyncio.IncompleteReadError):
            self.peer_closed.set()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass
            self.writers.discard(writer)
            self.tasks.discard(task)

    def journal(self, **limits):
        journal = RequestJournal(self.root / uuid.uuid4().hex, run_id="application-fixture",
                                 producer="application_client", **limits)
        self.addCleanup(journal.close, completed=False)
        return journal

    def payload(self, mode):
        return {"model": "fixture-model", "messages": [{"role": "user", "content": mode}],
                "max_tokens": 8, "stream": True, "stream_options": {"include_usage": True}}

    async def call(self, mode="normal", *, journal=None, on_content=None, budget=2, **kwargs):
        async with ApplicationClient(self.url, api_key=TOKEN) as client:
            return await client.complete(self.payload(mode), deadline=asyncio.get_running_loop().time() + budget,
                                         journal=journal, on_content=on_content, **kwargs)

    def closed_report(self, journal, outcome):
        report = journal.close()
        self.assertTrue(report["passed"], report)
        self.assertEqual(report, replay_observations(journal.output_dir))
        self.assertEqual(report["requests"][0]["outcome"], outcome)
        return report

    async def test_text_callback_receives_complete_unicode_without_persisting_bodies(self):
        journal, fragments = self.journal(), []
        async def collect(fragment):
            fragments.append(fragment)
        result = await self.call("fragmented", journal=journal, on_content=collect)
        self.assertEqual("".join(fragments), ANSWER)
        self.assertEqual(result["outcome"], "completed")
        self.assertEqual(result["gateway_request_id"], GATEWAY_ID)
        self.assertEqual(result["content_bytes"], len(ANSWER.encode()))
        self.assertEqual(result["content_events"], 2)
        self.assertEqual(result["usage"]["completion_tokens"], 2)
        self.assertEqual(self.received[0]["path"], b"/v1/chat/completions")
        self.assertEqual(self.received[0]["headers"][b"authorization"], b"Bearer " + TOKEN.encode())
        report = self.closed_report(journal, "completed")
        self.assertEqual(result["attempt_id"], report["requests"][0]["attempts"][0]["attempt_id"])
        public = json.dumps(result) + json.dumps(report) + (journal.output_dir / "events.jsonl").read_text()
        for private in (TOKEN, ANSWER[:-1], "fragmented", "fixture-model", self.url,
                        "private-upstream-response-id", "response_text_sha256"):
            self.assertNotIn(private, public)

    async def test_all_roles_and_exact_message_history_reach_application_endpoint(self):
        payload = self.payload("normal")
        payload["messages"].extend([{"role": "system", "content": "private-system-context"},
                                    {"role": "assistant", "content": "private-history-answer"},
                                    {"role": "user", "content": "private-followup-question"}])
        payload.update(n=1, temperature=0, top_p=.8, stop=["END"])
        async with ApplicationClient(self.url + "/v1/", api_key=TOKEN) as client:
            result = await client.complete(payload, deadline=asyncio.get_running_loop().time() + 2)
        self.assertEqual(result["outcome"], "completed")
        self.assertEqual(self.received[0]["payload"], payload)

    async def test_expired_preregistered_request_has_no_http_attempt(self):
        journal = self.journal()
        journal.emit("request_registered", "r000001", planned_ns=0,
                     completion_rule="content_finish_usage_done")
        journal.emit("request_queued", "r000001")
        result = await self.call(journal=journal, request_id="r000001", registered=True, budget=-1)
        self.assertEqual(result["outcome"], "client_queue_timeout")
        self.assertFalse(result["attempted"])
        self.assertIsNone(result["attempt_id"])
        self.assertEqual(self.received, [])
        report = self.closed_report(journal, "client_queue_timeout")
        self.assertEqual(report["counts"]["requests_registered"], 1)
        self.assertEqual(report["requests"][0]["attempts"], [])

    async def test_preregistered_success_has_one_registration_and_terminal(self):
        journal = self.journal()
        journal.emit("request_registered", "r000001", planned_ns=0,
                     completion_rule="content_finish_usage_done")
        journal.emit("request_queued", "r000001")
        result = await self.call(journal=journal, request_id="r000001", registered=True)
        report = self.closed_report(journal, "completed")
        self.assertEqual(report["counts"]["requests_registered"], 1)
        self.assertEqual(report["counts"]["requests_finished"], 1)
        self.assertEqual(result["outcome"], "completed")

    async def test_http_rejection_retains_status_without_echoing_body(self):
        journal = self.journal()
        result = await self.call("http_error", journal=journal)
        self.assertEqual(result["outcome"], "http_error")
        self.assertEqual(result["http_status"], 429)
        self.assertEqual(result["gateway_request_id"], GATEWAY_ID)
        self.assertEqual(result["content_events"], 0)
        self.assertNotIn("private-reflected-error", json.dumps(result))
        self.closed_report(journal, "http_error")

    async def test_redirect_is_not_followed_or_retried(self):
        result = await self.call("redirect")
        self.assertEqual(result["outcome"], "http_error")
        self.assertEqual(result["http_status"], 307)
        self.assertEqual(len(self.received), 1)

    async def test_partial_stream_retains_observed_content_and_failure(self):
        for mode, expected in (("partial", "incomplete_stream"), ("stream_error", "protocol_error"),
                               ("unframed_done", "incomplete_stream"), ("missing_usage", "protocol_error")):
            with self.subTest(mode=mode):
                journal = self.journal()
                result = await self.call(mode, journal=journal)
                self.assertEqual(result["outcome"], expected)
                self.assertGreater(result["content_events"], 0)
                self.closed_report(journal, expected)

    async def test_protocol_errors_do_not_reach_callback_or_expose_private_values(self):
        for mode in ("encoded", "wrong_content_type", "invalid_utf8", "wrong_model",
                     "oversize_line", "bad_gateway", "duplicate_gateway", "bad_finish_same_frame"):
            with self.subTest(mode=mode):
                fragments = []
                async def collect(fragment):
                    fragments.append(fragment)
                result = await self.call(mode, on_content=collect)
                self.assertEqual(result["outcome"], "protocol_error")
                self.assertEqual(fragments, [])
                self.assertNotIn("private-", json.dumps(result))

    async def test_no_gateway_header_is_allowed_but_does_not_invent_correlation(self):
        result = await self.call("missing_gateway")
        self.assertEqual(result["outcome"], "completed")
        self.assertIsNone(result["gateway_request_id"])

    async def test_required_usage_can_be_explicitly_disabled_for_direct_clients(self):
        payload = self.payload("missing_usage")
        payload["stream_options"]["include_usage"] = False
        journal = self.journal()
        async with ApplicationClient(self.url, api_key=TOKEN) as client:
            result = await client.complete(payload, deadline=asyncio.get_running_loop().time() + 2,
                                           journal=journal)
        self.assertEqual(result["outcome"], "completed")
        self.assertIsNone(result["usage"])
        self.closed_report(journal, "completed")

    async def test_headers_and_heartbeats_share_absolute_deadline(self):
        for mode in ("slow_headers", "heartbeat"):
            with self.subTest(mode=mode):
                journal = self.journal()
                started = asyncio.get_running_loop().time()
                result = await self.call(mode, journal=journal, budget=.12)
                self.assertEqual(result["outcome"], "timeout")
                self.assertLess(asyncio.get_running_loop().time() - started, 1.5)
                self.closed_report(journal, "timeout")
        await asyncio.wait_for(self.peer_closed.wait(), 1)

    async def test_awaited_callback_is_inside_the_same_deadline_and_closes_socket(self):
        journal = self.journal()
        async def stall(fragment):
            await asyncio.Event().wait()
        result = await self.call("blocked", journal=journal, on_content=stall, budget=.12)
        self.assertEqual(result["outcome"], "timeout")
        self.assertEqual(result["content_events"], 1)
        await asyncio.wait_for(self.peer_closed.wait(), 1)
        self.closed_report(journal, "timeout")

    async def test_callback_error_is_sanitized_and_partial_result_cannot_pass(self):
        journal = self.journal()
        async def fail(fragment):
            raise ValueError("private-callback-secret")
        result = await self.call("blocked", journal=journal, on_content=fail)
        self.assertEqual(result["outcome"], "internal_error")
        self.assertNotIn("private-callback", json.dumps(result))
        await asyncio.wait_for(self.peer_closed.wait(), 1)
        self.closed_report(journal, "internal_error")

    async def test_caller_cancellation_is_recorded_and_reraised_after_socket_close(self):
        journal = self.journal()
        observed = asyncio.Event()
        async def collect(fragment):
            observed.set()
        task = asyncio.create_task(self.call("blocked", journal=journal, on_content=collect))
        await asyncio.wait_for(observed.wait(), 1)
        task.cancel("private-cancellation-message")
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(self.peer_closed.wait(), 1)
        report = self.closed_report(journal, "cancelled")
        self.assertNotIn("private-cancellation", json.dumps(report))

    async def test_done_closes_without_waiting_for_server_eof(self):
        for mode in ("idle_after_done", "cr_idle_after_done"):
            with self.subTest(mode=mode):
                self.peer_closed.clear()
                result = await self.call(mode, budget=.5)
                self.assertEqual(result["outcome"], "completed")
                await asyncio.wait_for(self.peer_closed.wait(), 1)

    async def test_pool_wait_keeps_original_deadline_and_makes_no_second_request(self):
        async with ApplicationClient(self.url, api_key=TOKEN, max_connections=1) as client:
            first = asyncio.create_task(client.complete(self.payload("blocked"),
                deadline=asyncio.get_running_loop().time() + 2))
            await asyncio.wait_for(self.first_sent.wait(), 1)
            second = await client.complete(self.payload("normal"),
                deadline=asyncio.get_running_loop().time() + .12)
            self.assertEqual(second["outcome"], "timeout")
            self.assertEqual(len(self.received), 1)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first

    async def test_cookies_and_proxy_environment_are_not_used(self):
        with mock.patch.dict("os.environ", {"HTTP_PROXY": "http://127.0.0.1:1",
                                           "HTTPS_PROXY": "http://127.0.0.1:1",
                                           "ALL_PROXY": "http://127.0.0.1:1", "NO_PROXY": ""}):
            async with ApplicationClient(self.url, api_key=TOKEN) as client:
                for mode in ("cookie", "normal"):
                    result = await client.complete(self.payload(mode),
                        deadline=asyncio.get_running_loop().time() + 2)
                    self.assertEqual(result["outcome"], "completed")
        self.assertEqual(len(self.received), 2)
        self.assertTrue(all(b"cookie" not in request["headers"] for request in self.received))

    async def test_recording_failure_remains_fatal_and_cannot_be_returned_as_success(self):
        journal = self.journal(max_events=2)
        with self.assertRaises(ObservationRecordingError):
            await self.call("blocked", journal=journal)
        await asyncio.wait_for(self.peer_closed.wait(), 1)
        report = journal.close()
        self.assertFalse(report["passed"])
        self.assertFalse(report["capture_complete"])
        self.assertEqual(report["counts"]["requests_completed"], 0)

    async def test_real_tls_requires_trusted_ca_and_matching_hostname(self):
        loop = asyncio.get_running_loop()
        old_handler = loop.get_exception_handler()
        handshake_errors = []
        handshake_failed = asyncio.Event()
        def expected_tls_failure(loop, context):
            if isinstance(context.get("exception"), (ssl.SSLError, ConnectionResetError)):
                handshake_errors.append(type(context["exception"]).__name__)
                handshake_failed.set()
            elif old_handler:
                old_handler(loop, context)
            else:
                loop.default_exception_handler(context)
        loop.set_exception_handler(expected_tls_failure)
        try:
            for name, trusted, expected in (("trusted", True, "completed"),
                                             ("trusted", False, "network_error"),
                                             ("wrong-host", True, "network_error")):
                with self.subTest(name=name, trusted=trusted):
                    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                    context.load_cert_chain(self.cert_root / (name + ".pem"), self.cert_root / (name + ".key"))
                    server = await asyncio.start_server(self._handle, "127.0.0.1", 0, ssl=context)
                    self.servers.append(server)
                    url = f"https://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                    ca = self.cert_root / (name + ".pem") if trusted else None
                    journal = self.journal()
                    handshake_failed.clear()
                    async with ApplicationClient(url, api_key=TOKEN, ca_file=ca) as client:
                        result = await client.complete(self.payload("normal"),
                            deadline=loop.time() + 2, journal=journal)
                    self.assertEqual(result["outcome"], expected)
                    if expected != "completed":
                        await asyncio.wait_for(handshake_failed.wait(), 1)
                    self.closed_report(journal, expected)
            self.assertEqual(len(self.received), 1)
            self.assertEqual(len(handshake_errors), 2)
        finally:
            loop.set_exception_handler(old_handler)

    async def test_invalid_inputs_fail_before_any_network_attempt(self):
        cases = [dict(self.payload("normal"), tools=[]), dict(self.payload("normal"), n=True),
                 dict(self.payload("normal"), messages=[{"role": "tool", "content": "private-input"}]),
                 dict(self.payload("normal"), messages=[{"role": "user", "content": []}]),
                 dict(self.payload("normal"), temperature=float("nan")),
                 dict(self.payload("normal"), stream_options={"include_usage": 1}),
                 dict(self.payload("normal"), stream_options={"continuous_usage_stats": False}),
                 dict(self.payload("normal"), top_p=0),
                 dict(self.payload("normal"), stop=["private-stop"] * 5),
                 dict(self.payload("normal"), messages=[{"role": "user", "content": "x" * MAX_REQUEST_BYTES}]),
                 dict(self.payload("normal"), messages=[{"role": "user", "content": "\ud800"}])]
        async with ApplicationClient(self.url, api_key=TOKEN) as client:
            for payload in cases:
                with self.subTest(index=cases.index(payload)), self.assertRaisesRegex(ValueError, "bounded single-choice"):
                    await client.complete(payload, deadline=asyncio.get_running_loop().time() + 2)
            for deadline in (True, float("inf"), 10 ** 1000, asyncio.get_running_loop().time() + 4000):
                with self.assertRaisesRegex(ValueError, "deadline"):
                    await client.complete(self.payload("normal"), deadline=deadline)
            with self.assertRaisesRegex(ValueError, "registered requests"):
                await client.complete(self.payload("normal"), deadline=asyncio.get_running_loop().time() + 2,
                                      registered=True, request_id="private-id")
        self.assertEqual(self.received, [])

    async def test_owned_client_context_cannot_be_reused_after_close(self):
        client = ApplicationClient(self.url, api_key=TOKEN)
        with self.assertRaisesRegex(RuntimeError, "active async context"):
            await client.complete(self.payload("normal"), deadline=asyncio.get_running_loop().time() + 1)
        async with client:
            pass
        with self.assertRaisesRegex(RuntimeError, "exactly once"):
            await client.__aenter__()
        self.assertEqual(self.received, [])

    def test_unsafe_endpoints_and_credentials_are_rejected_without_echo(self):
        for url in ("http://example.invalid", "http://localhost:1234", "https://u:private@localhost",
                    "https://localhost/v1/completions", "https://localhost?private=x",
                    "https://localhost/#private", "https://localhost:0", "https://localhost\nprivate"):
            with self.subTest(url=url), self.assertRaises(ValueError) as caught:
                ApplicationClient(url, api_key=TOKEN)
            self.assertNotIn("private", str(caught.exception))
        for token in ("", "a b", "secret\r\nx: header", "秘密"):
            with self.assertRaisesRegex(ValueError, "ASCII bearer"):
                ApplicationClient(self.url, api_key=token)
        with self.assertRaisesRegex(ValueError, "ca_file requires HTTPS"):
            ApplicationClient(self.url, api_key=TOKEN, ca_file=self.cert_root / "trusted.pem")
        with self.assertRaisesRegex(ValueError, "verified TLS context") as caught:
            ApplicationClient("https://127.0.0.1:1", api_key=TOKEN, ca_file="private-missing-file")
        self.assertNotIn("private-missing-file", str(caught.exception))

    def test_payload_snapshot_is_not_changed_by_later_application_mutation(self):
        payload = self.payload("normal")
        raw, model, maximum, require_usage = validate_payload(payload)
        payload["messages"][0]["content"] = "changed-after-validation"
        self.assertEqual(json.loads(raw)["messages"][0]["content"], "normal")
        self.assertEqual((model, maximum, require_usage), ("fixture-model", 8, True))


if __name__ == "__main__":
    unittest.main()
