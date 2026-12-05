"""Actual localhost upstream behavior; these fixtures execute no model or GPU."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from specpilot.observability import RequestJournal, replay_observations
from specpilot.phase1_http import ObservationRecordingError, Phase1HTTPError
from specpilot.service_backend import DownstreamDisconnected, create_backend_client, relay_chat


def _chunk(text=None, finish=None, **extra):
    return {"id": "private-upstream-id", "object": "chat.completion.chunk",
            "model": "fixture-model", "choices": [{"index": 0,
            "delta": {"role": "assistant", "content": text}, "finish_reason": finish}], **extra}


def _frame(value):
    return ("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode()


class ServiceBackendTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.tasks = set()
        self.writers = set()
        self.received = []
        self.first_sent = asyncio.Event()
        self.peer_closed = asyncio.Event()
        self.first_forwarded = asyncio.Event()
        self.release_forward = asyncio.Event()
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"
        self.client = create_backend_client(2)

    async def asyncTearDown(self):
        await self.client.aclose()
        self.server.close()
        await self.server.wait_closed()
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
            header = await reader.readuntil(b"\r\n\r\n")
            headers = dict(line.split(b":", 1) for line in header.split(b"\r\n")[1:] if b":" in line)
            length = int(next(v for k, v in headers.items() if k.lower() == b"content-length"))
            payload = json.loads(await reader.readexactly(length))
            mode = payload["messages"][0]["content"]
            self.received.append({"mode": mode, "headers": headers})
            if mode == "slow_headers":
                writer.write(b"HTTP/1.1 200 OK\r\nX-Unfinished: ")
                await writer.drain()
                self.first_sent.set()
                if await reader.read(1) == b"":
                    self.peer_closed.set()
                return
            status = b"503 Service Unavailable" if mode == "http_error" else (
                b"307 Temporary Redirect" if mode == "redirect" else b"200 OK")
            encoding = b"Content-Encoding: gzip\r\n" if mode == "encoded" else b""
            cookie = b"Set-Cookie: session=private-cookie; Path=/\r\n" if mode == "cookie" else b""
            redirect = b"Location: /redirect-target\r\n" if mode == "redirect" else b""
            writer.write(b"HTTP/1.1 " + status + b"\r\nContent-Type: text/event-stream\r\n"
                         + encoding + cookie + redirect + b"Connection: close\r\n\r\n")
            if mode in ("http_error", "redirect"):
                writer.write(b"private-reflected-error")
                await writer.drain()
                return
            if mode == "invalid_utf8":
                writer.write(b'data: {"invalid":"\xff"}\n\n')
                await writer.drain()
                return
            if mode == "identity_error":
                writer.write(_frame(_chunk("private-response-text", model="different-model")))
                await writer.drain()
                return
            content = _frame(_chunk("甲乙"))
            if mode == "cr_idle_after_done":
                content = content.replace(b"\n\n", b"\r\r")
            if mode == "fragmented":
                for octet in b"\xef\xbb\xbf: heartbeat\r\n\r\n" + content:
                    writer.write(bytes([octet]))
                    await writer.drain()
                    await asyncio.sleep(0)
            else:
                writer.write(content)
                await writer.drain()
            self.first_sent.set()
            if mode == "blocked":
                if await reader.read(1) == b"":
                    self.peer_closed.set()
                return
            if mode == "partial":
                return
            tail = _frame(_chunk("丙")) + _frame(_chunk(finish="stop"))
            tail += _frame(_chunk(choices=[], usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}))
            tail += b"data: [DONE]" + (b"" if mode == "unframed_done" else b"\n\n")
            if mode == "cr_idle_after_done":
                tail = tail.replace(b"\n\n", b"\r\r")
            writer.write(tail)
            await writer.drain()
            if mode in ("idle_after_done", "cr_idle_after_done"):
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

    def journal(self, **kwargs):
        journal = RequestJournal(self.root / "observations", run_id="backend-fixture",
                                 producer="fixture", **kwargs)
        self.addCleanup(journal.close, completed=False)
        journal.emit("request_registered", "local-request", planned_ns=None,
                     completion_rule="content_finish_usage_done")
        return journal

    def payload(self, mode):
        return {"model": "fixture-model", "messages": [{"role": "user", "content": mode}],
                "max_tokens": 8, "stream": True, "stream_options": {"include_usage": True}}

    async def relay(self, mode, journal, *, sink=None, deadline=None, client=None):
        events = []

        async def collect(data):
            events.append(data)
            if sink is not None:
                await sink(data)

        result = await relay_chat(client or self.client, self.url, self.payload(mode),
                                  journal=journal, request_id="local-request",
                                  send_event=collect, deadline=deadline)
        return result, events

    def finish(self, journal, outcome):
        journal.emit("request_finished", "local-request", outcome=outcome)
        result = journal.close()
        self.assertTrue(result["passed"], result)
        self.assertEqual(result, replay_observations(journal.output_dir))
        return result

    def events(self, journal):
        return [json.loads(line) for line in (journal.output_dir / "events.jsonl").read_text().splitlines()]

    async def test_shared_parser_handles_fragmented_unicode_and_withholds_done(self):
        journal = self.journal()
        result, forwarded = await self.relay("fragmented", journal)
        self.assertEqual(result["response_text_sha256"], hashlib.sha256("甲乙丙".encode()).hexdigest())
        self.assertEqual(result["response_text_length"], 3)
        self.assertEqual(result["usage"]["completion_tokens"], 2)
        self.assertFalse(result["downstream_done_sent"])
        self.assertEqual(len(forwarded), 4)
        self.assertNotIn("[DONE]", forwarded)
        replay = self.finish(journal, "completed")
        request = replay["requests"][0]
        self.assertEqual(request["content_event_count"], 2)
        self.assertEqual(result["attempt_id"], request["attempts"][0]["attempt_id"])
        raw = (journal.output_dir / "events.jsonl").read_text()
        self.assertNotIn("private-upstream-id", raw)
        self.assertNotIn("甲乙", raw)
        self.assertNotIn("fixture-model", raw)

    async def test_complete_done_closes_upstream_without_waiting_for_eof(self):
        journal = self.journal()
        async with asyncio.timeout(1):
            await self.relay("idle_after_done", journal)
            await self.peer_closed.wait()
        self.finish(journal, "completed")

    async def test_cr_only_done_closes_upstream_without_waiting_for_lf_or_eof(self):
        journal = self.journal()
        async with asyncio.timeout(1):
            await self.relay("cr_idle_after_done", journal)
            await self.peer_closed.wait()
        self.finish(journal, "completed")

    async def test_partial_eof_retains_content_and_is_not_success(self):
        journal = self.journal()
        with self.assertRaisesRegex(Phase1HTTPError, r"before \[DONE\]") as error:
            await self.relay("partial", journal)
        self.assertEqual(error.exception.outcome, "incomplete_stream")
        replay = self.finish(journal, "incomplete_stream")
        attempt = replay["requests"][0]["attempts"][0]
        self.assertEqual(attempt["content_event_count"], 1)
        self.assertIsNotNone(attempt["http_first_content_s"])
        self.assertIsNone(attempt["completion_tokens"])
        self.assertFalse(attempt["done_observed"])

    async def test_http_error_records_status_without_forwarding_error_body(self):
        journal = self.journal()
        forwarded = []

        async def sink(data):
            forwarded.append(data)

        with self.assertRaises(Phase1HTTPError) as error:
            await self.relay("http_error", journal, sink=sink)
        self.assertEqual(error.exception.outcome, "http_error")
        self.assertNotIn("private-reflected-error", str(error.exception))
        self.assertEqual(forwarded, [])
        replay = self.finish(journal, "http_error")
        self.assertEqual(replay["requests"][0]["attempts"][0]["http_status"], 503)

    async def test_upstream_redirect_is_not_followed(self):
        journal = self.journal()
        with self.assertRaises(Phase1HTTPError) as error:
            await self.relay("redirect", journal)
        self.assertEqual(error.exception.outcome, "http_error")
        self.assertEqual(len(self.received), 1)
        replay = self.finish(journal, "http_error")
        self.assertEqual(replay["requests"][0]["attempts"][0]["http_status"], 307)

    async def test_explicit_disconnect_cancels_attempt_and_closes_socket(self):
        journal = self.journal()
        task = asyncio.create_task(self.relay("blocked", journal))
        await asyncio.wait_for(self.first_sent.wait(), 1)
        # Wait until the received prefix is recorded before cancelling.
        for _ in range(100):
            if any(e["kind"] == "content_observed" for e in self.events(journal)):
                break
            await asyncio.sleep(.001)
        task.cancel("client_disconnected")
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(self.peer_closed.wait(), 1)
        replay = self.finish(journal, "cancelled")
        self.assertEqual(replay["requests"][0]["content_event_count"], 1)
        self.assertEqual(replay["requests"][0]["attempts"][0]["outcome"], "cancelled")

    async def test_absolute_deadline_cancellation_interrupts_slow_headers(self):
        journal = self.journal()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + .5
        with self.assertRaises(TimeoutError):
            async with asyncio.timeout_at(deadline):
                await self.relay("slow_headers", journal, deadline=deadline)
        await asyncio.wait_for(self.peer_closed.wait(), 1)
        replay = self.finish(journal, "timeout")
        attempt = replay["requests"][0]["attempts"][0]
        self.assertEqual(attempt["outcome"], "timeout")
        self.assertIsNone(attempt["http_status"])
        self.assertEqual(attempt["content_event_count"], 0)

    async def test_explicit_timeout_reason_wins_without_restarting_deadline(self):
        journal = self.journal()
        task = asyncio.create_task(self.relay("blocked", journal, deadline=asyncio.get_running_loop().time() + 100))
        await asyncio.wait_for(self.first_sent.wait(), 1)
        task.cancel("request_deadline_exceeded")
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(self.peer_closed.wait(), 1)
        self.finish(journal, "timeout")

    async def test_sink_backpressure_prevents_processing_buffered_later_frames(self):
        journal = self.journal()

        async def blocked_sink(data):
            self.first_forwarded.set()
            await self.release_forward.wait()

        deadline = asyncio.get_running_loop().time() + .5
        with self.assertRaises(TimeoutError):
            async with asyncio.timeout_at(deadline):
                await self.relay("normal", journal, sink=blocked_sink, deadline=deadline)
        self.assertTrue(self.first_forwarded.is_set())
        replay = self.finish(journal, "timeout")
        attempt = replay["requests"][0]["attempts"][0]
        self.assertEqual(attempt["content_event_count"], 1)
        self.assertIsNone(attempt["finish_reason"])
        self.assertFalse(attempt["done_observed"])

    async def test_sink_oserror_is_downstream_cancellation_not_network_failure(self):
        journal = self.journal()

        async def failed_sink(data):
            raise OSError("private-downstream-detail")

        with self.assertRaises(DownstreamDisconnected) as error:
            await self.relay("normal", journal, sink=failed_sink)
        self.assertNotIn("private-downstream-detail", str(error.exception))
        self.finish(journal, "cancelled")

    async def test_response_context_exit_failure_after_done_cannot_pass(self):
        journal = self.journal()
        actual = self.client

        class FailingExit:
            @asynccontextmanager
            async def stream(self, *args, **kwargs):
                async with actual.stream(*args, **kwargs) as response:
                    yield response
                raise TimeoutError("fixture failure at response context exit")

        with self.assertRaises(TimeoutError):
            await self.relay("normal", journal, client=FailingExit())
        replay = self.finish(journal, "timeout")
        attempt = replay["requests"][0]["attempts"][0]
        self.assertTrue(attempt["done_observed"])
        self.assertEqual(attempt["outcome"], "timeout")

    async def test_recorder_failure_does_not_invent_terminals_or_forward_content(self):
        journal = self.journal(max_events=3)
        forwarded = []

        async def sink(data):
            forwarded.append(data)

        with self.assertRaises(ObservationRecordingError):
            await self.relay("normal", journal, sink=sink)
        report = journal.close(completed=False)
        self.assertFalse(report["passed"])
        self.assertEqual(report["counts"]["attempts_finished"], 0)
        self.assertEqual(report["counts"]["requests_finished"], 0)
        self.assertEqual(forwarded, [])

    async def test_invalid_endpoint_and_expired_budget_make_no_attempt(self):
        journal = self.journal()

        async def sink(data):
            self.fail("invalid request forwarded an event")

        for url in ("http://localhost:1234", "http://example.invalid:80", self.url + "/redirect"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                await relay_chat(self.client, url, self.payload("normal"), journal=journal,
                                 request_id="local-request", send_event=sink)
        with self.assertRaises(TimeoutError):
            await self.relay("normal", journal, deadline=asyncio.get_running_loop().time() - 1)
        self.assertEqual(self.received, [])
        self.assertEqual([e["kind"] for e in self.events(journal)], ["request_registered"])

    async def test_no_proxy_is_used_for_actual_upstream_request(self):
        journal = self.journal()
        with mock.patch.dict("os.environ", {"HTTP_PROXY": "http://127.0.0.1:1", "NO_PROXY": "", "no_proxy": ""}):
            async with create_backend_client(1) as client:
                await self.relay("normal", journal, client=client)
        self.assertEqual(len(self.received), 1)
        self.finish(journal, "completed")

    async def test_shared_protocol_rejects_identity_and_framing_failures(self):
        for index, mode in enumerate(("identity_error", "encoded", "invalid_utf8", "unframed_done")):
            with self.subTest(mode=mode):
                journal = RequestJournal(self.root / str(index), run_id=f"invalid-{index}", producer="fixture")
                self.addCleanup(journal.close, completed=False)
                journal.emit("request_registered", "local-request", planned_ns=None,
                             completion_rule="content_finish_usage_done")
                with self.assertRaises(Phase1HTTPError) as error:
                    await self.relay(mode, journal)
                self.finish(journal, error.exception.outcome)

    async def test_response_byte_budget_blocks_unbounded_upstream_data(self):
        journal = self.journal()
        with mock.patch("specpilot.phase1_http.MAX_RESPONSE_BYTES", 128):
            with self.assertRaisesRegex(Phase1HTTPError, "size limit"):
                await self.relay("normal", journal)
        self.finish(journal, "protocol_error")

    async def test_upstream_cookie_is_not_retained_or_sent_to_another_request(self):
        for index, mode in enumerate(("cookie", "normal")):
            journal = RequestJournal(self.root / str(index), run_id=f"cookie-{index}", producer="fixture")
            self.addCleanup(journal.close, completed=False)
            journal.emit("request_registered", "local-request", planned_ns=None,
                         completion_rule="content_finish_usage_done")
            await self.relay(mode, journal)
            self.finish(journal, "completed")
        self.assertEqual(len(self.client.cookies), 0)
        self.assertEqual(len(self.received), 2)
        self.assertTrue(all(k.lower() != b"cookie" for request in self.received for k in request["headers"]))


if __name__ == "__main__":
    unittest.main()
