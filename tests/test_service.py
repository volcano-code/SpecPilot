"""Gateway boundary tests with a real async HTTP upstream and ASGI backpressure."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from specpilot.observability import replay_observations
from specpilot.phase1_http import SSEDecoder
from specpilot.service import ServiceConfig, create_app


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.upstream_requests = []
        self.upstream_tasks, self.writers, self.apps = set(), set(), []
        self.peer_closed = asyncio.Event()
        self.server = await asyncio.start_server(self._upstream, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"

    async def asyncTearDown(self):
        for app in self.apps:
            await app.close()
        self.server.close()
        await self.server.wait_closed()
        for writer in list(self.writers):
            writer.close()
        for task in list(self.upstream_tasks):
            task.cancel()
        if self.upstream_tasks:
            await asyncio.gather(*self.upstream_tasks, return_exceptions=True)

    async def _upstream(self, reader, writer):
        task = asyncio.current_task()
        self.upstream_tasks.add(task)
        self.writers.add(writer)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            headers = dict(line.split(b":", 1) for line in head.split(b"\r\n")[1:] if b":" in line)
            length = int(next(v for k, v in headers.items() if k.lower() == b"content-length"))
            request = json.loads(await reader.readexactly(length))
            self.upstream_requests.append(request)
            mode = request["messages"][0]["content"]
            common = {"id": "private-upstream-id", "model": "gateway-fixture", "object": "chat.completion.chunk"}

            def chunk(content=None, finish=None):
                return {**common, "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": finish}]}

            def frame(value):
                value = json.dumps(value, ensure_ascii=False, indent=2 if mode == "multiline" else None)
                return ("".join("data: " + line + "\n" for line in value.split("\n")) + "\n").encode()

            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            writer.write(frame(chunk("private-content-甲")))
            await writer.drain()
            if mode == "hold":
                if await reader.read(1) == b"":
                    self.peer_closed.set()
                return
            writer.write(frame(chunk("乙")) + frame(chunk(finish="stop")))
            writer.write(frame({**common, "choices": [], "usage": {
                "prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}}))
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            self.peer_closed.set()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass
            self.upstream_tasks.discard(task)
            self.writers.discard(writer)

    async def app(self, **config):
        app = create_app(ServiceConfig(upstream_base_url=self.url, model="gateway-fixture", **config),
                         self.root / f"run-{len(self.apps)}")
        await app.start()
        self.apps.append(app)
        return app

    @staticmethod
    def payload(mode="success"):
        return {"model": "gateway-fixture", "messages": [{"role": "user", "content": mode}],
                "stream": True, "max_tokens": 8, "stream_options": {"include_usage": True}}

    def request(self, app, *, value=None, raw=None, headers=None, messages=None, send_hook=None,
                method="POST", path="/v1/chat/completions"):
        if raw is None:
            raw = json.dumps(self.payload() if value is None else value).encode()
        incoming = asyncio.Queue()
        for message in messages if messages is not None else [{"type": "http.request", "body": raw}]:
            incoming.put_nowait(message)
        output = []

        async def send(message):
            if send_hook is not None:
                await send_hook(message)
            output.append(message)

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                 "method": method, "path": path, "query_string": b"",
                 "headers": headers if headers is not None else [(b"content-type", b"application/json"),
                                                                  (b"content-length", str(len(raw)).encode())]}
        task = asyncio.create_task(app(scope, incoming.get, send))
        return task, incoming, output

    @staticmethod
    def response_body(output):
        return b"".join(message.get("body", b"") for message in output if message["type"] == "http.response.body")

    async def finish(self, app):
        report = await app.close()
        self.assertTrue(report["cleanup_complete"], report)
        self.assertEqual(report["admission"]["live_tickets"], 0)
        replay = replay_observations(app.output_dir / "observations")
        self.assertEqual(report["capture_complete"], replay["capture_complete"])
        return report, replay

    async def test_multiline_upstream_json_remains_valid_downstream_sse(self):
        app = await self.app()
        task, _, output = self.request(app, value=self.payload("multiline"))
        await asyncio.wait_for(task, 2)
        decoder = SSEDecoder()
        events = list(decoder.feed(self.response_body(output))) + list(decoder.finish())
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(data) for data in events[:-1]]
        self.assertEqual(chunks[0]["choices"][0]["delta"]["content"], "private-content-甲")
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        request_id = dict(output[0]["headers"])[b"x-specpilot-request-id"].decode()
        self.assertEqual(request_id, replay["requests"][0]["request_id"])
        for forbidden in ("private-upstream-id", "private-content", "gateway-fixture", "multiline"):
            self.assertNotIn(forbidden, (app.output_dir / "observations/events.jsonl").read_text())

    async def test_invalid_text_contract_is_rejected_without_backend_attempts(self):
        app = await self.app()
        variants = [None, [], {**self.payload(), "model": "unconfigured"},
                    {**self.payload(), "stream": False}, {**self.payload(), "tools": []},
                    {**self.payload(), "messages": [{"role": [], "content": "private-input"}]},
                    {**self.payload(), "messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
                    {**self.payload(), "max_tokens": True}, {**self.payload(), "max_tokens": 65537},
                    {**self.payload(), "temperature": float("nan")}, {**self.payload(), "top_p": 0},
                    {**self.payload(), "n": 2}, {**self.payload(), "stop": [""]},
                    {**self.payload(), "stream_options": {"include_usage": "true"}}]
        for index, value in enumerate(variants):
            with self.subTest(index=index):
                task, _, output = self.request(app, raw=json.dumps(value).encode())
                await asyncio.wait_for(task, 2)
                self.assertEqual(output[0]["status"], 400)
                self.assertEqual(app.status()["admission"]["live_tickets"], 0)
        self.assertEqual(self.upstream_requests, [])
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual(replay["counts"]["requests_failed"], len(variants))
        self.assertEqual(replay["counts"]["attempts_started"], 0)
        self.assertEqual({r["outcome"] for r in replay["requests"]}, {"invalid_request"})

    async def test_duplicate_keys_invalid_utf8_and_surrogates_are_not_forwarded(self):
        app = await self.app()
        for raw in (b'{"model":"a","model":"b"}', b'\xff',
                    json.dumps({**self.payload(), "messages": [{"role": "user", "content": "\ud800"}]}).encode()):
            task, _, output = self.request(app, raw=raw)
            await asyncio.wait_for(task, 2)
            self.assertEqual(output[0]["status"], 400)
        self.assertFalse(self.upstream_requests)
        self.assertTrue((await self.finish(app))[0]["passed"])

    async def test_request_body_limits_apply_to_declared_and_streamed_bytes(self):
        app = await self.app(max_request_bytes=256)
        cases = [
            {"raw": b"x" * 257},
            {"headers": [(b"content-type", b"application/json")], "messages": [
                {"type": "http.request", "body": b"x" * 200, "more_body": True},
                {"type": "http.request", "body": b"y" * 57, "more_body": False}]},
        ]
        for case in cases:
            task, _, output = self.request(app, **case)
            await asyncio.wait_for(task, 2)
            self.assertEqual(output[0]["status"], 413)
            self.assertEqual(app.gate.snapshot()["live_tickets"], 0)
        self.assertFalse(self.upstream_requests)
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual(replay["counts"]["attempts_started"], 0)

    async def test_invalid_headers_do_not_reserve_or_contact_upstream(self):
        app = await self.app()
        base = [(b"content-type", b"application/json")]
        for headers in ([], base + [(b"x-specpilot-timeout-ms", b"0")],
                        base + [(b"x-specpilot-timeout-ms", b"60001")],
                        base + [(b"x-specpilot-timeout-ms", b"100"), (b"x-specpilot-timeout-ms", b"200")],
                        base + [(b"content-encoding", b"gzip")], base + [(b"content-length", b"-1")]):
            task, _, output = self.request(app, headers=headers)
            await asyncio.wait_for(task, 2)
            self.assertEqual(output[0]["status"], 400)
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual(report["admission"]["reserved"], 0)
        self.assertFalse(self.upstream_requests)
        self.assertEqual(replay["counts"]["requests_admitted"], 0)

    async def test_slow_upload_consumes_shared_deadline_and_releases_capacity(self):
        app = await self.app(request_timeout_s=.3, max_active_requests=1)
        task, _, output = self.request(app, headers=[(b"content-type", b"application/json")],
            messages=[{"type": "http.request", "body": b"{", "more_body": True}])
        await asyncio.wait_for(task, 2)
        self.assertEqual(output[0]["status"], 504)
        self.assertEqual(self.upstream_requests, [])
        self.assertEqual(app.gate.snapshot()["active"], 0)
        followup, _, _ = self.request(app)
        await asyncio.wait_for(followup, 2)
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual([r["outcome"] for r in replay["requests"]], ["timeout", "completed"])
        self.assertEqual(len(replay["requests"][0]["attempts"]), 0)
        self.assertEqual(len(self.upstream_requests), 1)

    async def test_asgi_backpressure_cannot_restart_request_deadline(self):
        app = await self.app(request_timeout_s=.3, max_active_requests=1)
        blocked = asyncio.Event()
        async def slow_send(message):
            if message["type"] == "http.response.body" and b'"choices"' in message.get("body", b""):
                blocked.set()
                await asyncio.Event().wait()
        task, _, output = self.request(app, value=self.payload("hold"), send_hook=slow_send)
        await asyncio.wait_for(blocked.wait(), 1)
        await asyncio.wait_for(task, 2)
        await asyncio.wait_for(self.peer_closed.wait(), 1)
        self.assertNotIn(b"[DONE]", self.response_body(output))
        self.assertIn(b"deadline_exceeded", self.response_body(output))
        self.assertEqual(app.gate.snapshot()["active"], 0)
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual(replay["requests"][0]["outcome"], "timeout")
        self.assertEqual(replay["requests"][0]["attempts"][0]["outcome"], "timeout")

    async def test_backend_complete_does_not_mean_downstream_done_was_sent(self):
        app = await self.app(request_timeout_s=.3)
        async def hold_done(message):
            if b"[DONE]" in message.get("body", b""):
                await asyncio.Event().wait()
        task, _, output = self.request(app, send_hook=hold_done)
        await asyncio.wait_for(task, 2)
        self.assertNotIn(b"[DONE]", self.response_body(output))
        self.assertIn(b"deadline_exceeded", self.response_body(output))
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        request = replay["requests"][0]
        self.assertEqual(request["outcome"], "timeout")
        self.assertEqual(request["attempts"][0]["outcome"], "completed")
        self.assertEqual(replay["counts"]["requests_completed"], 0)
        self.assertIsNone(replay["output_tokens_per_s"])

    async def test_disconnect_event_after_body_stops_active_upstream(self):
        app = await self.app()
        delivered = asyncio.Event()
        async def observe(message):
            if message["type"] == "http.response.body":
                delivered.set()
        task, incoming, _ = self.request(app, value=self.payload("hold"), send_hook=observe)
        await asyncio.wait_for(delivered.wait(), 1)
        await incoming.put({"type": "http.disconnect"})
        await asyncio.wait_for(task, 2)
        await asyncio.wait_for(self.peer_closed.wait(), 1)
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual(replay["requests"][0]["outcome"], "cancelled")
        self.assertEqual(report["counters"]["client_disconnected"], 1)

    async def test_send_oserror_records_cancelled_and_releases_slot(self):
        app = await self.app()
        async def failed_send(message):
            if message["type"] == "http.response.body":
                raise OSError("private-downstream-error")
        task, _, _ = self.request(app, value=self.payload("hold"), send_hook=failed_send)
        await asyncio.wait_for(task, 2)
        await asyncio.wait_for(self.peer_closed.wait(), 1)
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual(replay["requests"][0]["outcome"], "cancelled")
        self.assertEqual(report["counters"]["client_disconnected"], 1)
        self.assertNotIn("private-downstream-error", (app.output_dir / "observations/events.jsonl").read_text())

    async def test_observation_failure_stops_admission_and_cannot_pass_close(self):
        app = await self.app(journal_max_events=3)
        task, _, output = self.request(app)
        await asyncio.wait_for(task, 2)
        self.assertEqual(output[0]["status"], 503)
        self.assertFalse(app.gate.snapshot()["accepting"])
        self.assertEqual(app.gate.snapshot()["live_tickets"], 0)
        ready, _, status = self.request(app, method="GET", path="/readyz")
        await ready
        self.assertEqual(status[0]["status"], 503)
        denied, _, result = self.request(app)
        await denied
        self.assertEqual(result[0]["status"], 503)
        report = await app.close()
        self.assertFalse(report["passed"])
        self.assertFalse(report["capture_complete"])
        self.assertEqual(report["status"], "failed")
        self.assertFalse(self.upstream_requests)

    async def test_health_readiness_scope_is_explicit_and_does_not_probe_backend(self):
        app = await self.app()
        for path in ("/healthz", "/readyz", "/status"):
            task, _, output = self.request(app, method="GET", path=path)
            await task
            self.assertEqual(output[0]["status"], 200)
            value = json.loads(self.response_body(output))
            self.assertFalse(value["upstream_verified"])
        self.assertFalse(self.upstream_requests)
        self.assertEqual(app.status()["counters"]["requests_seen"], 0)

    async def test_cancel_during_error_response_does_not_leak_admission(self):
        app = await self.app(max_active_requests=1)
        sending = asyncio.Event()
        async def blocked_error(message):
            sending.set()
            await asyncio.Event().wait()
        task, _, _ = self.request(app, raw=b"{}", send_hook=blocked_error)
        await asyncio.wait_for(sending.wait(), 1)
        task.cancel("caller_cancelled")
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        self.assertEqual(app.gate.snapshot()["live_tickets"], 0)
        followup, _, output = self.request(app)
        await followup
        self.assertEqual(output[0]["status"], 200)
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual(replay["requests"][0]["outcome"], "cancelled")


if __name__ == "__main__":
    unittest.main()
