"""Gateway cleanup races and final-report failures cannot silently pass.

The cancellation test controls an asynchronous backend-close await. Actual HTTP
connection closure is separately exercised by the service acceptance scenarios.
"""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.io import write_json as real_write_json
from specpilot.observability import replay_observations
from specpilot.service import create_app


class ServiceCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "run"
        self.app = create_app({
            "upstream_base_url": "http://127.0.0.1:19001",
            "model": "fixture", "max_active_requests": 1,
            "max_queued_requests": 1, "shutdown_timeout_s": 2,
        }, self.output)
        await self.app.start()
        self.addAsyncCleanup(self.app.close)

    @staticmethod
    def scope():
        return {"type": "http", "path": "/v1/chat/completions", "method": "POST",
                "headers": [(b"content-type", b"application/json")]}

    async def invalid_request(self):
        messages = asyncio.Queue()
        await messages.put({"type": "http.request", "body": b"{}", "more_body": False})
        sent = []

        async def send(message):
            sent.append(message)

        await self.app(self.scope(), messages.get, send)
        self.assertEqual(sent[0]["status"], 400)
        self.assertEqual(self.app.gate.snapshot()["live_tickets"], 0)

    async def test_derived_observation_report_write_failure_cannot_mark_run_passed(self):
        await self.invalid_request()

        def fail_observation_report(path, *args, **kwargs):
            if Path(path).name == "observations.json":
                raise OSError("fixture derived report persistence failure")
            return real_write_json(path, *args, **kwargs)

        with patch("specpilot.service.write_json", side_effect=fail_observation_report):
            report = await self.app.close()
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["failure"], "observation_close_failed")
        self.assertFalse(report["passed"])
        # The independent event capture remains complete. Failing to retain its
        # derived report still fails the complete gateway run's acceptance.
        self.assertTrue(report["capture_complete"])
        self.assertTrue(replay_observations(self.output / "observations")["passed"])
        saved = json.loads((self.output / "run.json").read_text())
        self.assertFalse(saved["passed"])
        self.assertEqual(saved["failure"], "observation_close_failed")
        self.assertFalse((self.output / "observations.json").exists())

    async def test_repeated_owner_cancellation_waits_for_backend_close_and_releases(self):
        backend_started = asyncio.Event()
        cleanup_started = asyncio.Event()
        cleanup_release = asyncio.Event()
        backend_closed = asyncio.Event()
        messages = asyncio.Queue()
        raw = json.dumps({"model": "fixture", "messages": [{"role": "user", "content": "x"}],
                          "stream": True, "max_tokens": 1}).encode()
        await messages.put({"type": "http.request", "body": raw, "more_body": False})

        async def send(message):
            self.fail("The cancelled fixture never produced an HTTP response")

        async def relay(*args, journal, request_id, **kwargs):
            journal.emit("attempt_started", request_id, attempt_id="attempt", attempt_index=1)
            backend_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # Model an upstream async context closing its connection. A
                # second cancellation of the ASGI owner must not abandon this.
                cleanup_started.set()
                await cleanup_release.wait()
                backend_closed.set()
                journal.emit("attempt_finished", request_id, attempt_id="attempt", outcome="cancelled")
                raise

        with patch("specpilot.service_backend.relay_chat", side_effect=relay):
            owner = asyncio.create_task(self.app(self.scope(), messages.get, send))
            try:
                await asyncio.wait_for(backend_started.wait(), 5)
                owner.cancel()
                await asyncio.wait_for(cleanup_started.wait(), 5)
                owner.cancel()
                await asyncio.sleep(0)
                self.assertFalse(owner.done(), "owner abandoned asynchronous finalization")
                self.assertEqual(self.app.gate.snapshot()["active"], 1,
                                 "capacity was released before the backend closed")
                cleanup_release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(owner, 5)
            finally:
                cleanup_release.set()
                if not owner.done():
                    owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)
        self.assertTrue(backend_closed.is_set())
        self.assertEqual(self.app.gate.snapshot()["live_tickets"], 0)
        self.assertEqual(len(self.app._owners), 0)
        self.assertEqual(self.app.status()["counters"]["requests_failed"], 1)
        self.assertIsNone(self.app.status()["failure"])
        # Reclaiming a slot must permit a subsequent request to finish too.
        await self.invalid_request()
        report = await self.app.close()
        self.assertTrue(report["cleanup_complete"])
        self.assertTrue(report["passed"], report)
        replay = replay_observations(self.output / "observations")
        cancelled = [request for request in replay["requests"] if request["outcome"] == "cancelled"]
        self.assertEqual(len(cancelled), 1)
        self.assertEqual(cancelled[0]["attempts"][0]["outcome"], "cancelled")
        self.assertEqual(replay["counts"]["requests_incomplete"], 0)
        self.assertEqual(replay["counts"]["attempts_incomplete"], 0)

    async def test_shutdown_with_unreleased_capacity_is_explicit_failure(self):
        await self.invalid_request()
        # A retained ticket models an invariant violation or abandoned owner.
        # Shutdown must expose this independently of journal correctness.
        ticket = self.app.gate.reserve("unreleased", asyncio.get_running_loop().time() + 10)
        try:
            report = await self.app.close()
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["failure"], "service_shutdown_incomplete")
            self.assertFalse(report["cleanup_complete"])
            self.assertFalse(report["passed"])
            self.assertFalse(report["capture_complete"])
            self.assertFalse(self.app.gate.snapshot()["accepting"])
            saved = json.loads((self.output / "run.json").read_text())
            self.assertFalse(saved["passed"])
            self.assertEqual(saved["failure"], "service_shutdown_incomplete")
        finally:
            self.app.gate.release(ticket)


if __name__ == "__main__":
    unittest.main()
