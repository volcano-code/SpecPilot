"""Live ASGI metrics, operational retention and failure propagation."""
import asyncio
import json
import unittest
from unittest.mock import patch

from specpilot.service import ServiceConfig
from specpilot.service_logs import OperationalLogError
from specpilot.observability import replay_observations
from specpilot.observability import ObservationError
from . import test_service as fixture
from .test_service_access import ADMIN_TOKEN, TENANT_TOKEN, access_data, verifier


class ServiceOperationsTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixture.GatewayTests.asyncSetUp
    asyncTearDown = fixture.GatewayTests.asyncTearDown
    _upstream = fixture.GatewayTests._upstream
    app = fixture.GatewayTests.app
    payload = staticmethod(fixture.GatewayTests.payload)
    request = fixture.GatewayTests.request
    response_body = staticmethod(fixture.GatewayTests.response_body)

    async def get(self, app, path, token=None):
        headers = [(b"authorization", ("Bearer " + token).encode())] if token else []
        task, _, output = self.request(app, method="GET", path=path, headers=headers)
        await asyncio.wait_for(task, 2)
        return output

    async def test_metrics_admin_boundary_and_scrapes_do_not_register_generation(self):
        app = await self.app(access=access_data())
        for token, expected in ((None, 401), (TENANT_TOKEN, 403), (ADMIN_TOKEN, 200)):
            output = await self.get(app, "/metrics", token)
            self.assertEqual(output[0]["status"], expected)
            if expected == 200:
                self.assertIn(b"text/plain; version=0.0.4", dict(output[0]["headers"])[b"content-type"])
                text = self.response_body(output).decode()
                self.assertIn("specpilot_service_", text)
                for secret in (ADMIN_TOKEN, TENANT_TOKEN, verifier(ADMIN_TOKEN), verifier(TENANT_TOKEN)):
                    self.assertNotIn(secret, text)
        report = await app.close()
        self.assertTrue(report["passed"])
        self.assertEqual(report["counters"]["requests_seen"], 0)
        self.assertEqual(report["access"]["counters"]["authenticated_metrics"], 1)
        self.assertEqual(replay_observations(app.output_dir / "observations")["counts"]["requests_registered"], 0)

    async def test_rotation_does_not_truncate_audit_and_metrics_count_terminal_requests(self):
        app = await self.app(operational_log={"max_bytes": 1024, "backup_count": 2})
        for _ in range(18):
            task, _, output = self.request(app)
            await asyncio.wait_for(task, 2)
            self.assertEqual(output[0]["status"], 200)
        task, _, output = self.request(app, raw=b"{}")
        await asyncio.wait_for(task, 2)
        self.assertEqual(output[0]["status"], 400)
        metrics = self.response_body(await self.get(app, "/metrics")).decode()
        self.assertIn('specpilot_service_request_duration_seconds_count{outcome="completed"} 18', metrics)
        self.assertIn('specpilot_service_request_duration_seconds_count{outcome="invalid_request"} 1', metrics)
        report = await app.close()
        self.assertTrue(report["passed"], report)
        logging = report["operational_log"]
        self.assertGreater(logging["rotations"], 0)
        self.assertGreater(logging["dropped_records"], 0)
        self.assertEqual(logging["total_records"], 22)
        self.assertLessEqual(len(logging["files"]), 3)
        self.assertTrue(all(item["bytes"] <= 1024 for item in logging["files"]))
        replay = replay_observations(app.output_dir / "observations")
        self.assertTrue(replay["passed"])
        self.assertEqual(len(replay["requests"]), 19)
        operational_text = "".join(p.read_text() for p in (app.output_dir / "operational").iterdir())
        for private in ("private-content", "private-upstream-id", "gateway-fixture"):
            self.assertNotIn(private, operational_text)

    async def test_operational_failure_stops_new_admission_but_preserves_sent_result(self):
        app = await self.app(operational_log={"max_bytes": 1024, "backup_count": 1})
        with patch.object(app._operational, "emit", side_effect=OperationalLogError("sanitized")):
            task, _, output = self.request(app)
            await asyncio.wait_for(task, 2)
            self.assertEqual(output[0]["status"], 200)
            self.assertIn(b"data: [DONE]", self.response_body(output))
            self.assertEqual(app.status()["failure"], "operational_log_write_failed")
            ready = await self.get(app, "/readyz")
            self.assertEqual(ready[0]["status"], 503)
            task, _, output = self.request(app)
            await asyncio.wait_for(task, 2)
            self.assertEqual(output[0]["status"], 503)
        report = await app.close()
        self.assertFalse(report["passed"])
        self.assertEqual(report["counters"]["requests_completed"], 1)
        self.assertEqual(report["admission"]["live_tickets"], 0)

    async def test_close_failure_cannot_pass_run(self):
        app = await self.app(access=access_data(), operational_log={"max_bytes": 1024, "backup_count": 1})
        original = app._operational.close
        with patch.object(app._operational, "close", side_effect=OperationalLogError("sanitized")):
            report = await app.close()
        original()
        self.assertFalse(report["passed"])
        self.assertEqual(report["failure"], "operational_log_close_failed")

    async def test_failed_audit_terminal_is_consistent_in_live_exports(self):
        app = await self.app(operational_log={"max_bytes": 1024, "backup_count": 2})
        original = app._journal.emit
        def emit(kind, *args, **kwargs):
            if kind == "request_finished":
                raise ObservationError("fixture")
            return original(kind, *args, **kwargs)
        with patch.object(app._journal, "emit", side_effect=emit):
            task, _, output = self.request(app)
            await asyncio.wait_for(task, 2)
        self.assertIn(b"data: [DONE]", self.response_body(output))
        self.assertEqual(app.status()["counters"]["requests_completed"], 0)
        self.assertEqual(app.status()["counters"]["requests_failed"], 1)
        metrics = self.response_body(await self.get(app, "/metrics")).decode()
        self.assertIn('specpilot_service_request_duration_seconds_count{outcome="completed"} 0', metrics)
        self.assertIn('specpilot_service_request_duration_seconds_count{outcome="internal_error"} 1', metrics)
        report = await app.close()
        self.assertFalse(report["passed"])
        records = [json.loads(line) for p in (app.output_dir / "operational").iterdir()
                   for line in p.read_text().splitlines()]
        terminals = [row for row in records if row["kind"] == "request_finished"]
        self.assertEqual([row["outcome"] for row in terminals], ["internal_error"])

    async def test_audit_close_failure_is_logged_before_operational_close(self):
        app = await self.app(access=access_data(), operational_log={"max_bytes": 1024, "backup_count": 2})
        from specpilot.io import write_json
        def retain(path, value):
            if path.name == "observations.json":
                raise OSError("fixture")
            return write_json(path, value)
        with patch("specpilot.service.write_json", side_effect=retain):
            report = await app.close()
        self.assertFalse(report["passed"])
        records = [json.loads(line) for p in (app.output_dir / "operational").iterdir()
                   for line in p.read_text().splitlines()]
        self.assertFalse(any(row["kind"] == "service_closed" for row in records))
        failures = [row for row in records if row["kind"] == "service_failed"]
        self.assertEqual([row["failure"] for row in failures], ["observation_close_failed"])

    def test_optional_logging_preserves_legacy_config_and_strictly_validates(self):
        base = {"upstream_base_url": "http://127.0.0.1:30000", "model": "fixture"}
        self.assertNotIn("operational_log", ServiceConfig.from_dict(base).as_dict())
        for value in (None, [], True, {"max_bytes": True}, {"backup_count": 0}, {"path": "private"}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ServiceConfig.from_dict({**base, "operational_log": value})


if __name__ == "__main__":
    unittest.main()
