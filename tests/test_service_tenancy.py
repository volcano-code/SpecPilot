"""Authenticated gateway contracts against a real local HTTP upstream."""
from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import unittest

from specpilot.service import ServiceConfig
from tests import test_service as base_service


class TenantGatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await base_service.GatewayTests.asyncSetUp(self)
        self.keys = {name: secrets.token_urlsafe(32) for name in ("alpha", "alpha-new", "beta", "admin", "unknown")}

    asyncTearDown = base_service.GatewayTests.asyncTearDown
    _upstream = base_service.GatewayTests._upstream
    payload = staticmethod(base_service.GatewayTests.payload)
    response_body = staticmethod(base_service.GatewayTests.response_body)
    finish = base_service.GatewayTests.finish

    def policy(self, name, **changes):
        return {"tenant_id": name, "token_sha256": [hashlib.sha256(self.keys[name].encode()).hexdigest()],
                "max_active_requests": 1, "max_queued_requests": 1, "request_timeout_s": 2,
                "max_request_bytes": 4096, "max_output_tokens": 32,
                "requests_per_minute": 6000, "burst": 100, **changes}

    def access(self, *, alpha=None, beta=None):
        return {"mode": "bearer", "admin_token_sha256": [hashlib.sha256(self.keys["admin"].encode()).hexdigest()],
                "tenants": [self.policy("alpha", **(alpha or {})), self.policy("beta", **(beta or {}))]}

    async def app(self, *, alpha=None, beta=None, **changes):
        values = {"max_active_requests": 2, "max_queued_requests": 2,
                  "request_timeout_s": 2, "max_request_bytes": 4096,
                  "max_output_tokens": 32, "shutdown_timeout_s": .2,
                  "access": self.access(alpha=alpha, beta=beta), **changes}
        return await base_service.GatewayTests.app(self, **values)

    def request(self, app, *, tenant="alpha", headers=None, **kwargs):
        if headers is None:
            headers = [(b"content-type", b"application/json"),
                       (b"authorization", ("Bearer " + self.keys[tenant]).encode())]
        return base_service.GatewayTests.request(self, app, headers=headers, **kwargs)

    async def wait_count(self, app, field, value, *, tenant=None):
        async with asyncio.timeout(2):
            while True:
                snapshot = app.gate.snapshot()
                if tenant is not None:
                    snapshot = snapshot["tenants"][tenant]
                if snapshot[field] == value:
                    return
                await asyncio.sleep(0)

    async def test_invalid_auth_never_reads_body_reserves_or_registers(self):
        app = await self.app()
        valid = ("Bearer " + self.keys["alpha"]).encode()
        cases = [([], 401), ([(b"authorization", b"Basic ignored")], 401),
                 ([(b"authorization", ("Bearer " + self.keys["unknown"]).encode())], 401),
                 ([(b"authorization", valid), (b"Authorization", valid)], 401),
                 ([(b"authorization", ("Bearer " + self.keys["admin"]).encode())], 403)]
        async def receive():
            self.fail("Unauthenticated request consumed a body")
        for headers, expected in cases:
            output = []
            async def send(message):
                output.append(message)
            await app({"type": "http", "method": "POST", "path": "/v1/chat/completions",
                       "headers": headers}, receive, send)
            self.assertEqual(output[0]["status"], expected)
            if expected == 401:
                self.assertEqual(dict(output[0]["headers"])[b"www-authenticate"], b'Bearer realm="specpilot"')
        self.assertFalse(self.upstream_requests)
        self.assertEqual(app.gate.snapshot()["reserved"], 0)
        self.assertEqual(app.status()["counters"]["requests_seen"], 0)
        task, _, _ = self.request(app)
        await asyncio.wait_for(task, 2)
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual(report["access"]["counters"]["authentication_failed"], 4)
        self.assertEqual(report["access"]["counters"]["authorization_failed"], 1)
        self.assertEqual(replay["counts"]["requests_registered"], 1)
        self.assertEqual(replay["requests"][0]["tenant_id"], "alpha")

    async def test_tenant_status_is_scoped_and_admin_status_is_protected(self):
        app = await self.app()
        task, _, _ = self.request(app)
        await task
        for tenant, expected_requests in (("alpha", 1), ("beta", 0)):
            task, _, output = self.request(app, tenant=tenant, method="GET", path="/status")
            await task
            value = json.loads(self.response_body(output))
            self.assertEqual(value["tenant_id"], tenant)
            self.assertEqual(value["counters"]["requests_seen"], expected_requests)
            other = "beta" if tenant == "alpha" else "alpha"
            self.assertNotIn(other, json.dumps(value))
            self.assertNotIn("tenants", value["admission"])
            self.assertNotIn("access", value)
        task, _, output = self.request(app, tenant="admin", method="GET", path="/status")
        await task
        self.assertEqual(set(json.loads(self.response_body(output))["admission"]["tenants"]), {"alpha", "beta"})
        task, _, output = self.request(app, headers=[], method="GET", path="/status")
        await task
        self.assertEqual(output[0]["status"], 401)
        for path in ("/healthz", "/readyz"):
            task, _, output = self.request(app, headers=[], method="GET", path=path)
            await task
            self.assertEqual(output[0]["status"], 200)
            self.assertNotIn("admission", json.loads(self.response_body(output)))

    async def test_authentication_only_session_closes_without_fabricated_requests(self):
        app = await self.app()
        task, _, output = self.request(app, tenant="unknown")
        await task
        self.assertEqual(output[0]["status"], 401)
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertTrue(replay["capture_complete"])
        self.assertEqual(replay["counts"]["events"], 0)
        self.assertEqual(replay["counts"]["requests_registered"], 0)
        self.assertEqual(report["access"]["counters"]["authentication_failed"], 1)
        self.assertFalse(self.upstream_requests)

    async def test_blocked_tenant_does_not_hold_idle_global_slot(self):
        app = await self.app()
        first, first_input, _ = self.request(app, value=self.payload("hold"))
        await self.wait_count(app, "active", 1, tenant="alpha")
        queued, queued_input, _ = self.request(app)
        await self.wait_count(app, "queued", 1, tenant="alpha")
        denied, _, denied_output = self.request(app)
        await denied
        self.assertEqual(denied_output[0]["status"], 429)
        self.assertEqual(json.loads(self.response_body(denied_output))["error"]["code"], "tenant_capacity")
        other, _, other_output = self.request(app, tenant="beta")
        await asyncio.wait_for(other, 2)
        self.assertIn(b"[DONE]", self.response_body(other_output))
        self.assertFalse(queued.done())
        self.assertEqual(app.gate.snapshot()["tenants"]["alpha"]["queued"], 1)
        queued_input.put_nowait({"type": "http.disconnect"})
        await queued
        first_input.put_nowait({"type": "http.disconnect"})
        await first
        again, _, output = self.request(app)
        await again
        self.assertIn(b"[DONE]", self.response_body(output))
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual(replay["tenants"]["alpha"]["counts"]["requests_quota_rejected"], 1)
        self.assertEqual(replay["tenants"]["beta"]["counts"]["requests_completed"], 1)
        self.assertEqual(replay["counts"]["attempts_started"], 3)
        for snapshot in report["admission"]["tenants"].values():
            self.assertEqual(snapshot["live_tickets"], 0)

    async def test_global_overload_is_distinct_from_tenant_quota(self):
        app = await self.app(max_active_requests=1, max_queued_requests=1)
        first, first_input, _ = self.request(app, value=self.payload("hold"))
        await self.wait_count(app, "active", 1)
        queued, queued_input, _ = self.request(app, tenant="beta")
        await self.wait_count(app, "queued", 1)
        rejected, _, output = self.request(app)
        await rejected
        self.assertEqual(output[0]["status"], 503)
        self.assertEqual(json.loads(self.response_body(output))["error"]["code"], "overload")
        queued_input.put_nowait({"type": "http.disconnect"})
        await queued
        first_input.put_nowait({"type": "http.disconnect"})
        await first
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual(replay["counts"]["requests_admission_rejected"], 1)
        self.assertEqual(replay["counts"]["requests_quota_rejected"], 0)

    async def test_rate_limit_has_retry_after_and_other_tenant_keeps_working(self):
        app = await self.app(alpha={"requests_per_minute": 1, "burst": 1})
        first, _, _ = self.request(app)
        await first
        denied, _, output = self.request(app)
        await denied
        self.assertEqual(output[0]["status"], 429)
        self.assertGreaterEqual(int(dict(output[0]["headers"])[b"retry-after"]), 1)
        self.assertEqual(json.loads(self.response_body(output))["error"]["code"], "rate_limited")
        other, _, _ = self.request(app, tenant="beta")
        await other
        self.assertEqual(len(self.upstream_requests), 2)
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual(replay["counts"]["requests_quota_rejected"], 1)
        self.assertEqual(report["tenant_counters"]["alpha"]["rate_limited"], 1)

    async def test_tenant_body_output_defaults_and_limits_are_enforced(self):
        app = await self.app(alpha={"max_request_bytes": 256, "max_output_tokens": 8})
        excessive = {**self.payload(), "max_tokens": 16}
        task, _, output = self.request(app, value=excessive)
        await task
        self.assertEqual(output[0]["status"], 400)
        task, _, output = self.request(app, tenant="beta", value=excessive)
        await task
        self.assertIn(b"[DONE]", self.response_body(output))
        task, _, output = self.request(app, raw=b"x" * 257,
            headers=[(b"content-type", b"application/json"), (b"content-length", b"257"),
                     (b"authorization", ("Bearer " + self.keys["alpha"]).encode())])
        await task
        self.assertEqual(output[0]["status"], 413)
        task, _, output = self.request(app, messages=[
            {"type": "http.request", "body": b"x" * 200, "more_body": True},
            {"type": "http.request", "body": b"x" * 57}])
        await task
        self.assertEqual(output[0]["status"], 413)
        for name, cap in (("alpha", 8), ("beta", 32)):
            value = self.payload()
            del value["max_tokens"]
            task, _, output = self.request(app, tenant=name, value=value)
            await task
            self.assertIn(b"[DONE]", self.response_body(output))
            self.assertEqual(self.upstream_requests[-1]["max_tokens"], cap)
        self.assertTrue((await self.finish(app))[0]["passed"])

    async def test_tenant_deadline_cannot_be_extended_and_closes_upstream(self):
        app = await self.app(alpha={"request_timeout_s": .15})
        headers = [(b"content-type", b"application/json"),
                   (b"authorization", ("Bearer " + self.keys["alpha"]).encode()),
                   (b"x-specpilot-timeout-ms", b"200")]
        task, _, output = self.request(app, headers=headers)
        await task
        self.assertEqual(output[0]["status"], 400)
        task, _, output = self.request(app, value=self.payload("hold"))
        await asyncio.wait_for(task, 2)
        self.assertNotIn(b"[DONE]", self.response_body(output))
        self.assertIn(b"deadline_exceeded", self.response_body(output))
        await asyncio.wait_for(self.peer_closed.wait(), 2)
        other, _, output = self.request(app, tenant="beta")
        await other
        self.assertIn(b"[DONE]", self.response_body(output))
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual(replay["tenants"]["alpha"]["request_outcomes"]["timeout"], 1)

    async def test_rotation_and_external_tenant_label_cannot_change_identity(self):
        hashes = [hashlib.sha256(self.keys[name].encode()).hexdigest() for name in ("alpha", "alpha-new")]
        app = await self.app(alpha={"token_sha256": hashes})
        for name in ("alpha", "alpha-new"):
            headers = [(b"content-type", b"application/json"),
                       (b"authorization", ("Bearer " + self.keys[name]).encode()),
                       (b"x-specpilot-tenant", b"beta")]
            task, _, output = self.request(app, headers=headers)
            await task
            self.assertIn(b"[DONE]", self.response_body(output))
        task, _, output = self.request(app, value={**self.payload(), "tenant_id": "beta"})
        await task
        self.assertEqual(output[0]["status"], 400)
        report, replay = await self.finish(app)
        self.assertTrue(report["passed"])
        self.assertEqual({item["tenant_id"] for item in replay["requests"]}, {"alpha"})
        retained = "\n".join(p.read_text() for p in app.output_dir.rglob("*") if p.is_file())
        for token in self.keys.values():
            self.assertNotIn(token, retained)
            self.assertNotIn(hashlib.sha256(token.encode()).hexdigest(), retained)

    async def test_config_summary_redacts_verifiers_and_bounds_tenants(self):
        config = ServiceConfig(upstream_base_url=self.url, model="gateway-fixture",
                               access=self.access(), max_request_bytes=4096)
        self.assertEqual(ServiceConfig.from_dict(config.as_dict()), config)
        summary = config.summary()
        self.assertFalse(summary["credential_verifiers_included"])
        for key in self.keys.values():
            self.assertNotIn(hashlib.sha256(key.encode()).hexdigest(), json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "access must"):
            ServiceConfig.from_dict({**config.as_dict(), "access": None})
        for name in ("request_timeout_s", "shutdown_timeout_s"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                ServiceConfig(upstream_base_url=self.url, model="gateway-fixture", **{name: 10 ** 400})
        for changes in ({"max_active_requests": 5}, {"max_queued_requests": 17},
                        {"request_timeout_s": 61}, {"max_request_bytes": 4097},
                        {"max_output_tokens": 2049}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "Tenant limits"):
                ServiceConfig(upstream_base_url=self.url, model="gateway-fixture",
                              max_request_bytes=4096, access=self.access(alpha=changes))


if __name__ == "__main__":
    unittest.main()
