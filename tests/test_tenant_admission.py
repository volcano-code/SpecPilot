"""Atomic tenant capacity, eligible FIFO, and monotonic reservation quotas."""
import asyncio
from dataclasses import FrozenInstanceError
import unittest
from unittest.mock import patch

from specpilot.admission import AdmissionExpired, AdmissionGate, AdmissionRejected, TenantLimit


class TenantAdmissionTests(unittest.IsolatedAsyncioTestCase):
    def deadline(self, seconds=100):
        return asyncio.get_running_loop().time() + seconds

    def limits(self, *, active=1, queued=3, rate=6000, burst=100):
        return TenantLimit(active, queued, rate, burst)

    def reserve(self, gate, name, tenant="alpha", *, seconds=100):
        return gate.reserve(name, self.deadline(seconds), tenant_id=tenant)

    def assert_rejected(self, code, operation, *, retry=None):
        with self.assertRaises(AdmissionRejected) as caught:
            operation()
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(caught.exception.retry_after_s, retry)

    def assert_consistent(self, gate):
        snapshot = gate.snapshot()
        tenants = snapshot["tenants"].values()
        for name in ("active", "queued", "live_tickets", "reserved", "admitted", "released",
                     "expired_waiters", "cancelled_waiters", "rejected_overload",
                     "rejected_stopping", "rejected_expired", "rejected_tenant_capacity",
                     "rejected_rate_limited"):
            self.assertEqual(snapshot[name], sum(tenant[name] for tenant in tenants), name)
        self.assertLessEqual(snapshot["active"], snapshot["max_active"])
        self.assertLessEqual(snapshot["queued"], snapshot["max_queued"])
        for tenant in tenants:
            self.assertLessEqual(tenant["active"], tenant["max_active"])
            self.assertLessEqual(tenant["queued"], tenant["max_queued"])
            self.assertEqual(tenant["reserved"] - tenant["released"], tenant["live_tickets"])

    async def test_oldest_eligible_bypasses_capped_tenant_and_preserves_its_fifo(self):
        gate = AdmissionGate(2, 5, tenant_limits={"alpha": self.limits(), "beta": self.limits()})
        alpha = self.reserve(gate, "alpha-active")
        beta = self.reserve(gate, "beta-active", "beta")
        alpha_first = self.reserve(gate, "alpha-first")
        alpha_second = self.reserve(gate, "alpha-second")
        beta_first = self.reserve(gate, "beta-first", "beta")
        gate.release(beta)
        self.assertIs(await beta_first.wait(), beta_first)
        self.assertEqual(alpha_first.state, "queued")
        self.assertEqual(alpha_second.state, "queued")
        gate.release(alpha)
        self.assertIs(await alpha_first.wait(), alpha_first)
        self.assertEqual(alpha_second.state, "queued")
        gate.release(alpha_first)
        self.assertIs(await alpha_second.wait(), alpha_second)
        gate.release(alpha_second)
        gate.release(beta_first)
        self.assert_consistent(gate)
        self.assertEqual(gate.snapshot()["live_tickets"], 0)

    async def test_another_tenant_uses_idle_global_slot_while_first_tenant_is_full(self):
        gate = AdmissionGate(2, 1, tenant_limits={"alpha": self.limits(queued=1),
                                               "beta": self.limits(queued=1)})
        alpha = self.reserve(gate, "alpha-active")
        queued = self.reserve(gate, "alpha-queued")
        before = gate.snapshot()
        self.assert_rejected("tenant_capacity", lambda: self.reserve(gate, "alpha-full"))
        beta = self.reserve(gate, "beta-active", "beta")
        self.assertEqual(beta.state, "active")
        self.assertEqual(gate.snapshot()["reserved"], before["reserved"] + 1)
        self.assertEqual(gate.snapshot()["tenants"]["alpha"]["rejected_tenant_capacity"], 1)
        self.assert_consistent(gate)
        for ticket in (queued, alpha, beta):
            gate.release(ticket)

    async def test_global_full_rejects_without_creating_a_tenant_reservation(self):
        gate = AdmissionGate(1, 1, tenant_limits={"alpha": self.limits(), "beta": self.limits()})
        active = self.reserve(gate, "alpha")
        queued = self.reserve(gate, "beta", "beta")
        self.assert_rejected("overload", lambda: self.reserve(gate, "global-full", "beta"))
        snapshot = gate.snapshot()
        self.assertEqual(snapshot["reserved"], 2)
        self.assertEqual(snapshot["tenants"]["beta"]["reserved"], 1)
        self.assertEqual(snapshot["tenants"]["beta"]["rejected_overload"], 1)
        self.assert_consistent(gate)
        gate.release(active)
        gate.release(queued)

    async def test_zero_tenant_queue_rejects_when_its_active_slots_are_full(self):
        gate = AdmissionGate(2, 0, tenant_limits={"alpha": self.limits(queued=0),
                                               "beta": self.limits(queued=0)})
        alpha = self.reserve(gate, "alpha")
        self.assert_rejected("tenant_capacity", lambda: self.reserve(gate, "alpha-full"))
        beta = self.reserve(gate, "beta", "beta")
        self.assertEqual(gate.snapshot()["queued"], 0)
        self.assert_consistent(gate)
        gate.release(alpha)
        gate.release(beta)

    async def test_rate_burst_refill_and_integer_retry_with_fake_clock(self):
        loop = asyncio.get_running_loop()
        clock = [loop.time()]
        gate = AdmissionGate(1, 0, tenant_limits={"alpha": self.limits(queued=0, rate=30, burst=2)})
        with patch.object(loop, "time", side_effect=lambda: clock[0]):
            for name in ("first", "second"):
                gate.release(self.reserve(gate, name))
            self.assert_rejected("rate_limited", lambda: self.reserve(gate, "empty"), retry=2)
            clock[0] += 0.5
            self.assert_rejected("rate_limited", lambda: self.reserve(gate, "fraction"), retry=2)
            clock[0] += 0.5
            self.assert_rejected("rate_limited", lambda: self.reserve(gate, "half"), retry=1)
            clock[0] += 1
            gate.release(self.reserve(gate, "refilled"))
            self.assert_rejected("rate_limited", lambda: self.reserve(gate, "empty-again"), retry=2)
            clock[0] += 1000
            for name in ("burst-one", "burst-two"):
                gate.release(self.reserve(gate, name))
            self.assert_rejected("rate_limited", lambda: self.reserve(gate, "bounded-burst"), retry=2)
        self.assertEqual(gate.snapshot()["reserved"], 5)
        self.assertEqual(gate.snapshot()["rejected_rate_limited"], 5)
        self.assert_consistent(gate)

    async def test_successful_queue_is_charged_once_and_promotion_needs_no_token(self):
        loop = asyncio.get_running_loop()
        gate = AdmissionGate(1, 1, tenant_limits={"alpha": self.limits(queued=1, rate=1, burst=2)})
        with patch.object(loop, "time", return_value=loop.time()):
            active = self.reserve(gate, "active")
            queued = self.reserve(gate, "queued")
            gate.release(active)
            self.assertEqual(queued.state, "active")
            gate.release(queued)
            self.assert_rejected("rate_limited", lambda: self.reserve(gate, "third"), retry=60)
        self.assertEqual(gate.snapshot()["admitted"], 2)
        self.assert_consistent(gate)

    async def test_capacity_and_global_rejections_do_not_debit_rate(self):
        loop = asyncio.get_running_loop()
        for rejection, global_active in (("tenant_capacity", 2), ("overload", 1)):
            with self.subTest(rejection=rejection), patch.object(loop, "time", return_value=loop.time()):
                gate = AdmissionGate(global_active, 0, tenant_limits={
                    "alpha": self.limits(queued=0, rate=1, burst=2),
                    "beta": self.limits(queued=1, rate=1, burst=1)})
                active = self.reserve(gate, "active")
                tenant = "alpha" if rejection == "tenant_capacity" else "beta"
                for index in range(10):
                    self.assert_rejected(rejection, lambda: self.reserve(gate, f"rejected-{index}", tenant))
                gate.release(active)
                accepted = self.reserve(gate, "after-rejections", tenant)
                gate.release(accepted)
                self.assert_rejected("rate_limited", lambda: self.reserve(gate, "bucket-empty", tenant), retry=60)
                self.assert_consistent(gate)

    async def test_cancellation_and_expiry_are_tenant_scoped_and_do_not_refund(self):
        loop = asyncio.get_running_loop()
        clock = [loop.time()]
        gate = AdmissionGate(1, 3, tenant_limits={"alpha": self.limits(queued=2, rate=1, burst=3),
                                               "beta": self.limits(queued=1, rate=1, burst=1)})
        with patch.object(loop, "time", side_effect=lambda: clock[0]):
            active = self.reserve(gate, "active")
            cancelled = self.reserve(gate, "cancelled")
            expired = self.reserve(gate, "expired", seconds=1)
            beta = self.reserve(gate, "beta", "beta")
            cancelled.ready.cancel()
            clock[0] += 2
            gate.release(active)
            self.assertEqual(cancelled.state, "released")
            self.assertEqual(expired.state, "released")
            self.assertEqual(beta.state, "active")
            self.assert_rejected("rate_limited", lambda: self.reserve(gate, "no-refund"), retry=58)
            gate.release(beta)
            gate.release(cancelled)
            gate.release(expired)
        with self.assertRaises(AdmissionExpired):
            await expired.wait()
        snapshot = gate.snapshot()
        self.assertEqual(snapshot["tenants"]["alpha"]["cancelled_waiters"], 1)
        self.assertEqual(snapshot["tenants"]["alpha"]["expired_waiters"], 1)
        self.assertEqual(snapshot["tenants"]["beta"]["cancelled_waiters"], 0)
        self.assertEqual(snapshot["live_tickets"], 0)
        self.assert_consistent(gate)

    async def test_owner_cancel_after_cross_tenant_promotion_releases_exactly_once(self):
        gate = AdmissionGate(1, 1, tenant_limits={"alpha": self.limits(), "beta": self.limits()})
        alpha = self.reserve(gate, "alpha")
        entered = asyncio.Event()
        tickets = []

        async def owner():
            ticket = self.reserve(gate, "beta", "beta")
            tickets.append(ticket)
            try:
                entered.set()
                await ticket.wait()
            finally:
                gate.release(ticket)

        task = asyncio.create_task(owner())
        await entered.wait()
        gate.release(alpha)
        self.assertEqual(tickets[0].state, "active")
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        gate.release(tickets[0])
        self.assertEqual(gate.snapshot()["tenants"]["beta"]["released"], 1)
        self.assertEqual(gate.snapshot()["live_tickets"], 0)
        self.assert_consistent(gate)

    async def test_stop_cleans_all_queued_tenants_and_keeps_active_owner(self):
        gate = AdmissionGate(1, 2, tenant_limits={"alpha": self.limits(), "beta": self.limits()})
        active = self.reserve(gate, "active")
        queued = [self.reserve(gate, "alpha-queued"), self.reserve(gate, "beta-queued", "beta")]
        gate.stop()
        gate.stop()
        for ticket in queued:
            with self.assertRaises(AdmissionRejected) as caught:
                await ticket.wait()
            self.assertEqual(caught.exception.code, "service_stopping")
            gate.release(ticket)
        self.assertEqual(active.state, "active")
        self.assert_rejected("service_stopping", lambda: self.reserve(gate, "new", "beta"))
        gate.release(active)
        snapshot = gate.snapshot()
        self.assertEqual(snapshot["tenants"]["alpha"]["rejected_stopping"], 1)
        self.assertEqual(snapshot["tenants"]["beta"]["rejected_stopping"], 2)
        self.assertEqual(snapshot["live_tickets"], 0)
        self.assert_consistent(gate)

    async def test_invalid_or_unknown_tenant_never_reserves_or_consumes_tokens(self):
        gate = AdmissionGate(1, 1, tenant_limits={"alpha": self.limits(rate=1, burst=1)})
        before = gate.snapshot()
        for tenant_id in (None, "unknown", "", [], True, "alpha/other"):
            with self.subTest(tenant_id=tenant_id), self.assertRaises(ValueError):
                self.reserve(gate, "invalid", tenant_id)
        self.assertEqual(gate.snapshot(), before)
        with self.assertRaises(AdmissionExpired):
            self.reserve(gate, "expired", seconds=-1)
        ticket = self.reserve(gate, "valid")
        self.assertEqual(ticket.tenant_id, "alpha")
        gate.release(ticket)
        self.assertEqual(set(gate.snapshot()["tenants"]), {"alpha"})
        self.assertEqual(gate.snapshot()["reserved"], 1)
        self.assert_consistent(gate)

    async def test_concurrent_owners_respect_both_capacity_levels(self):
        gate = AdmissionGate(3, 6, tenant_limits={"alpha": self.limits(active=1, queued=3),
                                               "beta": self.limits(active=2, queued=3)})
        proceed = asyncio.Event()
        in_use = {"alpha": 0, "beta": 0}
        peak = dict(in_use)
        total_peak = 0

        async def owner(index):
            nonlocal total_peak
            tenant = "alpha" if index % 2 == 0 else "beta"
            try:
                ticket = self.reserve(gate, str(index), tenant)
            except AdmissionRejected:
                return "rejected"
            try:
                await ticket.wait()
                in_use[tenant] += 1
                peak[tenant] = max(peak[tenant], in_use[tenant])
                total_peak = max(total_peak, sum(in_use.values()))
                self.assert_consistent(gate)
                await proceed.wait()
                await asyncio.sleep(0)
                in_use[tenant] -= 1
                return "completed"
            finally:
                gate.release(ticket)

        tasks = [asyncio.create_task(owner(index)) for index in range(50)]
        await asyncio.sleep(0)
        self.assertEqual(gate.snapshot()["active"], 3)
        self.assertEqual(gate.snapshot()["queued"], 6)
        proceed.set()
        outcomes = await asyncio.gather(*tasks)
        self.assertEqual(outcomes.count("completed"), 9)
        self.assertEqual(peak, {"alpha": 1, "beta": 2})
        self.assertEqual(total_peak, 3)
        self.assertEqual(gate.snapshot()["live_tickets"], 0)
        self.assert_consistent(gate)

    async def test_anonymous_snapshot_keeps_legacy_fields_and_no_tenant_state(self):
        gate = AdmissionGate(1, 0)
        expected = {"accepting", "max_active", "max_queued", "active", "queued", "live_tickets",
                    "reserved", "admitted", "released", "expired_waiters", "cancelled_waiters",
                    "rejected_overload", "rejected_stopping", "rejected_expired", "peak_active", "peak_queued"}
        self.assertEqual(set(gate.snapshot()), expected)
        with self.assertRaises(ValueError):
            self.reserve(gate, "tenant", "alpha")
        ticket = gate.reserve("anonymous", self.deadline())
        self.assertIsNone(ticket.tenant_id)
        gate.release(ticket)
        self.assertEqual(set(gate.snapshot()), expected)


class TenantLimitValidationTests(unittest.TestCase):
    def test_limits_are_immutable_bounded_and_reject_booleans(self):
        good = dict(max_active=1, max_queued=1, requests_per_minute=60, burst=1)
        limit = TenantLimit(**good)
        with self.assertRaises(FrozenInstanceError):
            limit.burst = 5
        for name, bad_values in (("max_active", (0, 257, True, 1.0)),
                                  ("max_queued", (-1, 4097, True, 1.0)),
                                  ("requests_per_minute", (0, 100001, True, 0.5)),
                                  ("burst", (0, 100001, True, 1.0))):
            for value in bad_values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    TenantLimit(**{**good, name: value})
        self.assertEqual(TenantLimit(256, 4096, 100000, 100000).burst, 100000)

    def test_tenant_config_has_bounded_aliases_and_is_copied(self):
        limit = TenantLimit(1, 1, 60, 1)
        for bad in ({}, [], {None: limit}, {"a:b": limit}, {"a/b": limit},
                    {"a " : limit}, {"a" * 65: limit}, {"alpha": {}},
                    {f"tenant-{index}": limit for index in range(129)}):
            with self.subTest(config=bad), self.assertRaises(ValueError):
                AdmissionGate(1, 1, tenant_limits=bad)
        configured = {"alpha": limit}
        gate = AdmissionGate(1, 1, tenant_limits=configured)
        configured.clear()
        snapshot = gate.snapshot()
        self.assertEqual(set(snapshot["tenants"]), {"alpha"})
        snapshot["tenants"]["alpha"]["reserved"] = 100
        self.assertEqual(gate.snapshot()["tenants"]["alpha"]["reserved"], 0)

    def test_retry_hint_is_only_an_integer_rate_deficit(self):
        for code, hint in (("overload", 1), ("tenant_capacity", 1),
                           ("service_stopping", 1), ("rate_limited", 0),
                           ("rate_limited", True), ("rate_limited", 0.5)):
            with self.subTest(code=code, hint=hint), self.assertRaises(ValueError):
                AdmissionRejected(code, retry_after_s=hint)


if __name__ == "__main__":
    unittest.main()
