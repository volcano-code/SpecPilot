"""Concurrency, cancellation and expiry contracts for the gateway capacity gate."""
import asyncio
import math
import unittest
from unittest.mock import patch

from specpilot.admission import AdmissionExpired, AdmissionGate, AdmissionRejected


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    def deadline(self, delay=10):
        return asyncio.get_running_loop().time() + delay

    async def test_immediate_admission_and_bounded_overload(self):
        gate = AdmissionGate(2, 1)
        first, second, third = [gate.reserve(str(i), self.deadline()) for i in range(3)]
        self.assertIs(await first.wait(), first)
        self.assertIs(await second.wait(), second)
        self.assertEqual(third.state, "queued")
        self.assertFalse(third.ready.done())
        with self.assertRaises(AdmissionRejected) as caught:
            gate.reserve("overload", self.deadline())
        self.assertEqual(caught.exception.code, "overload")
        self.assertEqual(gate.snapshot()["live_tickets"], 3)
        gate.release(first)
        self.assertIs(await third.wait(), third)
        self.assertEqual(third.state, "active")
        gate.release(second)
        gate.release(third)
        self.assertEqual(gate.snapshot()["live_tickets"], 0)

    async def test_zero_queue_rejects_without_retaining_offers(self):
        gate = AdmissionGate(1, 0)
        ticket = gate.reserve("one", self.deadline())
        for index in range(100):
            with self.assertRaises(AdmissionRejected):
                gate.reserve(f"rejected-{index}", self.deadline())
        self.assertEqual(gate.snapshot()["queued"], 0)
        self.assertEqual(gate.snapshot()["live_tickets"], 1)
        self.assertEqual(gate.snapshot()["rejected_overload"], 100)
        gate.release(ticket)

    async def test_cancelled_middle_waiter_preserves_fifo(self):
        gate = AdmissionGate(1, 3)
        active, first, cancelled, last = [gate.reserve(str(i), self.deadline()) for i in range(4)]
        gate.release(cancelled)
        gate.release(active)
        self.assertEqual(first.state, "active")
        self.assertEqual(last.state, "queued")
        gate.release(first)
        self.assertIs(await last.wait(), last)
        self.assertTrue(cancelled.ready.cancelled())
        gate.release(last)
        self.assertEqual(gate.snapshot()["admitted"], 3)

    async def test_expired_waiter_never_becomes_active(self):
        gate = AdmissionGate(1, 2)
        loop = asyncio.get_running_loop()
        clock = [loop.time()]
        with patch.object(loop, "time", side_effect=lambda: clock[0]):
            active = gate.reserve("active", self.deadline())
            expired = gate.reserve("expired", self.deadline(1))
            survivor = gate.reserve("survivor", self.deadline())
            clock[0] += 2
            gate.release(active)
        with self.assertRaises(AdmissionExpired):
            await expired.wait()
        self.assertIsNone(expired.admitted_at)
        self.assertEqual(expired.state, "released")
        self.assertIs(await survivor.wait(), survivor)
        self.assertEqual(gate.snapshot()["expired_waiters"], 1)
        gate.release(survivor)

    async def test_non_head_expiry_frees_queue_capacity_for_new_offer(self):
        gate = AdmissionGate(1, 2)
        loop = asyncio.get_running_loop()
        clock = [loop.time()]
        with patch.object(loop, "time", side_effect=lambda: clock[0]):
            active = gate.reserve("active", self.deadline())
            first = gate.reserve("first", self.deadline())
            expired = gate.reserve("expired", self.deadline(1))
            clock[0] += 2
            last = gate.reserve("last", self.deadline())
        self.assertEqual(last.state, "queued")
        self.assertEqual(expired.state, "released")
        with self.assertRaises(AdmissionExpired):
            await expired.wait()
        gate.release(active)
        self.assertEqual(first.state, "active")
        self.assertEqual(last.state, "queued")
        gate.release(first)
        gate.release(last)

    async def test_owner_cancellation_releases_queued_capacity(self):
        gate = AdmissionGate(1, 1)
        active = gate.reserve("active", self.deadline())
        entered = asyncio.Event()
        tickets = []

        async def owner():
            ticket = gate.reserve("cancelled", self.deadline())
            tickets.append(ticket)
            try:
                entered.set()
                await ticket.wait()
            finally:
                gate.release(ticket)

        task = asyncio.create_task(owner())
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(tickets[0].state, "released")
        self.assertEqual(gate.snapshot()["queued"], 0)
        replacement = gate.reserve("replacement", self.deadline())
        gate.release(active)
        self.assertIs(await replacement.wait(), replacement)
        gate.release(replacement)

    async def test_cancel_after_grant_before_owner_resumes_does_not_leak(self):
        gate = AdmissionGate(1, 1)
        active = gate.reserve("active", self.deadline())
        entered = asyncio.Event()
        tickets = []

        async def owner():
            ticket = gate.reserve("next", self.deadline())
            tickets.append(ticket)
            try:
                entered.set()
                await ticket.wait()
            finally:
                gate.release(ticket)

        task = asyncio.create_task(owner())
        await entered.wait()
        gate.release(active)
        self.assertEqual(tickets[0].state, "active")
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(gate.snapshot()["live_tickets"], 0)
        self.assertEqual(gate.snapshot()["active"], 0)

    async def test_direct_ready_cancellation_is_pruned_without_fifo_block(self):
        gate = AdmissionGate(1, 2)
        active, first, second = [gate.reserve(str(i), self.deadline()) for i in range(3)]
        first.ready.cancel()
        gate.release(active)
        self.assertEqual(first.state, "released")
        self.assertIs(await second.wait(), second)
        gate.release(second)

    async def test_stop_rejects_queued_and_new_without_releasing_active_owner(self):
        gate = AdmissionGate(1, 2)
        active, first, second = [gate.reserve(str(i), self.deadline()) for i in range(3)]
        gate.stop()
        gate.stop()
        for ticket in (first, second):
            with self.assertRaises(AdmissionRejected) as caught:
                await ticket.wait()
            self.assertEqual(caught.exception.code, "service_stopping")
            self.assertIsNone(ticket.admitted_at)
        self.assertFalse(gate.snapshot()["accepting"])
        self.assertEqual(gate.snapshot()["active"], 1)
        with self.assertRaises(AdmissionRejected) as caught:
            gate.reserve("new", self.deadline())
        self.assertEqual(caught.exception.code, "service_stopping")
        gate.release(active)
        self.assertEqual(gate.snapshot()["live_tickets"], 0)

    async def test_release_is_idempotent_and_foreign_ticket_rejected(self):
        gate, foreign = AdmissionGate(1, 0), AdmissionGate(1, 0)
        own = gate.reserve("own", self.deadline())
        other = foreign.reserve("other", self.deadline())
        with self.assertRaises(ValueError):
            gate.release(other)
        gate.release(own)
        gate.release(own)
        self.assertEqual(gate.snapshot()["released"], 1)
        foreign.release(other)

    async def test_expired_input_and_bad_limits_never_reserve(self):
        for active, queued in ((0, 0), (-1, 1), (True, 1), (1, -1), (1, True), (1.5, 0)):
            with self.subTest(active=active, queued=queued), self.assertRaises(ValueError):
                AdmissionGate(active, queued)
        gate = AdmissionGate(1, 1)
        for deadline in (True, None, "10", math.nan, math.inf, -math.inf, 10**1000):
            with self.subTest(deadline=deadline), self.assertRaises(ValueError):
                gate.reserve("x", deadline)
        with self.assertRaises(AdmissionExpired):
            gate.reserve("past", self.deadline(-1))
        self.assertEqual(gate.snapshot()["reserved"], 0)
        self.assertEqual(gate.snapshot()["live_tickets"], 0)

    async def test_duplicate_live_identity_does_not_replace_ownership(self):
        gate = AdmissionGate(1, 1)
        ticket = gate.reserve("same", self.deadline())
        with self.assertRaises(ValueError):
            gate.reserve("same", self.deadline())
        gate.release(ticket)
        replacement = gate.reserve("same", self.deadline())
        self.assertIsNot(replacement, ticket)
        gate.release(replacement)

    async def test_concurrent_owners_never_exceed_limits_and_release_all(self):
        gate = AdmissionGate(3, 10)
        proceed = asyncio.Event()
        in_use = peak = 0
        order = []

        async def owner(index):
            nonlocal in_use, peak
            try:
                ticket = gate.reserve(str(index), self.deadline())
            except AdmissionRejected:
                return "rejected"
            try:
                await ticket.wait()
                in_use += 1
                peak = max(peak, in_use)
                order.append(index)
                await proceed.wait()
                await asyncio.sleep(0)
                in_use -= 1
                return "completed"
            finally:
                gate.release(ticket)

        tasks = [asyncio.create_task(owner(i)) for i in range(50)]
        await asyncio.sleep(0)
        self.assertEqual(gate.snapshot()["active"], 3)
        self.assertEqual(gate.snapshot()["queued"], 10)
        proceed.set()
        outcomes = await asyncio.gather(*tasks)
        self.assertEqual(outcomes.count("completed"), 13)
        self.assertEqual(outcomes.count("rejected"), 37)
        self.assertEqual(order, list(range(13)))
        self.assertEqual(peak, 3)
        self.assertEqual(gate.snapshot()["live_tickets"], 0)
        self.assertEqual(gate.snapshot()["reserved"], gate.snapshot()["released"])

    async def test_different_event_loop_cannot_mutate_bound_gate(self):
        gate = AdmissionGate(1, 0)
        ticket = gate.reserve("original", self.deadline())

        def other_loop():
            async def attempt():
                with self.assertRaisesRegex(RuntimeError, "another event loop"):
                    gate.release(ticket)
            asyncio.run(attempt())

        await asyncio.to_thread(other_loop)
        self.assertEqual(ticket.state, "active")
        gate.release(ticket)


if __name__ == "__main__":
    unittest.main()
