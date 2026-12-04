"""A bounded, single-event-loop admission queue for gateway request owners.

Admission covers the lifetime of the gateway request, including request-body
processing and downstream backpressure. It is not the engine's GPU scheduler.
Owners must release their ticket in a finally block after their resources close.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
import math


class AdmissionRejected(RuntimeError):
    """The request was not reserved; codes contain no request payload."""

    def __init__(self, code: str):
        if code not in {"overload", "service_stopping"}:
            raise ValueError("invalid admission rejection code")
        self.code = code
        super().__init__(code)


class AdmissionExpired(TimeoutError):
    """An unadmitted request exhausted its absolute request deadline."""

    code = "deadline_exceeded"


@dataclass(eq=False, slots=True)
class Ticket:
    request_id: str
    deadline: float
    queued_at: float
    ready: asyncio.Future
    state: str = "queued"
    admitted_at: float | None = None
    _owner: object = field(default=None, repr=False)

    async def wait(self) -> "Ticket":
        """Wait for admission without letting task cancellation cancel ready.

        The caller owns the absolute timeout and must release even if it is
        cancelled just after ready becomes successful.
        """
        return await asyncio.shield(self.ready)


class AdmissionGate:
    """FIFO admission with at most max_active + max_queued retained tickets.

    Mutations are synchronous so no transition yields partway through. The gate
    lazily binds to one asyncio loop; it must not be shared between workers.
    Deadlines are the owning loop's absolute monotonic time. No timer or task is
    created for a queued request: callers own waiting and timeout cancellation.
    """

    def __init__(self, max_active: int, max_queued: int):
        if type(max_active) is not int or max_active < 1:
            raise ValueError("max_active must be a positive integer")
        if type(max_queued) is not int or max_queued < 0:
            raise ValueError("max_queued must be a nonnegative integer")
        self.max_active, self.max_queued = max_active, max_queued
        self._loop = None
        self._accepting = True
        self._active: dict[str, Ticket] = {}
        self._queued: OrderedDict[str, Ticket] = OrderedDict()
        self._counts = dict(reserved=0, admitted=0, released=0, expired_waiters=0,
                            cancelled_waiters=0, rejected_overload=0,
                            rejected_stopping=0, rejected_expired=0,
                            peak_active=0, peak_queued=0)

    def _bind(self):
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("AdmissionGate belongs to another event loop")
        return loop

    @staticmethod
    def _observe_exception(future):
        # The owner still receives the exception when awaiting ready. Retrieving
        # it here prevents a diagnostic warning when disconnect wins the race.
        if not future.cancelled():
            future.exception()

    def _release_waiter(self, ticket, *, error=None, cancelled=False):
        self._queued.pop(ticket.request_id, None)
        ticket.state = "released"
        self._counts["released"] += 1
        if cancelled:
            self._counts["cancelled_waiters"] += 1
        if error is not None and not ticket.ready.done():
            ticket.ready.set_exception(error)
        elif not ticket.ready.done():
            ticket.ready.cancel()

    def _prune_waiters(self, now):
        # Expiry is not necessarily ordered: each request has its own budget.
        for ticket in list(self._queued.values()):
            if ticket.ready.cancelled():
                self._release_waiter(ticket, cancelled=True)
            elif ticket.deadline <= now:
                self._counts["expired_waiters"] += 1
                self._release_waiter(ticket, error=AdmissionExpired("request deadline exceeded"))

    def _admit(self, ticket, now):
        self._queued.pop(ticket.request_id, None)
        self._active[ticket.request_id] = ticket
        ticket.state, ticket.admitted_at = "active", now
        self._counts["admitted"] += 1
        self._counts["peak_active"] = max(self._counts["peak_active"], len(self._active))
        ticket.ready.set_result(ticket)

    def _promote(self, now):
        self._prune_waiters(now)
        while self._accepting and self._queued and len(self._active) < self.max_active:
            ticket = next(iter(self._queued.values()))
            # Re-sample because pruning a large bounded queue consumes time.
            now = self._loop.time()
            if ticket.deadline <= now:
                self._counts["expired_waiters"] += 1
                self._release_waiter(ticket, error=AdmissionExpired("request deadline exceeded"))
                continue
            if ticket.ready.cancelled():
                self._release_waiter(ticket, cancelled=True)
                continue
            self._admit(ticket, now)

    def reserve(self, request_id: str, deadline: float) -> Ticket:
        loop = self._bind()
        if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
            raise ValueError("request_id must be a bounded nonempty string")
        try:
            valid_deadline = type(deadline) in (int, float) and math.isfinite(deadline)
        except OverflowError:
            valid_deadline = False
        if not valid_deadline:
            raise ValueError("deadline must be a finite absolute loop time")
        if request_id in self._active or request_id in self._queued:
            raise ValueError("request_id already has a live ticket")
        if not self._accepting:
            self._counts["rejected_stopping"] += 1
            raise AdmissionRejected("service_stopping")
        now = loop.time()
        if deadline <= now:
            self._counts["rejected_expired"] += 1
            raise AdmissionExpired("request deadline exceeded")
        self._promote(now)
        if len(self._active) >= self.max_active and len(self._queued) >= self.max_queued:
            self._counts["rejected_overload"] += 1
            raise AdmissionRejected("overload")
        ready = loop.create_future()
        ready.add_done_callback(self._observe_exception)
        ticket = Ticket(request_id, float(deadline), loop.time(), ready, _owner=self)
        self._counts["reserved"] += 1
        if len(self._active) < self.max_active:
            # reserve may follow expensive pruning; never grant a stale budget.
            now = loop.time()
            if ticket.deadline <= now:
                self._counts["rejected_expired"] += 1
                self._counts["released"] += 1
                ticket.state = "released"
                ready.cancel()
                raise AdmissionExpired("request deadline exceeded")
            self._admit(ticket, now)
        else:
            self._queued[request_id] = ticket
            self._counts["peak_queued"] = max(self._counts["peak_queued"], len(self._queued))
        return ticket

    def release(self, ticket: Ticket) -> None:
        loop = self._bind()
        if not isinstance(ticket, Ticket) or ticket._owner is not self:
            raise ValueError("ticket belongs to another admission gate")
        if ticket.state == "released":
            return
        if ticket.state == "active":
            if self._active.get(ticket.request_id) is not ticket:
                raise RuntimeError("invalid active ticket ownership")
            del self._active[ticket.request_id]
            ticket.state = "released"
            self._counts["released"] += 1
        elif ticket.state == "queued":
            if self._queued.get(ticket.request_id) is not ticket:
                raise RuntimeError("invalid queued ticket ownership")
            self._release_waiter(ticket, cancelled=True)
        else:
            raise RuntimeError("invalid admission ticket state")
        self._promote(loop.time())

    def stop(self) -> None:
        self._bind()
        if not self._accepting:
            return
        self._accepting = False
        for ticket in list(self._queued.values()):
            self._counts["rejected_stopping"] += 1
            self._release_waiter(ticket, error=AdmissionRejected("service_stopping"))

    def snapshot(self) -> dict:
        """Return current counters without retaining historical ticket objects."""
        return {"accepting": self._accepting, "max_active": self.max_active,
                "max_queued": self.max_queued, "active": len(self._active),
                "queued": len(self._queued), "live_tickets": len(self._active) + len(self._queued),
                **self._counts}
