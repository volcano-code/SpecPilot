"""A bounded, single-event-loop admission queue for gateway request owners.

Admission covers the lifetime of the gateway request, including request-body
processing and downstream backpressure. It is not the engine's GPU scheduler.
Owners must release their ticket in a finally block after their resources close.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import re


_TENANT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_MAX_TENANTS = 128


@dataclass(frozen=True, slots=True)
class TenantLimit:
    """Finite capacity and reservation-rate limits for a configured alias."""

    max_active: int
    max_queued: int
    requests_per_minute: int
    burst: int

    def __post_init__(self):
        for name, minimum, maximum in (("max_active", 1, 256),
                                        ("max_queued", 0, 4096),
                                        ("requests_per_minute", 1, 100000),
                                        ("burst", 1, 100000)):
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be an integer in {minimum}..{maximum}")


def _counters(*, tenants=False):
    result = dict(reserved=0, admitted=0, released=0, expired_waiters=0,
                  cancelled_waiters=0, rejected_overload=0,
                  rejected_stopping=0, rejected_expired=0,
                  peak_active=0, peak_queued=0)
    if tenants:
        result.update(rejected_tenant_capacity=0, rejected_rate_limited=0)
    return result


@dataclass(slots=True)
class _TenantState:
    limit: TenantLimit
    tokens: float
    refilled_at: float | None = None
    active: int = 0
    queued: int = 0
    counts: dict = field(default_factory=lambda: _counters(tenants=True))


class AdmissionRejected(RuntimeError):
    """The request was not reserved; codes contain no request payload."""

    def __init__(self, code: str, *, retry_after_s: int | None = None):
        if code not in {"overload", "service_stopping", "tenant_capacity", "rate_limited"}:
            raise ValueError("invalid admission rejection code")
        if retry_after_s is not None and (code != "rate_limited"
                or type(retry_after_s) is not int or retry_after_s < 1):
            raise ValueError("retry_after_s requires a rate limit and positive integer seconds")
        self.code = code
        self.retry_after_s = retry_after_s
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
    tenant_id: str | None = None

    async def wait(self) -> "Ticket":
        """Wait for admission without letting task cancellation cancel ready.

        The caller owns the absolute timeout and must release even if it is
        cancelled just after ready becomes successful.
        """
        return await asyncio.shield(self.ready)


class AdmissionGate:
    """Bounded admission with FIFO ordering among currently eligible requests.

    Mutations are synchronous so no transition yields partway through. The gate
    lazily binds to one asyncio loop; it must not be shared between workers.
    Deadlines are the owning loop's absolute monotonic time. No timer or task is
    created for a queued request: callers own waiting and timeout cancellation.
    With tenant limits, one atomic transition checks both capacity levels and a
    monotonic token bucket. A blocked tenant does not hold up another tenant.
    """

    def __init__(self, max_active: int, max_queued: int, *,
                 tenant_limits: Mapping[str, TenantLimit] | None = None):
        if type(max_active) is not int or max_active < 1:
            raise ValueError("max_active must be a positive integer")
        if type(max_queued) is not int or max_queued < 0:
            raise ValueError("max_queued must be a nonnegative integer")
        self.max_active, self.max_queued = max_active, max_queued
        self._loop = None
        self._accepting = True
        self._active: dict[str, Ticket] = {}
        self._queued: OrderedDict[str, Ticket] = OrderedDict()
        self._tenants = None
        if tenant_limits is not None:
            if not isinstance(tenant_limits, Mapping):
                raise ValueError("tenant_limits must be a mapping")
            limits = dict(tenant_limits)
            if not 1 <= len(limits) <= _MAX_TENANTS:
                raise ValueError("tenant_limits must contain 1..128 configured aliases")
            self._tenants = {}
            for tenant_id, limit in limits.items():
                if not isinstance(tenant_id, str) or _TENANT_ID.fullmatch(tenant_id) is None:
                    raise ValueError("tenant_id must be a bounded configured alias")
                if not isinstance(limit, TenantLimit):
                    raise ValueError("tenant_limits values must be TenantLimit instances")
                self._tenants[tenant_id] = _TenantState(limit, float(limit.burst))
        self._counts = _counters(tenants=self._tenants is not None)

    def _tenant(self, tenant_id):
        if self._tenants is None:
            if tenant_id is not None:
                raise ValueError("tenant_id requires configured tenant limits")
            return None
        if not isinstance(tenant_id, str) or tenant_id not in self._tenants:
            raise ValueError("tenant_id must identify a configured tenant")
        return self._tenants[tenant_id]

    def _count(self, name, tenant_id):
        self._counts[name] += 1
        if self._tenants is not None:
            self._tenants[tenant_id].counts[name] += 1

    @staticmethod
    def _refill(tenant, now):
        if tenant.refilled_at is not None:
            elapsed = max(0.0, now - tenant.refilled_at)
            tenant.tokens = min(float(tenant.limit.burst), tenant.tokens
                                + elapsed * (tenant.limit.requests_per_minute / 60.0))
            # A monotonic clock should not regress; retaining the high-water
            # mark also prevents a faulty clock from crediting time twice.
            now = max(now, tenant.refilled_at)
        tenant.refilled_at = now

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
        if self._tenants is not None:
            self._tenants[ticket.tenant_id].queued -= 1
        ticket.state = "released"
        self._count("released", ticket.tenant_id)
        if cancelled:
            self._count("cancelled_waiters", ticket.tenant_id)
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
                self._count("expired_waiters", ticket.tenant_id)
                self._release_waiter(ticket, error=AdmissionExpired("request deadline exceeded"))

    def _admit(self, ticket, now):
        was_queued = self._queued.pop(ticket.request_id, None) is not None
        self._active[ticket.request_id] = ticket
        ticket.state, ticket.admitted_at = "active", now
        self._count("admitted", ticket.tenant_id)
        self._counts["peak_active"] = max(self._counts["peak_active"], len(self._active))
        if self._tenants is not None:
            tenant = self._tenants[ticket.tenant_id]
            tenant.active += 1
            if was_queued:
                tenant.queued -= 1
            tenant.counts["peak_active"] = max(tenant.counts["peak_active"], tenant.active)
        ticket.ready.set_result(ticket)

    def _promote(self, now):
        self._prune_waiters(now)
        for ticket in list(self._queued.values()):
            if not self._accepting or len(self._active) >= self.max_active:
                break
            if self._tenants is not None:
                tenant = self._tenants[ticket.tenant_id]
                if tenant.active >= tenant.limit.max_active:
                    continue
            # Re-sample because pruning a large bounded queue consumes time.
            now = self._loop.time()
            if ticket.deadline <= now:
                self._count("expired_waiters", ticket.tenant_id)
                self._release_waiter(ticket, error=AdmissionExpired("request deadline exceeded"))
                continue
            if ticket.ready.cancelled():
                self._release_waiter(ticket, cancelled=True)
                continue
            self._admit(ticket, now)

    def reserve(self, request_id: str, deadline: float, *, tenant_id: str | None = None) -> Ticket:
        loop = self._bind()
        if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
            raise ValueError("request_id must be a bounded nonempty string")
        try:
            valid_deadline = type(deadline) in (int, float) and math.isfinite(deadline)
        except OverflowError:
            valid_deadline = False
        if not valid_deadline:
            raise ValueError("deadline must be a finite absolute loop time")
        tenant = self._tenant(tenant_id)
        if request_id in self._active or request_id in self._queued:
            raise ValueError("request_id already has a live ticket")
        if not self._accepting:
            self._count("rejected_stopping", tenant_id)
            raise AdmissionRejected("service_stopping")
        now = loop.time()
        if deadline <= now:
            self._count("rejected_expired", tenant_id)
            raise AdmissionExpired("request deadline exceeded")
        self._promote(now)
        can_admit = (len(self._active) < self.max_active
                     and (tenant is None or tenant.active < tenant.limit.max_active))
        if not can_admit:
            if tenant is not None and tenant.queued >= tenant.limit.max_queued:
                self._count("rejected_tenant_capacity", tenant_id)
                raise AdmissionRejected("tenant_capacity")
            if len(self._queued) >= self.max_queued:
                self._count("rejected_overload", tenant_id)
                raise AdmissionRejected("overload")
        if tenant is not None:
            now = loop.time()
            if deadline <= now:
                self._count("rejected_expired", tenant_id)
                raise AdmissionExpired("request deadline exceeded")
            self._refill(tenant, now)
            if tenant.tokens < 1.0:
                retry = math.ceil((1.0 - tenant.tokens) / (tenant.limit.requests_per_minute / 60.0))
                self._count("rejected_rate_limited", tenant_id)
                raise AdmissionRejected("rate_limited", retry_after_s=retry)
        ready = loop.create_future()
        ready.add_done_callback(self._observe_exception)
        ticket = Ticket(request_id, float(deadline), loop.time(), ready,
                        _owner=self, tenant_id=tenant_id)
        self._count("reserved", tenant_id)
        if can_admit or tenant is not None:
            # reserve may follow expensive pruning; never grant a stale budget.
            now = loop.time()
            if ticket.deadline <= now:
                self._count("rejected_expired", tenant_id)
                self._count("released", tenant_id)
                ticket.state = "released"
                ready.cancel()
                raise AdmissionExpired("request deadline exceeded")
        if tenant is not None:
            # No operation above awaits: capacity and the single debit are one
            # transition. A later cancellation or invalid body does not refund.
            tenant.tokens -= 1.0
        if can_admit:
            self._admit(ticket, now)
        else:
            self._queued[request_id] = ticket
            self._counts["peak_queued"] = max(self._counts["peak_queued"], len(self._queued))
            if tenant is not None:
                tenant.queued += 1
                tenant.counts["peak_queued"] = max(tenant.counts["peak_queued"], tenant.queued)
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
            if self._tenants is not None:
                self._tenants[ticket.tenant_id].active -= 1
            ticket.state = "released"
            self._count("released", ticket.tenant_id)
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
            self._count("rejected_stopping", ticket.tenant_id)
            self._release_waiter(ticket, error=AdmissionRejected("service_stopping"))

    def snapshot(self) -> dict:
        """Return current counters without retaining historical ticket objects."""
        result = {"accepting": self._accepting, "max_active": self.max_active,
                  "max_queued": self.max_queued, "active": len(self._active),
                  "queued": len(self._queued), "live_tickets": len(self._active) + len(self._queued),
                  **self._counts}
        if self._tenants is not None:
            result["tenants"] = {
                tenant_id: {"max_active": tenant.limit.max_active,
                            "max_queued": tenant.limit.max_queued,
                            "requests_per_minute": tenant.limit.requests_per_minute,
                            "burst": tenant.limit.burst, "active": tenant.active,
                            "queued": tenant.queued, "live_tickets": tenant.active + tenant.queued,
                            **tenant.counts}
                for tenant_id, tenant in self._tenants.items()}
        return result
