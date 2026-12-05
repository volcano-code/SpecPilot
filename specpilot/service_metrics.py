"""Bounded, in-process Prometheus exposition for the service gateway.

Only configured tenant aliases and fixed outcome/lifecycle names become labels.
The renderer reads an in-memory ``Gateway.status()`` snapshot; it never reads a
journal, opens a file, probes the upstream, or imports an optional dependency.
These are gateway admission and HTTP-lifetime metrics, not engine/GPU metrics.
"""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import islice
import math
import re


CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
REQUEST_LATENCY_BUCKETS = (.005, .01, .025, .05, .1, .25, .5, 1., 2.5, 5.,
                           10., 30., 60., 300., 3600.)
TERMINAL_OUTCOMES = (
    "completed", "admission_rejected", "quota_rejected", "client_queue_timeout",
    "invalid_request", "service_unavailable", "http_error", "protocol_error",
    "incomplete_stream", "timeout", "network_error", "cancelled", "internal_error",
)
_LIFECYCLE_STATES = ("starting", "running", "draining", "closed", "failed")
_TENANT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_MAX_TENANTS = 128
_MAX_INTEGER = 2**63 - 1
_PREFIX = "specpilot_service_"
_SERVICE_COUNTERS = (
    "requests_seen", "requests_completed", "requests_failed", "overload",
    "invalid_request", "deadline_exceeded", "client_disconnected", "cancelled",
    "upstream_failed", "recording_failures", "cleanup_failures",
    "tenant_capacity", "rate_limited",
)
_ADMISSION_COUNTERS = (
    "reserved", "admitted", "released", "expired_waiters", "cancelled_waiters",
    "rejected_overload", "rejected_stopping", "rejected_expired",
    "rejected_tenant_capacity", "rejected_rate_limited",
)
_ADMISSION_GAUGES = (
    "active", "queued", "live_tickets", "max_active", "max_queued",
    "peak_active", "peak_queued",
)
_ACCESS_COUNTERS = (
    "authentication_failed", "authorization_failed", "authenticated_generation",
    "authenticated_status", "authenticated_metrics",
)


def _mapping(value):
    if not isinstance(value, Mapping):
        raise ValueError("Metrics status requires an object")
    return value


def _integer(value):
    # Counters and admission values are integers in Gateway.status(). Reject
    # bools, floats (including NaN), and strings before any formatting occurs.
    if type(value) is not int or not 0 <= value <= _MAX_INTEGER:
        raise ValueError("Metrics counts must be bounded nonnegative integers")
    return value


def _labels(tenant_id=None, *, outcome=None, le=None, state=None):
    labels = []
    if tenant_id is not None:
        labels.append(f'tenant_id="{tenant_id}"')
    if outcome is not None:
        labels.append(f'outcome="{outcome}"')
    if le is not None:
        labels.append(f'le="{le}"')
    if state is not None:
        labels.append(f'state="{state}"')
    return "{" + ",".join(labels) + "}" if labels else ""


@dataclass(slots=True)
class _Histogram:
    count: int = 0
    total: float = 0.0
    # Store disjoint bins, including overflow, and render cumulative buckets.
    bins: list[int] = field(default_factory=lambda: [0] * (len(REQUEST_LATENCY_BUCKETS) + 1))


class ServiceMetrics:
    """Fixed-size aggregate metrics owned by the gateway's single event loop.

    ``observe_request`` must be called exactly once by the terminal request
    finalizer after upstream/downstream outcome precedence, audit recording error
    classification and cleanup. Recording failures export ``internal_error`` to
    match the failed-request counter even if successful HTTP bytes were delivered. Its
    duration is the nonnegative difference between finalization time and the
    generation request's original monotonic dispatch time. It includes body
    processing, admission waiting, streaming/backpressure and finalization.
    The callback does not require a successfully committed journal terminal.
    Authentication/authorization failures that never enter the request owner
    are represented only by access counters, not the latency histogram.

    Only the 13 terminal outcomes produced by Gateway._finish_request are
    accepted. A configured tenant is required in tenant mode; local mode uses
    ``None``. Each tenant observation also updates the global histogram. No
    request identifiers, samples, payloads, URLs or credentials are retained.
    All mutation and rendering are synchronous; this is not a shared-worker
    registry. Restarting the process resets its cumulative metrics.
    """

    def __init__(self, tenant_ids=()):
        if isinstance(tenant_ids, (str, bytes)):
            raise ValueError("Metrics tenants must be a collection of configured aliases")
        try:
            aliases = tuple(islice(iter(tenant_ids), _MAX_TENANTS + 1))
        except TypeError:
            raise ValueError("Metrics tenants must be a collection of configured aliases") from None
        if len(aliases) > _MAX_TENANTS:
            raise ValueError("Metrics supports at most 128 configured tenants")
        if any(type(alias) is not str or _TENANT_ID.fullmatch(alias) is None for alias in aliases):
            raise ValueError("Metrics tenant_id must be a bounded ASCII alias")
        if len(set(aliases)) != len(aliases):
            raise ValueError("Metrics tenant aliases must be unique")
        self._tenant_ids = tuple(sorted(aliases))
        self._histograms = {
            alias: {outcome: _Histogram() for outcome in TERMINAL_OUTCOMES}
            for alias in (None, *self._tenant_ids)
        }

    def observe_request(self, outcome, elapsed_s, tenant_id=None):
        """Record one resolved terminal; invalid input leaves every bin intact."""
        if type(outcome) is not str or outcome not in TERMINAL_OUTCOMES:
            raise ValueError("Metrics outcome must be a fixed terminal outcome")
        if self._tenant_ids:
            if type(tenant_id) is not str or tenant_id not in self._histograms:
                raise ValueError("Metrics tenant_id must identify a configured tenant")
        elif tenant_id is not None:
            raise ValueError("Metrics tenant_id requires configured tenants")
        try:
            valid = type(elapsed_s) in (int, float) and math.isfinite(elapsed_s) and elapsed_s >= 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("Metrics duration must be finite nonnegative seconds")
        elapsed_s = float(elapsed_s)
        targets = [self._histograms[None][outcome]]
        if tenant_id is not None:
            targets.append(self._histograms[tenant_id][outcome])
        totals = [histogram.total + elapsed_s for histogram in targets]
        if any(not math.isfinite(total) for total in totals):
            raise ValueError("Metrics duration sum must remain finite")
        index = bisect_left(REQUEST_LATENCY_BUCKETS, elapsed_s)
        for histogram, total in zip(targets, totals):
            histogram.total = total
            histogram.count += 1
            histogram.bins[index] += 1

    def _scopes(self, status):
        admission = _mapping(status.get("admission"))
        counters = _mapping(status.get("counters"))
        tenant_admission = _mapping(admission.get("tenants", {}))
        tenant_counters = _mapping(status.get("tenant_counters", {}))
        for tenants in (tenant_admission, tenant_counters):
            if len(tenants) != len(self._tenant_ids) or any(
                    alias not in tenants for alias in self._tenant_ids):
                raise ValueError("Metrics status tenants must match configured aliases")
        return [(None, counters, admission), *(
            (alias, _mapping(tenant_counters[alias]), _mapping(tenant_admission[alias]))
            for alias in self._tenant_ids)]

    def render(self, status) -> bytes:
        """Render fixed Prometheus families from a current public status object.

        Unknown metadata/counter names are ignored. Tenant collections must
        exactly match configured aliases. Invalid known numeric values or
        lifecycle states are rejected without echoing supplied values.
        """
        status = _mapping(status)
        state = status.get("status")
        if type(state) is not str or state not in _LIFECYCLE_STATES:
            raise ValueError("Metrics lifecycle must be a fixed gateway state")
        scopes = self._scopes(status)
        accepting = scopes[0][2].get("accepting")
        if type(accepting) is not bool:
            raise ValueError("Metrics admission accepting must be a boolean")
        lines = []

        def family(suffix, kind, description, samples):
            name = _PREFIX + suffix
            lines.extend((f"# HELP {name} {description}", f"# TYPE {name} {kind}"))
            lines.extend(f"{name}{labels} {value}" for labels, value in samples)

        def scoped_family(suffix, kind, description, samples):
            # Separate families prevent sum/rate queries from counting both
            # an aggregate and the tenant observations that compose it.
            family(suffix, kind, description, [("", samples[0][1])])
            if self._tenant_ids:
                family("tenant_" + suffix, kind, description,
                       [(_labels(alias), value) for alias, value in samples[1:]])

        family("ready", "gauge", "Whether gateway admission is ready; no upstream probe.",
               [("", int(state == "running" and accepting))])
        family("lifecycle", "gauge", "Current gateway lifecycle state, one-hot encoded.",
               [(_labels(state=value), int(state == value)) for value in _LIFECYCLE_STATES])
        family("admission_accepting", "gauge", "Whether gateway admission accepts reservations.",
               [("", int(accepting))])
        for field_name in _SERVICE_COUNTERS:
            scoped_family(field_name + "_total", "counter", "Cumulative gateway " + field_name + ".",
                          [(alias, _integer(counters.get(field_name, 0)))
                           for alias, counters, _ in scopes])
        for field_name in _ADMISSION_COUNTERS:
            scoped_family("admission_" + field_name + "_total", "counter",
                          "Cumulative gateway admission " + field_name + ".",
                          [(alias, _integer(admission.get(field_name, 0)))
                           for alias, _, admission in scopes])
        for field_name in _ADMISSION_GAUGES:
            scoped_family("admission_" + field_name, "gauge", "Gateway admission " + field_name + ".",
                          [(alias, _integer(admission.get(field_name, 0)))
                           for alias, _, admission in scopes])
        scoped_family("admission_max_live_tickets", "gauge", "Maximum active plus queued gateway tickets.",
                      [(alias, _integer(_integer(admission.get("max_active"))
                                        + _integer(admission.get("max_queued"))))
                       for alias, _, admission in scopes])
        for field_name in ("requests_per_minute", "burst"):
            if self._tenant_ids:
                family("tenant_admission_" + field_name, "gauge", "Configured tenant " + field_name + ".",
                       [(_labels(alias), _integer(admission.get(field_name)))
                        for alias, _, admission in scopes[1:]])
        access = _mapping(_mapping(status.get("access", {})).get("counters", {}))
        for field_name in _ACCESS_COUNTERS:
            family("access_" + field_name + "_total", "counter",
                   "Cumulative gateway access " + field_name + ".",
                   [("", _integer(access.get(field_name, 0)))])
        bounds = [format(bound, "g") for bound in REQUEST_LATENCY_BUCKETS] + ["+Inf"]
        for suffix, aliases in (("", (None,)), ("tenant_", self._tenant_ids)):
            if not aliases:
                continue
            name = _PREFIX + suffix + "request_duration_seconds"
            lines.extend((f"# HELP {name} Terminal generation request lifetime including admission and cleanup.",
                          f"# TYPE {name} histogram"))
            for alias in aliases:
                for outcome in TERMINAL_OUTCOMES:
                    histogram = self._histograms[alias][outcome]
                    cumulative = 0
                    for bound, count in zip(bounds, histogram.bins):
                        cumulative += count
                        lines.append(f"{name}_bucket{_labels(alias, outcome=outcome, le=bound)} {cumulative}")
                    labels = _labels(alias, outcome=outcome)
                    lines.extend((f"{name}_count{labels} {histogram.count}",
                                  f"{name}_sum{labels} {histogram.total!r}"))
        return ("\n".join(lines) + "\n").encode("ascii")
