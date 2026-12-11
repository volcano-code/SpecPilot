"""Bounded evidence analysis for the CPU service deployment soak.

The collector owns the real monotonic clock and binds each public epoch to one
observed gateway process lifetime. This module validates the resulting numeric
evidence; it does not start containers, manufacture elapsed time, or establish
execution provenance. A short rehearsal can pass its own gate without satisfying
the two-hour gate. Resource limits are a declared engineering acceptance envelope,
not a proof that a service has no leaks or that a host is production ready.
"""
from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
import json
import math
from statistics import median


MAX_SAMPLES = 1024
MAX_SAMPLE_BYTES = 2 * 1024 * 1024
MAX_SAMPLE_GAP_S = 30.0
MAX_NORMAL_GAP_S = 30.0
_MAX_INTEGER = 2**63 - 1
_MIB = 1024 * 1024
_ROLES = ("gateway", "proxy", "prometheus", "grafana")
_GATEWAY_FIELDS = {"rss_bytes", "fd_count", "thread_count", "active", "queued",
                   "live_tickets", "uptime_s"}
_DISK_FIELDS = {"gateway_audit_bytes", "gateway_log_bytes", "prometheus_bytes", "grafana_bytes"}
_COUNTER_FIELDS = {"normal_completed", "normal_failed", "fault_cycles", "restarts",
                   "first_normal_elapsed_s", "last_normal_elapsed_s", "max_normal_gap_s"}
_PROFILES = {
    "two-hour": {"duration_s": 7200, "normal_completed_min": 6000,
                 "fault_cycles_min": 20, "restarts_min": 3,
                 "samples_per_epoch_min": 30, "epoch_observed_s_min": 300,
                 "warmup_s": 30, "median_window": 3},
    "rehearsal": {"duration_s": 180, "normal_completed_min": 120,
                  "fault_cycles_min": 4, "restarts_min": 1,
                  "samples_per_epoch_min": 3, "epoch_observed_s_min": 30,
                  "warmup_s": 0, "median_window": 1},
}
_LIMITS = {
    "gateway_peak": {"rss_bytes": 512 * _MIB, "fd_count": 128, "thread_count": 64},
    "gateway_median_growth": {"rss_bytes": 64 * _MIB, "fd_count": 16, "thread_count": 8},
    "container_memory_bytes": {"gateway": 1024 * _MIB, "proxy": 256 * _MIB,
                               "prometheus": 1024 * _MIB, "grafana": 1024 * _MIB},
    "container_pids": 256,
    "disk_bytes": {"gateway_audit_bytes": 256 * _MIB, "gateway_log_bytes": 64 * 1024,
                   "prometheus_bytes": 1024 * _MIB, "grafana_bytes": 256 * _MIB},
}


def profile_limits(profile):
    """Return an independent copy of the fixed evidence gate for a named run."""
    if type(profile) is not str or profile not in _PROFILES:
        raise ValueError("Soak profile must be rehearsal or two-hour")
    return deepcopy(_PROFILES[profile])


def resource_limits():
    """Return declared acceptance budgets, not automatically tuned baselines."""
    return deepcopy(_LIMITS)


def _integer(value, *, minimum=0, maximum=_MAX_INTEGER):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("Soak counts must be bounded nonnegative integers")
    return value


def _seconds(value):
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and 0 <= value <= _MAX_INTEGER
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("Soak times must be finite nonnegative seconds")
    return float(value)


def _object(value, fields):
    if type(value) is not dict or set(value) != fields:
        raise ValueError("Soak evidence has missing or unsupported fields")


def validate_sample(sample):
    """Validate one public numeric sample without echoing supplied values.

    ``gateway`` is the gateway process RSS, open-descriptor and thread snapshot,
    plus quiescent admission values. Optional ``containers`` records Linux cgroup
    v2 memory.current and pids.current for all four roles. ``disk`` counts logical
    regular-file bytes in the owned persistent state directories. It excludes
    Docker image layers, Docker's rotated stdout logs and host filesystem usage.
    Unknown fields are rejected so private paths, PIDs or credentials cannot be
    smuggled into an otherwise numeric resource artifact.
    """
    if type(sample) is not dict:
        raise ValueError("Soak sample must be an object")
    fields = {"elapsed_s", "epoch", "normal_completed", "gateway", "disk"}
    if "containers" in sample:
        fields.add("containers")
    _object(sample, fields)
    _seconds(sample["elapsed_s"])
    _integer(sample["epoch"], maximum=15)
    _integer(sample["normal_completed"])
    _object(sample["gateway"], _GATEWAY_FIELDS)
    for key, value in sample["gateway"].items():
        _seconds(value) if key == "uptime_s" else _integer(
            value, minimum=1 if key in ("rss_bytes", "fd_count", "thread_count") else 0)
    _object(sample["disk"], _DISK_FIELDS)
    for value in sample["disk"].values():
        _integer(value)
    if "containers" in sample:
        _object(sample["containers"], set(_ROLES))
        for role in _ROLES:
            _object(sample["containers"][role], {"memory_bytes", "pids"})
            for value in sample["containers"][role].values():
                _integer(value, minimum=1)
    return True


def _following(previous, sample):
    if previous is None:
        if sample["epoch"] != 0:
            raise ValueError("Soak epochs must start at zero")
        return
    delta = sample["elapsed_s"] - previous["elapsed_s"]
    if delta <= 0:
        raise ValueError("Soak sample time must strictly increase")
    if sample["epoch"] not in (previous["epoch"], previous["epoch"] + 1):
        raise ValueError("Soak epochs must remain ordered and contiguous")
    if sample["normal_completed"] < previous["normal_completed"]:
        raise ValueError("Soak completion count cannot decrease across restarts")
    if ("containers" in sample) != ("containers" in previous):
        raise ValueError("Soak container measurements cannot disappear")
    if sample["epoch"] == previous["epoch"]:
        uptime_delta = sample["gateway"]["uptime_s"] - previous["gateway"]["uptime_s"]
        if uptime_delta < 0 or abs(uptime_delta - delta) > 10:
            raise ValueError("Soak process uptime must agree with the continuous clock")


def absolute_budget_checks(sample):
    """Check one idle sample so the real runner can stop at the first excess.

    The runner retains the bounded, validated failing sample before it tears down
    owned containers. These are observations at the sampling cadence, not cgroup
    enforcement or filesystem quotas; collection latency can overshoot a budget.
    Missing cgroup data remains an explicit failed check rather than zero usage.
    """
    validate_sample(sample)
    containers_present = "containers" in sample
    return {
        "gateway_idle_between_exercises": all(sample["gateway"][key] == 0
                                               for key in ("active", "queued", "live_tickets")),
        "gateway_absolute_resources_within_budget": all(sample["gateway"][field] <= limit
                         for field, limit in _LIMITS["gateway_peak"].items()),
        "owned_state_within_disk_budgets": all(sample["disk"][field] <= limit
                                               for field, limit in _LIMITS["disk_bytes"].items()),
        "all_four_container_cgroups_observed": containers_present,
        "container_resources_within_budgets": containers_present and all(
            values["memory_bytes"] <= _LIMITS["container_memory_bytes"][role]
            and values["pids"] <= _LIMITS["container_pids"]
            for role, values in sample.get("containers", {}).items()),
    }


class BoundedSamples:
    """Own a finite, detached sequence of validated public numeric samples.

    Appending is atomic on malformed input or budget exhaustion. Byte accounting
    uses compact UTF-8 JSONL including its newline; callers may write those same
    values as the retained resource artifact. No eviction or silent truncation is
    permitted because either would erase early growth evidence.
    """

    def __init__(self, *, max_samples=MAX_SAMPLES, max_bytes=MAX_SAMPLE_BYTES):
        _integer(max_samples, minimum=1, maximum=MAX_SAMPLES)
        _integer(max_bytes, minimum=1, maximum=MAX_SAMPLE_BYTES)
        self._max_samples, self._max_bytes = max_samples, max_bytes
        self._samples = []
        self._bytes = 0

    def append(self, sample):
        validate_sample(sample)
        _following(self._samples[-1] if self._samples else None, sample)
        raw = json.dumps(sample, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        if len(self._samples) >= self._max_samples or self._bytes + len(raw) > self._max_bytes:
            raise ValueError("Soak resource evidence budget exhausted")
        self._samples.append(json.loads(raw))
        self._bytes += len(raw)

    @property
    def samples(self):
        return deepcopy(self._samples)

    @property
    def bytes_written(self):
        return self._bytes


def _counters(value, duration_s):
    if type(value) is not dict or set(value) not in (_COUNTER_FIELDS, _COUNTER_FIELDS | {"monitoring_checks"}):
        raise ValueError("Soak counters have missing or unsupported fields")
    for key in ("normal_completed", "normal_failed", "fault_cycles", "restarts"):
        _integer(value[key])
    if "monitoring_checks" in value:
        _integer(value["monitoring_checks"])
    _seconds(value["max_normal_gap_s"])
    first, last = value["first_normal_elapsed_s"], value["last_normal_elapsed_s"]
    if value["normal_completed"] == 0:
        if first is not None or last is not None:
            raise ValueError("An empty soak cannot report normal completion times")
    else:
        if not 0 <= _seconds(first) <= _seconds(last) <= duration_s:
            raise ValueError("Soak completions must occur within the measured interval")


def _epoch_window(epoch, rows, plan):
    warm = [row for row in rows if row["elapsed_s"] - rows[0]["elapsed_s"] >= plan["warmup_s"]]
    width = plan["median_window"]
    observed_duration = rows[-1]["elapsed_s"] - rows[0]["elapsed_s"]
    sufficient = (len(rows) >= plan["samples_per_epoch_min"] and len(warm) >= 2 * width
                  and observed_duration >= plan["epoch_observed_s_min"])
    values = {}
    for field, limit in _LIMITS["gateway_median_growth"].items():
        baseline = median(row["gateway"][field] for row in warm[:width]) if warm else None
        final = median(row["gateway"][field] for row in warm[-width:]) if warm else None
        growth = final - baseline if warm else None
        values[field] = {"first_window_median": baseline, "last_window_median": final,
                         "growth": growth, "growth_limit": limit,
                         "within_envelope": sufficient and growth <= limit}
    return {"epoch": epoch, "sample_count": len(rows), "observed_duration_s": observed_duration,
            "warmup_s": plan["warmup_s"], "median_window_samples": width,
            "sufficient_samples": sufficient, "resources": values,
            "growth_within_envelope": sufficient and all(value["within_envelope"] for value in values.values())}


def evaluate_soak(samples: Iterable[dict], *, profile, duration_s, counters):
    """Recompute the fixed gate from bounded, ordered execution evidence.

    The runner supplies normal-request completion timings from successful, fully
    consumed verified-TLS responses. ``max_normal_gap_s`` is the largest adjacent
    completion gap; start/end coverage is checked independently here. The clock
    must continue through faults, restart, capture auditing and resource sampling.
    Cumulative counters in samples never reset when the process epoch changes.
    """
    plan = profile_limits(profile)
    duration_s = _seconds(duration_s)
    _counters(counters, duration_s)
    evidence = BoundedSamples()
    try:
        iterator = iter(samples)
    except TypeError:
        raise ValueError("Soak evidence must be an iterable of samples") from None
    for row in iterator:
        evidence.append(row)
    rows = evidence.samples
    if rows and rows[-1]["elapsed_s"] > duration_s:
        raise ValueError("Soak samples cannot follow the measured end")

    checks = []
    def check(name, passed):
        checks.append({"name": name, "passed": bool(passed)})

    check("requested_duration_measured", plan["duration_s"] <= duration_s <= plan["duration_s"] + 60)
    check("normal_load_completed", counters["normal_completed"] >= plan["normal_completed_min"])
    check("normal_load_has_no_failures", counters["normal_failed"] == 0)
    check("periodic_fault_cycles_completed", counters["fault_cycles"] >= plan["fault_cycles_min"])
    check("periodic_restarts_completed", counters["restarts"] >= plan["restarts_min"])
    first, last = counters["first_normal_elapsed_s"], counters["last_normal_elapsed_s"]
    gaps = ([first, counters["max_normal_gap_s"], duration_s - last]
            if counters["normal_completed"] else [duration_s])
    largest_normal_gap = max(gaps)
    check("normal_load_covers_continuous_interval", counters["normal_completed"] > 0 and largest_normal_gap <= MAX_NORMAL_GAP_S)
    check("resource_samples_present", bool(rows))
    sample_gaps = ([rows[0]["elapsed_s"], *(right["elapsed_s"] - left["elapsed_s"]
                     for left, right in zip(rows, rows[1:])), duration_s - rows[-1]["elapsed_s"]]
                   if rows else [duration_s])
    largest_sample_gap = max(sample_gaps)
    check("resource_sampling_covers_continuous_interval", bool(rows) and largest_sample_gap <= MAX_SAMPLE_GAP_S)
    check("normal_completion_samples_reconcile", bool(rows) and rows[-1]["normal_completed"] == counters["normal_completed"]
          and all(row["normal_completed"] <= counters["normal_completed"] for row in rows))
    check("gateway_idle_between_exercises", bool(rows) and all(row["gateway"][key] == 0
          for row in rows for key in ("active", "queued", "live_tickets")))

    epochs = {}
    for row in rows:
        epochs.setdefault(row["epoch"], []).append(row)
    windows = [_epoch_window(epoch, values, plan) for epoch, values in epochs.items()]
    check("process_epochs_match_restarts", bool(rows) and len(epochs) == counters["restarts"] + 1)
    check("every_process_lifetime_has_growth_samples", bool(windows) and all(window["sufficient_samples"] for window in windows))
    check("per_lifetime_growth_within_declared_envelope", bool(windows) and all(window["growth_within_envelope"] for window in windows))
    gateway_peaks = {field: max((row["gateway"][field] for row in rows), default=0)
                     for field in _LIMITS["gateway_peak"]}
    check("gateway_absolute_resources_within_budget", bool(rows) and all(
          gateway_peaks[field] <= limit for field, limit in _LIMITS["gateway_peak"].items()))
    disk_peaks = {field: max((row["disk"][field] for row in rows), default=0) for field in _DISK_FIELDS}
    check("owned_state_within_disk_budgets", bool(rows) and all(
          disk_peaks[field] <= limit for field, limit in _LIMITS["disk_bytes"].items()))
    observed_containers = bool(rows) and all("containers" in row for row in rows)
    container_peaks = {role: {field: max((row["containers"][role][field] for row in rows), default=0)
                              for field in ("memory_bytes", "pids")} for role in _ROLES} if observed_containers else {}
    check("all_four_container_cgroups_observed", observed_containers)
    check("container_resources_within_budgets", observed_containers and all(
          values["memory_bytes"] <= _LIMITS["container_memory_bytes"][role]
          and values["pids"] <= _LIMITS["container_pids"] for role, values in container_peaks.items()))
    passed = all(value["passed"] for value in checks)
    return {"schema_version": 1, "profile": profile, "passed": passed,
            "measured_duration_s": duration_s, "two_hour_soak_completed": passed and profile == "two-hour",
            "long_duration_resource_growth_qualified": passed and profile == "two-hour",
            "sample_count": len(rows), "sample_jsonl_bytes": evidence.bytes_written,
            "max_observed_sample_gap_s": largest_sample_gap, "max_normal_completion_gap_s": largest_normal_gap,
            "counts": deepcopy(counters), "profile_limits": plan, "resource_limits": resource_limits(),
            "evidence_limits": {"max_samples": MAX_SAMPLES, "max_sample_bytes": MAX_SAMPLE_BYTES,
                                "max_sample_gap_s": MAX_SAMPLE_GAP_S, "max_normal_gap_s": MAX_NORMAL_GAP_S},
            "gateway_peaks": gateway_peaks, "container_peaks": container_peaks, "disk_peaks": disk_peaks,
            "resource_windows": windows, "checks": checks,
            "scope": {"gateway_memory": "one gateway process RSS; not container or host memory",
                      "container_memory": "cgroup v2 memory.current including charged file cache and kernel memory",
                      "container_pids": "cgroup v2 pids.current includes tasks/threads",
                      "disk": "logical regular-file bytes in owned state; excludes images, overlay and Docker stdout logs",
                      "audit": "immutable request evidence grows with traffic; finite disk budget, no pruning",
                      "growth": "separate first/last idle medians within every gateway process lifetime",
                      "qualification": "declared CPU fixture engineering envelope; no leak-proof, GPU or production claim"}}
