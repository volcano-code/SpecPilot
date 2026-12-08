"""Bounded client HTTP observations with an independently replayed lifecycle.

These records describe one client's observations. They are neither speculative
rounds nor measurements of engine queues, CUDA work, or committed draft tokens.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
import time

from .rounds import strict_json_loads


DEFAULT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_EVENTS = 1_000_000
DEFAULT_MAX_REQUESTS = 100_000
_MAX_MANIFEST_BYTES = 32 * 1024
_MAX_RECORD_BYTES = 1024 * 1024
_MAX_INTEGER = 2**63 - 1
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
_TENANT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_MAX_TENANTS = 128
_PRODUCERS = frozenset({"benchmark", "phase1_smoke", "fixture", "application_client"})
_SERVICE_PRODUCER = "service_gateway"
_AUTHENTICATED_SERVICE_PRODUCER = "service_gateway_authenticated"
_RULES = frozenset({"finish_done", "content_finish_done", "finish_usage_done", "content_finish_usage_done"})
_ATTEMPT_OUTCOMES = frozenset({"completed", "http_error", "protocol_error", "incomplete_stream",
                               "timeout", "network_error", "cancelled", "internal_error"})
_NO_ATTEMPT_OUTCOMES = frozenset({"client_queue_timeout", "not_started", "cancelled"})
_SERVICE_NO_ATTEMPT_OUTCOMES = _NO_ATTEMPT_OUTCOMES | frozenset({
    "admission_rejected", "invalid_request", "service_unavailable", "timeout"})
_AUTHENTICATED_NO_ATTEMPT_OUTCOMES = _SERVICE_NO_ATTEMPT_OUTCOMES | {"quota_rejected"}
_DOWNSTREAM_FAILURES = frozenset({"cancelled", "timeout", "internal_error"})
_FINISH_REASONS = frozenset({"stop", "length", "tool_calls", "content_filter", "other"})
_DATA_FIELDS = {
    "request_registered": {"planned_ns", "completion_rule"}, "request_queued": set(),
    "attempt_started": {"attempt_index"}, "response_headers": {"http_status"},
    "content_observed": {"content_index", "content_bytes"},
    "usage_observed": {"completion_tokens"}, "finish_observed": {"finish_reason"},
    "done_observed": set(), "attempt_finished": {"outcome"}, "request_finished": {"outcome"},
}
_REQUEST_KINDS = frozenset({"request_registered", "request_queued", "request_finished"})
_SERVICE_DATA_FIELDS = {**_DATA_FIELDS, "request_admitted": set()}
_AUTHENTICATED_DATA_FIELDS = {**_SERVICE_DATA_FIELDS,
    "request_registered": _DATA_FIELDS["request_registered"] | {"tenant_id"}}
_SERVICE_REQUEST_KINDS = _REQUEST_KINDS | {"request_admitted"}
_EVENT_FIELDS = {"schema_version", "run_id", "sequence", "observed_ns", "kind", "request_id", "attempt_id", "data"}
_METRICS = ("http_first_content_s", "planned_first_content_s", "http_e2e_s", "planned_e2e_s",
            "client_queue_s", "max_content_gap_s", "final_stream_stall_s")
_FALSE_FLAGS = {"gpu_execution_verified": False, "engine_phase_timings_available": False,
                "round_linkage_available": False, "eligible_for_training": False,
                "performance_claims_allowed": False}
_MANIFEST_FIELDS = {"schema_version", "record_type", "run_id", "producer", "measurement_source",
                    "clock", "status", "completed", "end_ns", "limits", "events", "recorder", "failure", "claims"}
_RECORDER_FIELDS = {"emit_calls", "failed_emits", "emit_wall_ns_total", "emit_wall_ns_max", "write_flush_wall_ns_total"}


class ObservationError(RuntimeError):
    """A journal could not retain a valid complete observation; no data is dropped silently."""


class _Invalid(ValueError):
    pass


def _int(value, label, minimum=0):
    if type(value) is not int or not minimum <= value <= _MAX_INTEGER:
        raise _Invalid("invalid_" + label)
    return value


def _identifier(value, label):
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise _Invalid("invalid_" + label)
    return value


def _fields(value, fields, label):
    if not isinstance(value, dict) or set(value) != fields:
        raise _Invalid("invalid_" + label + "_fields")


def _encode(value):
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")


def _limits(max_bytes, max_events, max_requests, max_record_bytes=4096):
    values = {"max_bytes": max_bytes, "max_events": max_events,
              "max_requests": max_requests, "max_record_bytes": max_record_bytes}
    for key, value in values.items():
        _int(value, key, 1)
    if max_record_bytes > _MAX_RECORD_BYTES:
        raise ValueError("max_record_bytes must be at most 1048576")
    return values


def _deadline(deadline):
    if time.monotonic() >= deadline:
        raise _Invalid("replay_deadline_exceeded")


def _signature(value):
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _open_regular(path):
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise _Invalid("evidence_file_not_regular")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                         | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0))
    stream = os.fdopen(descriptor, "rb")
    if _signature(os.fstat(stream.fileno())) != _signature(before):
        stream.close()
        raise _Invalid("evidence_file_changed")
    return stream, _signature(before)


def _unchanged(path, stream, signature):
    if (_signature(os.fstat(stream.fileno())) != signature
            or _signature(path.lstat()) != signature):
        raise _Invalid("evidence_file_changed")


def _read_manifest(path):
    stream, signature = _open_regular(path)
    with stream:
        if signature[3] > _MAX_MANIFEST_BYTES:
            raise _Invalid("manifest_size_limit")
        raw = stream.read(_MAX_MANIFEST_BYTES + 1)
        if len(raw) > _MAX_MANIFEST_BYTES:
            raise _Invalid("manifest_size_limit")
        _unchanged(path, stream, signature)
    return raw, signature


def _manifest(value):
    _fields(value, _MANIFEST_FIELDS, "manifest")
    if type(value["schema_version"]) is not int or value["schema_version"] not in (1, 2, 3):
        raise _Invalid("unsupported_manifest_version")
    if value["record_type"] != "http_observation_journal" or value["measurement_source"] != "client_http":
        raise _Invalid("invalid_measurement_scope")
    _identifier(value["run_id"], "run_id")
    producers = {1: _PRODUCERS, 2: {_SERVICE_PRODUCER},
                 3: {_AUTHENTICATED_SERVICE_PRODUCER}}[value["schema_version"]]
    if not isinstance(value["producer"], str) or value["producer"] not in producers:
        raise _Invalid("invalid_producer")
    _fields(value["clock"], {"kind", "unit", "domain_id"}, "clock")
    if value["clock"] != {"kind": "monotonic", "unit": "ns", "domain_id": value["run_id"]}:
        raise _Invalid("invalid_clock_domain")
    if value["status"] not in {"running", "closed", "failed"} or type(value["completed"]) is not bool:
        raise _Invalid("invalid_close_status")
    if value["end_ns"] is not None:
        _int(value["end_ns"], "end_ns")
    if value["status"] == "running" and (value["completed"] or value["end_ns"] is not None):
        raise _Invalid("invalid_running_manifest")
    if value["status"] != "running" and value["end_ns"] is None:
        raise _Invalid("missing_close_time")
    _fields(value["limits"], {"max_bytes", "max_events", "max_requests", "max_record_bytes"}, "limits")
    _limits(**value["limits"])
    _fields(value["events"], {"file", "count", "bytes", "sha256"}, "events_manifest")
    if value["events"]["file"] != "events.jsonl":
        raise _Invalid("invalid_events_filename")
    for name in ("count", "bytes"):
        _int(value["events"][name], "events_" + name)
    if not isinstance(value["events"]["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", value["events"]["sha256"]) is None:
        raise _Invalid("invalid_events_digest")
    _fields(value["recorder"], _RECORDER_FIELDS, "recorder")
    for name, count in value["recorder"].items():
        _int(count, name)
    if value["recorder"]["emit_wall_ns_max"] > value["recorder"]["emit_wall_ns_total"]:
        raise _Invalid("invalid_recorder_timings")
    if value["claims"] != _FALSE_FLAGS or any(type(v) is not bool for v in value["claims"].values()):
        raise _Invalid("invalid_evidence_claims")
    if value["failure"] is not None:
        _fields(value["failure"], {"code"}, "failure")
        if value["failure"]["code"] not in {"event_validation_failed", "event_limit_exceeded", "byte_limit_exceeded",
                "record_size_limit", "recorder_io_failed", "recorder_interrupted", "manifest_changed", "events_changed"}:
            raise _Invalid("invalid_recorder_failure")
    if value["status"] == "failed" and (value["failure"] is None or value["completed"]):
        raise _Invalid("invalid_failure_manifest")
    if value["status"] != "failed" and value["failure"] is not None:
        raise _Invalid("unexpected_recorder_failure")
    if value["status"] != "running":
        if value["recorder"]["emit_calls"] != value["events"]["count"] + value["recorder"]["failed_emits"]:
            raise _Invalid("recorder_count_mismatch")
        if value["status"] == "closed" and value["recorder"]["failed_emits"]:
            raise _Invalid("closed_with_recorder_failures")
    return value


class _Replay:
    def __init__(self, run_id, max_requests, schema_version=1):
        self.run_id, self.max_requests = run_id, max_requests
        self.schema_version = schema_version
        self.service = schema_version in (2, 3)
        self.authenticated = schema_version == 3
        self.requests = {}
        self.tenant_kinds = {}
        self.attempt_ids = set()
        self.kinds = Counter()
        self.sequence = 0
        self.maximum_ns = 0

    def accept(self, event):
        _fields(event, _EVENT_FIELDS, "event")
        if type(event["schema_version"]) is not int or event["schema_version"] != self.schema_version:
            raise _Invalid("unsupported_event_version")
        if event["run_id"] != self.run_id:
            raise _Invalid("event_run_id_mismatch")
        if _int(event["sequence"], "sequence", 1) != self.sequence + 1:
            raise _Invalid("event_sequence_gap_or_duplicate")
        timestamp = _int(event["observed_ns"], "observed_ns")
        request_id = _identifier(event["request_id"], "request_id")
        kind, data, attempt_id = event["kind"], event["data"], event["attempt_id"]
        data_fields = (_AUTHENTICATED_DATA_FIELDS if self.authenticated else
                       _SERVICE_DATA_FIELDS if self.service else _DATA_FIELDS)
        request_kinds = _SERVICE_REQUEST_KINDS if self.service else _REQUEST_KINDS
        no_attempt_outcomes = (_AUTHENTICATED_NO_ATTEMPT_OUTCOMES if self.authenticated else
                               _SERVICE_NO_ATTEMPT_OUTCOMES if self.service else _NO_ATTEMPT_OUTCOMES)
        if not isinstance(kind, str) or kind not in data_fields:
            raise _Invalid("unknown_event_kind")
        _fields(data, data_fields[kind], "event_data")
        if kind in request_kinds:
            if attempt_id is not None:
                raise _Invalid("request_event_has_attempt_id")
        else:
            _identifier(attempt_id, "attempt_id")
        request = self.requests.get(request_id)
        if kind == "request_registered":
            if request is not None:
                raise _Invalid("duplicate_request_registration")
            if len(self.requests) >= self.max_requests:
                raise _Invalid("request_count_limit")
            planned = data["planned_ns"]
            if planned is not None:
                _int(planned, "planned_ns")
            if not isinstance(data["completion_rule"], str) or data["completion_rule"] not in _RULES:
                raise _Invalid("invalid_completion_rule")
            if self.authenticated:
                tenant_id = data["tenant_id"]
                if not isinstance(tenant_id, str) or _TENANT_ID.fullmatch(tenant_id) is None:
                    raise _Invalid("invalid_tenant_id")
                if tenant_id not in self.tenant_kinds and len(self.tenant_kinds) >= _MAX_TENANTS:
                    raise _Invalid("tenant_count_limit")
            request = {"request_id": request_id, "planned_ns": planned, "completion_rule": data["completion_rule"],
                       "registered_ns": timestamp, "last_ns": timestamp, "queued_ns": None,
                       "attempts": [], "active": None, "outcome": None, "end_ns": None}
            if self.service:
                request["admitted_ns"] = None
            if self.authenticated:
                request["tenant_id"] = tenant_id
                self.tenant_kinds.setdefault(tenant_id, Counter())
            self.requests[request_id] = request
        else:
            if request is None:
                raise _Invalid("unregistered_request")
            if request["outcome"] is not None:
                raise _Invalid("event_after_request_terminal")
            if timestamp < request["last_ns"]:
                raise _Invalid("request_time_moved_backwards")
            if kind == "request_queued":
                if (request["queued_ns"] is not None or request["attempts"]
                        or (self.service and request["admitted_ns"] is not None)):
                    raise _Invalid("queue_event_not_before_first_attempt")
                request["queued_ns"] = timestamp
            elif kind == "request_admitted":
                if (request["queued_ns"] is None or request["admitted_ns"] is not None
                        or request["attempts"]):
                    raise _Invalid("admission_event_not_after_queue_before_attempt")
                request["admitted_ns"] = timestamp
            elif kind == "attempt_started":
                if self.service and request["admitted_ns"] is None:
                    raise _Invalid("service_attempt_before_admission")
                index = _int(data["attempt_index"], "attempt_index", 1)
                if index != len(request["attempts"]) + 1 or request["active"] is not None:
                    raise _Invalid("overlapping_or_nonsequential_attempt")
                if request["attempts"] and request["attempts"][-1]["outcome"] == "completed":
                    raise _Invalid("retry_after_completed_attempt")
                if attempt_id in self.attempt_ids:
                    raise _Invalid("duplicate_attempt_id")
                if request["planned_ns"] is not None and timestamp < request["planned_ns"]:
                    raise _Invalid("attempt_before_planned_arrival")
                attempt = {"attempt_id": attempt_id, "attempt_index": index, "started_ns": timestamp,
                           "response_headers_ns": None, "http_status": None, "first_content_ns": None,
                           "last_content_ns": None, "content_event_count": 0, "content_bytes": 0,
                           "max_gap_ns": None, "completion_tokens": None, "usage_observation_count": 0,
                           "finish_reason": None, "done_observed": False, "outcome": None, "end_ns": None}
                self.attempt_ids.add(attempt_id)
                request["attempts"].append(attempt)
                request["active"] = attempt
            elif kind == "request_finished":
                outcome = data["outcome"]
                if not isinstance(outcome, str) or outcome not in _ATTEMPT_OUTCOMES | no_attempt_outcomes:
                    raise _Invalid("invalid_request_outcome")
                if (self.authenticated and outcome == "quota_rejected"
                        and (request["queued_ns"] is not None or request["admitted_ns"] is not None
                             or request["attempts"])):
                    raise _Invalid("quota_rejected_after_reservation")
                if request["active"] is not None:
                    raise _Invalid("request_terminal_with_active_attempt")
                if request["attempts"]:
                    latest_outcome = request["attempts"][-1]["outcome"]
                    downstream_failure = (self.service and latest_outcome == "completed"
                                          and outcome in _DOWNSTREAM_FAILURES)
                    if outcome != latest_outcome and not downstream_failure:
                        raise _Invalid("request_attempt_outcome_mismatch")
                elif outcome not in no_attempt_outcomes:
                    raise _Invalid("request_outcome_requires_attempt")
                if self.service and outcome in {"admission_rejected", "client_queue_timeout"}:
                    if request["admitted_ns"] is not None or request["attempts"]:
                        raise _Invalid("unadmitted_outcome_after_admission")
                    if outcome == "client_queue_timeout" and request["queued_ns"] is None:
                        raise _Invalid("queue_timeout_without_queue_observation")
                if request["planned_ns"] is not None and timestamp < request["planned_ns"]:
                    raise _Invalid("terminal_before_planned_arrival")
                request.update(outcome=outcome, end_ns=timestamp)
            else:
                attempt = request["active"]
                if attempt is None or attempt["attempt_id"] != attempt_id:
                    raise _Invalid("event_without_matching_active_attempt")
                if kind == "response_headers":
                    status = _int(data["http_status"], "http_status", 100)
                    if status > 599 or attempt["http_status"] is not None:
                        raise _Invalid("invalid_or_duplicate_http_status")
                    attempt.update(http_status=status, response_headers_ns=timestamp)
                elif kind == "attempt_finished":
                    outcome = data["outcome"]
                    if not isinstance(outcome, str) or outcome not in _ATTEMPT_OUTCOMES:
                        raise _Invalid("invalid_attempt_outcome")
                    if outcome == "completed":
                        rule = request["completion_rule"]
                        if (attempt["http_status"] is None or not 200 <= attempt["http_status"] < 300
                                or attempt["finish_reason"] is None or not attempt["done_observed"]
                                or ("content" in rule and attempt["content_event_count"] == 0)
                                or ("usage" in rule and attempt["completion_tokens"] is None)):
                            raise _Invalid("completion_rule_not_satisfied")
                    attempt.update(outcome=outcome, end_ns=timestamp)
                    request["active"] = None
                else:
                    if (attempt["http_status"] is None or not 200 <= attempt["http_status"] < 300
                            or attempt["done_observed"]):
                        raise _Invalid("stream_event_outside_open_success_response")
                    if kind == "content_observed":
                        if attempt["finish_reason"] is not None:
                            raise _Invalid("content_after_finish")
                        index = _int(data["content_index"], "content_index", 1)
                        size = _int(data["content_bytes"], "content_bytes", 1)
                        if index != attempt["content_event_count"] + 1:
                            raise _Invalid("content_sequence_gap_or_duplicate")
                        previous = attempt["last_content_ns"]
                        if previous is None:
                            attempt["first_content_ns"] = timestamp
                        else:
                            attempt["max_gap_ns"] = max(attempt["max_gap_ns"] or 0, timestamp - previous)
                        attempt.update(last_content_ns=timestamp, content_event_count=index,
                                       content_bytes=attempt["content_bytes"] + size)
                    elif kind == "usage_observed":
                        tokens = data["completion_tokens"]
                        if tokens is not None:
                            _int(tokens, "completion_tokens")
                        attempt["completion_tokens"] = tokens
                        attempt["usage_observation_count"] += 1
                    elif kind == "finish_observed":
                        reason = data["finish_reason"]
                        if not isinstance(reason, str) or reason not in _FINISH_REASONS or attempt["finish_reason"] is not None:
                            raise _Invalid("invalid_or_duplicate_finish")
                        attempt["finish_reason"] = reason
                    elif kind == "done_observed":
                        attempt["done_observed"] = True
            request["last_ns"] = timestamp
        self.sequence += 1
        self.maximum_ns = max(self.maximum_ns, timestamp)
        self.kinds[kind] += 1
        if self.authenticated:
            self.tenant_kinds[request["tenant_id"]][kind] += 1


def _seconds(start, end):
    return None if start is None or end is None else (end - start) / 1_000_000_000


def _attempt_summary(attempt):
    result = {key: value for key, value in attempt.items() if key != "max_gap_ns"}
    result.update(terminal_observed=attempt["outcome"] is not None,
                  http_first_content_s=_seconds(attempt["started_ns"], attempt["first_content_ns"]),
                  http_e2e_s=_seconds(attempt["started_ns"], attempt["end_ns"]),
                  max_content_gap_s=None if attempt["max_gap_ns"] is None else attempt["max_gap_ns"] / 1e9,
                  final_stream_stall_s=_seconds(attempt["last_content_ns"], attempt["end_ns"]))
    return result


def _distribution(values):
    ordered = sorted(values)
    def percentile(p):
        if not ordered:
            return None
        position = (len(ordered) - 1) * p
        low, high = math.floor(position), math.ceil(position)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
    return {"count": len(values), "mean": sum(values) / len(values) if values else None,
            "p50": percentile(.50), "p95": percentile(.95), "p99": percentile(.99),
            "max": ordered[-1] if ordered else None}


def _tenant_summaries(requests, tenant_kinds, metrics):
    grouped = {}
    for request in requests:
        grouped.setdefault(request["tenant_id"], []).append(request)
    result = {}
    for tenant_id, rows in sorted(grouped.items()):
        attempts = [attempt for row in rows for attempt in row["attempts"]]
        completed = [row for row in rows if row["outcome"] == "completed"]
        kinds = tenant_kinds[tenant_id]
        counts = {
            "events": sum(kinds.values()), "events_by_kind": dict(sorted(kinds.items())),
            "requests_registered": len(rows),
            "requests_finished": sum(row["terminal_observed"] for row in rows),
            "requests_completed": len(completed),
            "requests_failed": sum(row["outcome"] is not None and row["outcome"] != "completed" for row in rows),
            "requests_incomplete": sum(row["outcome"] is None for row in rows),
            "requests_admitted": sum(row["admitted_ns"] is not None for row in rows),
            "requests_admission_rejected": sum(row["outcome"] == "admission_rejected" for row in rows),
            "requests_quota_rejected": sum(row["outcome"] == "quota_rejected" for row in rows),
            "attempts_started": len(attempts),
            "attempts_finished": sum(attempt["terminal_observed"] for attempt in attempts),
            "attempts_completed": sum(attempt["outcome"] == "completed" for attempt in attempts),
            "attempts_failed": sum(attempt["outcome"] is not None and attempt["outcome"] != "completed" for attempt in attempts),
            "attempts_incomplete": sum(attempt["outcome"] is None for attempt in attempts),
            "content_events": sum(attempt["content_event_count"] for attempt in attempts),
        }
        result[tenant_id] = {
            "counts": counts,
            "request_outcomes": dict(sorted(Counter(row["outcome"] for row in rows if row["outcome"] is not None).items())),
            "attempt_outcomes": dict(sorted(Counter(attempt["outcome"] for attempt in attempts if attempt["outcome"] is not None).items())),
            "latencies_all_observed_s": {
                name: _distribution([row[name] for row in rows if row[name] is not None]) for name in metrics},
            "latencies_completed_s": {
                name: _distribution([row[name] for row in completed if row[name] is not None]) for name in metrics},
        }
    return result


def _report(machine, manifest, blockers, *, bytes_read=0, events_sha256=None):
    schema_version = manifest["schema_version"] if manifest else 1
    service = schema_version in (2, 3)
    authenticated = schema_version == 3
    metrics = (*_METRICS, "admission_queue_s", "gateway_first_content_s", "gateway_e2e_s") if service else _METRICS
    requests = []
    for request in machine.requests.values() if machine is not None else ():
        attempts = [_attempt_summary(item) for item in request["attempts"]]
        latest = attempts[-1] if attempts else {}
        item = {key: request[key] for key in ("request_id", "completion_rule", "planned_ns", "registered_ns",
                                             "queued_ns", "outcome", "end_ns")}
        item.update(attempts=attempts, terminal_observed=request["outcome"] is not None,
                    latest_attempt_id=latest.get("attempt_id"), first_content_ns=latest.get("first_content_ns"),
                    content_event_count=latest.get("content_event_count", 0),
                    completion_tokens=latest.get("completion_tokens"),
                    http_first_content_s=latest.get("http_first_content_s"), http_e2e_s=latest.get("http_e2e_s"),
                    max_content_gap_s=latest.get("max_content_gap_s"), final_stream_stall_s=latest.get("final_stream_stall_s"),
                    planned_first_content_s=_seconds(request["planned_ns"], latest.get("first_content_ns")),
                    planned_e2e_s=_seconds(request["planned_ns"], request["end_ns"]),
                    client_queue_s=_seconds(request["queued_ns"], attempts[0]["started_ns"] if attempts else None))
        if service:
            item.update(admitted_ns=request["admitted_ns"],
                        admission_queue_s=_seconds(request["queued_ns"], request["admitted_ns"]),
                        gateway_first_content_s=_seconds(request["registered_ns"], latest.get("first_content_ns")),
                        gateway_e2e_s=_seconds(request["registered_ns"], request["end_ns"]))
        if authenticated:
            item["tenant_id"] = request["tenant_id"]
        requests.append(item)
    attempts = [attempt for request in requests for attempt in request["attempts"]]
    completed = [item for item in requests if item["outcome"] == "completed"]
    covered = [item for item in completed if item["completion_tokens"] is not None]
    counts = {"events": machine.sequence if machine else 0, "requests_registered": len(requests),
              "requests_finished": sum(item["terminal_observed"] for item in requests),
              "requests_completed": len(completed),
              "requests_failed": sum(item["outcome"] is not None and item["outcome"] != "completed" for item in requests),
              "requests_incomplete": sum(item["outcome"] is None for item in requests),
              "attempts_started": len(attempts), "attempts_finished": sum(item["terminal_observed"] for item in attempts),
              "attempts_completed": sum(item["outcome"] == "completed" for item in attempts),
              "attempts_failed": sum(item["outcome"] is not None and item["outcome"] != "completed" for item in attempts),
              "attempts_incomplete": sum(item["outcome"] is None for item in attempts),
              "content_events": sum(item["content_event_count"] for item in attempts),
              "events_by_kind": dict(sorted(machine.kinds.items())) if machine else {}}
    if service:
        counts.update(requests_admitted=sum(item["admitted_ns"] is not None for item in requests),
                      requests_admission_rejected=sum(item["outcome"] == "admission_rejected" for item in requests))
    if authenticated:
        counts["requests_quota_rejected"] = sum(item["outcome"] == "quota_rejected" for item in requests)
    valid = not blockers
    capture_complete = bool(valid and manifest and manifest["status"] == "closed" and manifest["completed"]
                            and (requests or authenticated)
                            and counts["requests_incomplete"] == 0 and counts["attempts_incomplete"] == 0)
    incomplete_reasons = []
    if not valid:
        incomplete_reasons.append("invalid_evidence")
    if manifest is None or manifest["status"] != "closed":
        incomplete_reasons.append("recorder_not_normally_closed")
    if manifest is not None and not manifest["completed"]:
        incomplete_reasons.append("run_not_completed")
    if not requests and not authenticated:
        incomplete_reasons.append("no_registered_requests")
    if counts["requests_incomplete"] or counts["attempts_incomplete"]:
        incomplete_reasons.append("missing_terminal_observations")
    duration = manifest.get("end_ns") / 1e9 if manifest and manifest.get("end_ns") is not None else None
    known_tokens = sum(item["completion_tokens"] for item in covered)
    result = {"schema_version": schema_version, "operation": "replay_http_observations", "valid": valid,
            "passed": capture_complete, "capture_complete": capture_complete,
            "run_id": manifest.get("run_id") if manifest else None,
            "producer": manifest.get("producer") if manifest else None,
            "measurement_source": "client_http", "blockers": blockers,
            "capture_status": manifest.get("status") if manifest else "unreadable",
            "capture_incomplete_reasons": incomplete_reasons,
            "counts": counts, "requests": requests, "duration_s": duration,
            "latencies_all_observed_s": {name: _distribution([item[name] for item in requests if item[name] is not None]) for name in metrics},
            "latencies_completed_s": {name: _distribution([item[name] for item in completed if item[name] is not None]) for name in metrics},
            "known_completion_tokens": known_tokens, "token_count_covered_requests": len(covered),
            "token_count_coverage": len(covered) / len(completed) if completed else None,
            "output_tokens_per_s": known_tokens / duration if capture_complete and completed and len(covered) == len(completed) and duration and duration > 0 else None,
            "request_throughput_rps": len(completed) / duration if capture_complete and duration and duration > 0 else None,
            "events_bytes_read": bytes_read, "events_sha256": events_sha256,
            "recorder": manifest.get("recorder") if manifest else None,
            "recorder_failure": manifest.get("failure") if manifest else None,
            **_FALSE_FLAGS,
            "definitions": {
                "http_first_content_s": "Latest attempt HTTP start to first nonempty content observed by the client; includes connect, network and parsing.",
                "http_e2e_s": "Latest attempt HTTP start to its observed terminal event, including client processing.",
                "planned_first_content_s": "Planned request arrival to first content of the latest attempt; missing planned arrival stays null.",
                "planned_e2e_s": "Planned request arrival to explicit request terminal; missing terminal stays null.",
                "client_queue_s": "Observed request queue insertion to first actual attempt only; retry delays are not queue measurements.",
                "max_content_gap_s": "Maximum interval between successive observed content events of the latest attempt; no token interpolation.",
                "final_stream_stall_s": "Latest attempt's last content observation to its terminal; missing content or terminal stays null.",
                "completion_tokens": "Latest server-reported usage; not engine-verified committed or accepted draft tokens.",
                "capture_complete": "Closed loss-free event capture with every registered request terminal; HTTP failures can be completely recorded.",
                "replay_valid": "Local structure, lifecycle and manifest/file consistency; not independent source attestation.",
                "throughput": "Only for complete captures; full elapsed journal time, not steady-state serving capacity.",
                "recorder_overhead": "Observed producer validation/serialization/lock/write/flush wall time; not isolated CPU or GPU cost, and not a zero-overhead claim.",
                "durability": "Each event is flushed; no fsync or crash-durability guarantee.",
            }}
    if service:
        result["definitions"].update(
            admission_queue_s="Gateway queue observation to admission observation; no backend or GPU scheduler timing.",
            gateway_first_content_s="Gateway request registration to first nonempty content observed from its latest backend attempt; not client receipt time.",
            gateway_e2e_s="Gateway request registration to its observed terminal, including queueing, client processing and downstream sends; not proof that the remote client received all data.",
            client_queue_s="Gateway queue insertion to first actual backend attempt, including body validation after admission.",
            request_outcome="Gateway request terminal; a completed backend attempt may still have cancelled, timeout or internal_error delivery.",
        )
    if authenticated:
        result["tenants"] = _tenant_summaries(requests, machine.tenant_kinds if machine else {}, metrics)
        result["definitions"].update(
            tenant_id="Configured tenant alias bound at authenticated request registration; not a credential, external identity, or independent identity attestation.",
            tenants="At most 128 observed tenant aliases, grouped by registration; authentication failures have no request or tenant event in this journal.",
            quota_rejected="Authenticated request rejected by a tenant capacity or rate limit before queueing, admission, or backend work.",
            capture_complete="Closed loss-free event capture with every registered request terminal; a complete empty capture does not attest authentication success or exclude authentication failures outside this journal.",
        )
    return result


def replay_observations(run_dir, *, max_bytes=DEFAULT_MAX_BYTES, max_events=DEFAULT_MAX_EVENTS,
                        max_requests=DEFAULT_MAX_REQUESTS, timeout_s=60):
    """Replay bounded stable files; artifact corruption returns a failed report.

    Invalid caller limits raise ValueError. A structurally valid open or aborted
    journal retains its observations but cannot pass the complete-capture gate.
    """
    _limits(max_bytes, max_events, max_requests)
    if type(timeout_s) not in (int, float) or not 0 < timeout_s <= 3600 or not math.isfinite(timeout_s):
        raise ValueError("timeout_s must be finite, positive, and at most 3600")
    deadline = time.monotonic() + timeout_s
    manifest = machine = None
    blockers = []
    size = 0
    digest = hashlib.sha256()
    try:
        root = Path(run_dir).expanduser().absolute()
        if not stat.S_ISDIR(root.lstat().st_mode):
            raise _Invalid("journal_directory_not_plain")
        _deadline(deadline)
        raw, manifest_signature = _read_manifest(root / "journal.json")
        manifest = _manifest(strict_json_loads(raw.decode("utf-8")))
        declared = manifest["limits"]
        machine = _Replay(manifest["run_id"], min(max_requests, declared["max_requests"]), manifest["schema_version"])
        stream, signature = _open_regular(root / "events.jsonl")
        byte_limit = min(max_bytes, declared["max_bytes"])
        event_limit = min(max_events, declared["max_events"])
        with stream:
            if signature[3] > byte_limit:
                raise _Invalid("event_bytes_limit")
            while True:
                _deadline(deadline)
                line = stream.readline(declared["max_record_bytes"] + 1)
                if not line:
                    break
                size += len(line)
                if size > byte_limit:
                    raise _Invalid("event_bytes_limit")
                if len(line) > declared["max_record_bytes"]:
                    raise _Invalid("event_record_size_limit")
                if not line.endswith(b"\n"):
                    raise _Invalid("truncated_event_line")
                if machine.sequence >= event_limit:
                    raise _Invalid("event_count_limit")
                digest.update(line)
                machine.accept(strict_json_loads(line.decode("utf-8")))
            _unchanged(root / "events.jsonl", stream, signature)
        _deadline(deadline)
        if _signature((root / "journal.json").lstat()) != manifest_signature:
            raise _Invalid("evidence_file_changed")
        if _signature((root / "events.jsonl").lstat()) != signature:
            raise _Invalid("evidence_file_changed")
        expected = manifest["events"]
        # A running manifest describes its initial checkpoint, not a fictional
        # final checksum. Its event prefix is replayed, but never complete.
        if manifest["status"] != "running":
            if expected != {"file": "events.jsonl", "count": machine.sequence, "bytes": size, "sha256": digest.hexdigest()}:
                raise _Invalid("manifest_event_accounting_mismatch")
            if manifest["end_ns"] < machine.maximum_ns:
                raise _Invalid("close_time_precedes_event")
    except (_Invalid, OSError, ValueError, TypeError, UnicodeError, RecursionError, OverflowError) as exc:
        code = str(exc) if isinstance(exc, _Invalid) else "invalid_json" if isinstance(exc, (ValueError, UnicodeError, RecursionError)) else "evidence_read_failed"
        blockers.append({"code": code})
    return _report(machine, manifest, blockers, bytes_read=size, events_sha256=digest.hexdigest())


class RequestJournal:
    """Exclusive, bounded synchronous recorder; failed emits stop admission.

    Synchronous writes and flushes are deliberately measured producer overhead.
    close() is idempotent and replays the stored evidence rather than trusting
    in-memory derived metrics. It returns incomplete evidence after a failure.
    Existing producers retain schema 1. service_gateway selects schema 2, which
    separates gateway admission and request delivery from backend attempts.
    service_gateway_authenticated selects schema 3 with bounded tenant aliases
    and quota rejection observations; authentication failures are not requests.
    """
    def __init__(self, output_dir, *, run_id, producer, origin_ns=None,
                 max_events=DEFAULT_MAX_EVENTS, max_bytes=DEFAULT_MAX_BYTES,
                 max_requests=DEFAULT_MAX_REQUESTS, max_record_bytes=4096):
        _identifier(run_id, "run_id")
        if not isinstance(producer, str) or producer not in _PRODUCERS | {_SERVICE_PRODUCER, _AUTHENTICATED_SERVICE_PRODUCER}:
            raise ValueError("producer must be benchmark, phase1_smoke, fixture, application_client, service_gateway, or service_gateway_authenticated")
        schema_version = (3 if producer == _AUTHENTICATED_SERVICE_PRODUCER else
                          2 if producer == _SERVICE_PRODUCER else 1)
        limits = _limits(max_bytes, max_events, max_requests, max_record_bytes)
        current = time.monotonic_ns()
        if origin_ns is not None:
            _int(origin_ns, "origin_ns")
            if origin_ns > current:
                raise ValueError("origin_ns cannot be in the future")
        self._origin_ns = current if origin_ns is None else origin_ns
        self.output_dir = Path(output_dir).expanduser().absolute()
        self._lock = threading.RLock()
        self._state = _Replay(run_id, max_requests, schema_version)
        self._limits = limits
        self._closed = False
        self._failed = None
        self._hash = hashlib.sha256()
        self._count = self._bytes = 0
        self._counts = {key: 0 for key in _RECORDER_FIELDS}
        self._manifest_bytes = b""
        self._close_report = None
        self.output_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
        try:
            self._stream = (self.output_dir / "events.jsonl").open("xb")
            self._initial_inode = os.fstat(self._stream.fileno())[:3]
            self._manifest = {"schema_version": schema_version, "record_type": "http_observation_journal", "run_id": run_id,
                "producer": producer, "measurement_source": "client_http",
                "clock": {"kind": "monotonic", "unit": "ns", "domain_id": run_id},
                "status": "running", "completed": False, "end_ns": None, "limits": limits,
                "events": {"file": "events.jsonl", "count": 0, "bytes": 0, "sha256": self._hash.hexdigest()},
                "recorder": dict(self._counts), "failure": None, "claims": dict(_FALSE_FLAGS)}
            self._manifest_bytes = _encode(self._manifest)
            with (self.output_dir / "journal.json").open("xb") as stream:
                stream.write(self._manifest_bytes)
                stream.flush()
        except BaseException:
            if hasattr(self, "_stream"):
                self._stream.close()
            raise

    def now_ns(self):
        result = time.monotonic_ns() - self._origin_ns
        if result < 0:
            raise ObservationError("monotonic clock moved before journal origin")
        return result

    def emit(self, kind, request_id, *, attempt_id=None, observed_ns=None, **data):
        started = time.monotonic_ns()
        with self._lock:
            if self._closed or self._failed is not None:
                raise ObservationError("journal is closed or failed")
            self._counts["emit_calls"] += 1
            failure = "event_validation_failed"
            try:
                if self._count >= self._limits["max_events"]:
                    failure = "event_limit_exceeded"
                    raise _Invalid(failure)
                event = {"schema_version": self._manifest["schema_version"], "run_id": self._manifest["run_id"], "sequence": self._count + 1,
                         "observed_ns": self.now_ns() if observed_ns is None else observed_ns,
                         "kind": kind, "request_id": request_id, "attempt_id": attempt_id, "data": data}
                payload = _encode(event)
                if len(payload) > self._limits["max_record_bytes"]:
                    failure = "record_size_limit"
                    raise _Invalid(failure)
                if self._bytes + len(payload) > self._limits["max_bytes"]:
                    failure = "byte_limit_exceeded"
                    raise _Invalid(failure)
                self._state.accept(event)
                failure = "recorder_io_failed"
                write_start = time.monotonic_ns()
                try:
                    if self._stream.write(payload) != len(payload):
                        raise OSError("incomplete observation write")
                    self._stream.flush()
                finally:
                    self._counts["write_flush_wall_ns_total"] += time.monotonic_ns() - write_start
                self._hash.update(payload)
                self._bytes += len(payload)
                self._count += 1
            except BaseException as exc:
                self._counts["failed_emits"] += 1
                self._failed = "recorder_interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else failure
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                raise ObservationError("journal recording failed: " + self._failed) from exc
            finally:
                elapsed = time.monotonic_ns() - started
                self._counts["emit_wall_ns_total"] += elapsed
                self._counts["emit_wall_ns_max"] = max(self._counts["emit_wall_ns_max"], elapsed)

    def _write_manifest(self):
        path = self.output_dir / "journal.json"
        raw, _ = _read_manifest(path)
        if raw != self._manifest_bytes:
            self._failed = "manifest_changed"
            raise ObservationError("journal manifest changed during recording")
        payload = _encode(self._manifest)
        descriptor, temporary = tempfile.mkstemp(prefix=".journal-", dir=self.output_dir)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
            os.replace(temporary, path)
            self._manifest_bytes = payload
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def close(self, *, completed=True):
        if type(completed) is not bool:
            raise ValueError("completed must be boolean")
        with self._lock:
            if self._closed:
                return json.loads(json.dumps(self._close_report))
            self._closed = True
            close_error = None
            try:
                self._stream.flush()
                current = os.fstat(self._stream.fileno())
                current_path = (self.output_dir / "events.jsonl").lstat()
                if (current[:3] != self._initial_inode or current_path[:3] != self._initial_inode
                        or current.st_size != self._bytes):
                    self._failed = "events_changed"
            except (OSError, ValueError):
                self._failed = "recorder_io_failed"
            finally:
                try:
                    self._stream.close()
                except OSError:
                    self._failed = "recorder_io_failed"
            self._manifest.update(status="failed" if self._failed else "closed",
                                  completed=completed and self._failed is None, end_ns=self.now_ns(),
                                  events={"file": "events.jsonl", "count": self._count, "bytes": self._bytes,
                                          "sha256": self._hash.hexdigest()}, recorder=dict(self._counts),
                                  failure={"code": self._failed} if self._failed else None)
            try:
                self._write_manifest()
            except (OSError, ValueError, ObservationError) as exc:
                close_error = "manifest_changed" if self._failed == "manifest_changed" else "manifest_write_failed"
            result = replay_observations(self.output_dir, max_bytes=self._limits["max_bytes"],
                                         max_events=self._limits["max_events"], max_requests=self._limits["max_requests"])
            if close_error:
                result.update(valid=False, passed=False, capture_complete=False)
                result["blockers"].append({"code": close_error})
                if "invalid_evidence" not in result["capture_incomplete_reasons"]:
                    result["capture_incomplete_reasons"].append("invalid_evidence")
            self._close_report = result
            return json.loads(json.dumps(result))
