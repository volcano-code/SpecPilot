#!/usr/bin/env python3
"""Retain authenticated Uvicorn/HTTP tenant fixtures without credentials or GPUs."""

from collections import Counter
from contextlib import contextmanager
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from specpilot import __version__
from specpilot.io import write_json
from specpilot.observability import replay_observations
from specpilot.service import ServiceConfig
from validate_service import (ClientRequest, FALSE_CLAIMS, FRAGMENTS, Gateway, MODEL,
    PRIVATE_ERROR, PROMPT, RESPONSE_ID, UpstreamHandler, UpstreamServer, check, now,
    payload, wait_for, wire_check)


A, B = "fixture-a", "fixture-b"


class TenantUpstreamHandler(UpstreamHandler):
    def do_POST(self):
        with self.server.lock:
            self.server.header_records.append({
                "authorization_present": bool(self.headers.get_all("Authorization")),
                "tenant_selector_present": any(self.headers.get(name) is not None for name in
                    ("x-specpilot-tenant-id", "x-tenant-id", "x-specpilot-tenant")),
                "credential_canary_present": any(secret in value
                    for _, value in self.headers.items() for secret in self.server.canaries),
            })
        super().do_POST()


@contextmanager
def tenant_upstream():
    server = UpstreamServer()
    server.RequestHandlerClass = TenantUpstreamHandler
    server.header_records, server.canaries = [], []
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .025})
    thread.start()
    try:
        yield server
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        if thread.is_alive():
            raise RuntimeError("fixture listener did not stop")


class TenantClient(ClientRequest):
    """Use the existing streaming/disconnect reader with explicit wire headers."""

    def __init__(self, port, mode, *, token=None, authorization=None, maximum=16,
                 extra_headers=(), raw=None):
        self.connection = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
        self.response, self.prefix = None, b""
        value = payload(mode)
        value["max_tokens"] = maximum
        body = json.dumps(value).encode() if raw is None else raw
        self.connection.putrequest("POST", "/v1/chat/completions")
        for name, content in (("Content-Type", "application/json"),
                              ("Connection", "close"), ("Content-Length", str(len(body)))):
            self.connection.putheader(name, content)
        if authorization is None:
            authorization = ["Bearer " + token] if token is not None else []
        for content in authorization:
            self.connection.putheader("Authorization", content)
        for name, content in extra_headers:
            self.connection.putheader(name, content)
        self.connection.endheaders(body)
        self.transport = self.connection.sock


class TenantGateway(Gateway):
    def __init__(self, directory, upstream, *, global_limits=None, tenant_limits=None):
        super().__init__(directory, upstream)
        self.keys = {name: secrets.token_urlsafe(32) for name in ("admin", "a", "a-rotated", "b", "unknown")}
        self.verifiers = {name: hashlib.sha256(token.encode()).hexdigest() for name, token in self.keys.items()}
        self.canaries = list(self.keys.values()) + list(self.verifiers.values())
        upstream.canaries = self.canaries
        tenants = []
        for alias, names in ((A, ("a", "a-rotated")), (B, ("b",))):
            policy = {"tenant_id": alias, "token_sha256": [self.verifiers[name] for name in names],
                "max_active_requests": 1, "max_queued_requests": 1,
                "request_timeout_s": 6, "max_request_bytes": 8192, "max_output_tokens": 32,
                "requests_per_minute": 6000, "burst": 100}
            policy.update((tenant_limits or {}).get(alias, {}))
            tenants.append(policy)
        self.config = {"schema_version": 1,
            "upstream_base_url": f"http://127.0.0.1:{upstream.server_address[1]}", "model": MODEL,
            "max_active_requests": 2, "max_queued_requests": 2,
            "request_timeout_s": 6, "max_request_bytes": 16384, "max_output_tokens": 64,
            "shutdown_timeout_s": 1, "access": {"mode": "bearer",
                "admin_token_sha256": [self.verifiers["admin"]], "tenants": tenants}}
        self.config.update(global_limits or {})
        self.private = None

    def __enter__(self):
        # The uploaded case directory receives only the public policy projection.
        write_json(self.directory / "config-redacted.json", ServiceConfig.from_dict(self.config).summary())
        self.private = tempfile.TemporaryDirectory(prefix="specpilot-tenancy-private-")
        self.private_path = Path(self.private.name)
        config_path = self.private_path / "config.json"
        try:
            descriptor = os.open(config_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w") as stream:
                json.dump(self.config, stream)
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                self.port = reservation.getsockname()[1]
            self.logs = [(self.directory / name).open("xb") for name in ("stdout.log", "stderr.log")]
            self.process = subprocess.Popen([sys.executable, "-m", "specpilot", "service", "serve",
                "--config", str(config_path), "--output-dir", str(self.directory / "gateway"),
                "--port", str(self.port)], cwd=ROOT, env=dict(os.environ, PYTHONUNBUFFERED="1"),
                start_new_session=True, stdout=self.logs[0], stderr=self.logs[1])

            def ready():
                if self.process.poll() is not None:
                    raise RuntimeError("gateway process exited before readiness")
                try:
                    status, value = self.get("/readyz")
                except (OSError, http.client.HTTPException):
                    return None
                return value if status == 200 else None

            self.readiness = wait_for(ready, label="authenticated gateway readiness")
            return self
        except BaseException:
            try:
                self.stop()
            finally:
                self.private.cleanup()
            raise

    def get(self, path, *, key=None, extra_headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=.75)
        headers = {"Connection": "close"}
        if key is not None:
            headers["Authorization"] = "Bearer " + self.keys[key]
        headers.update(extra_headers or {})
        try:
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def state(self, *, active, queued):
        def matches():
            status, value = self.get("/status", key="admin")
            gate = value.get("admission", {})
            return value if status == 200 and gate.get("active") == active and gate.get("queued") == queued else None
        return wait_for(matches, label="authenticated admission state")

    def open(self, mode="success", *, key="a", **options):
        client = TenantClient(self.port, mode, token=self.keys[key] if key is not None else None, **options)
        self.clients.append(client)
        return client

    def __exit__(self, *args):
        try:
            self.stop()
        finally:
            self.private.cleanup()


def rejected(case, name, client, status, code, *, retry=False):
    response = client.read()
    wire_check(case, name, response, status=status, done=False, error=True)
    check(case, name + ":error_code", json.loads(response[1]).get("error", {}).get("code") == code)
    if status == 401:
        check(case, name + ":bearer_challenge", client.headers().getheader("WWW-Authenticate") == 'Bearer realm="specpilot"')
        check(case, name + ":no_inference_identity", client.headers().getheader("x-specpilot-request-id") is None)
    if retry:
        value = client.headers().getheader("Retry-After", "")
        check(case, name + ":bounded_retry_after", value.isdigit() and 1 <= int(value) <= 60)


def successful(case, name, client):
    wire_check(case, name, client.read(), status=200, done=True)


def held(case, name, gateway, *, key="a", maximum=16):
    client = gateway.open("hold", key=key, maximum=maximum)
    check(case, name + ":stream_started", FRAGMENTS[0].encode() in client.first_event())
    return client


def audit(case, directory, gateway, expected, *, auth_failed=0, forbidden=0):
    run = json.loads((directory / "gateway/run.json").read_text())
    observations = directory / "gateway/observations"
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in observations.iterdir() if p.is_file()}
    report = replay_observations(observations, timeout_s=10)
    write_json(directory / "replayed.json", report)
    raw = (observations / "events.jsonl").read_bytes()
    events = [json.loads(line) for line in raw.splitlines()]
    expected_requests = sum(sum(value["outcomes"].values()) for value in expected.values())
    expected_attempts = sum(value["attempts"] for value in expected.values())
    completed = sum(value["outcomes"].get("completed", 0) for value in expected.values())
    check(case, "service_closed_cleanly", run.get("status") == "closed" and run.get("failure") is None)
    check(case, "service_capture_and_cleanup_complete", all(run.get(key) is True for key in
        ("passed", "capture_complete", "cleanup_complete")))
    check(case, "capture_valid_complete", all(report.get(key) is True for key in ("valid", "passed", "capture_complete")))
    check(case, "authenticated_schema_three", report.get("schema_version") == 3
        and report.get("producer") == "service_gateway_authenticated"
        and all(event["schema_version"] == 3 for event in events))
    counts = report["counts"]
    check(case, "registered_and_terminal_requests", counts["requests_registered"] == counts["requests_finished"] == expected_requests)
    check(case, "started_and_terminal_attempts", counts["attempts_started"] == counts["attempts_finished"] == expected_attempts)
    check(case, "no_incomplete_observations", counts["requests_incomplete"] == counts["attempts_incomplete"] == 0)
    check(case, "successful_usage_count", counts["requests_completed"] == completed
        and report["known_completion_tokens"] == completed * 3)
    check(case, "runtime_request_counts", run["counters"]["requests_seen"] == expected_requests
        and run["counters"]["requests_completed"] == completed
        and run["counters"]["requests_failed"] == expected_requests - completed)
    check(case, "no_recording_or_cleanup_failures", run["counters"]["recording_failures"] == run["counters"]["cleanup_failures"] == 0)
    access = run["access"]["counters"]
    check(case, "unauthenticated_failures_remain_aggregate_only", access["authentication_failed"] == auth_failed
        and access["authorization_failed"] == forbidden and access["authenticated_generation"] == expected_requests)
    check(case, "authenticated_status_is_aggregate_only", access["authenticated_status"] >= 1)
    gates = [run["admission"], *run["admission"]["tenants"].values()]
    check(case, "all_global_and_tenant_capacity_released", all(gate[key] == 0 for gate in gates
        for key in ("active", "queued", "live_tickets")))
    check(case, "admission_stopped", run["admission"]["accepting"] is False)
    check(case, "all_capacity_peaks_bounded", all(gate["peak_active"] <= gate["max_active"]
        and gate["peak_queued"] <= gate["max_queued"] for gate in gates))
    identities = {event["request_id"]: event["data"]["tenant_id"] for event in events if event["kind"] == "request_registered"}
    check(case, "tenants_bound_only_at_registration", set(identities.values()) == set(expected)
        and all("tenant_id" not in event["data"] for event in events if event["kind"] != "request_registered"))
    check(case, "replay_tenant_set", set(report["tenants"]) == set(expected))
    observed = {}
    for alias in (A, B):
        value = expected.get(alias, {"outcomes": {}, "attempts": 0})
        outcomes = Counter(event["data"]["outcome"] for event in events
            if event["kind"] == "request_finished" and identities[event["request_id"]] == alias)
        request_count = sum(value["outcomes"].values())
        tenant_counts = run["tenant_counters"][alias]
        check(case, alias + ":independent_outcomes", dict(outcomes) == value["outcomes"])
        check(case, alias + ":runtime_counts", tenant_counts["requests_seen"] == request_count
            and tenant_counts["requests_completed"] == value["outcomes"].get("completed", 0))
        if alias in expected:
            tenant = report["tenants"][alias]
            check(case, alias + ":replay_counts", tenant["counts"]["requests_registered"] == request_count
                and tenant["counts"]["attempts_started"] == value["attempts"]
                and tenant["request_outcomes"] == value["outcomes"])
        observed[alias] = {"requests": request_count, "attempts": value["attempts"], "outcomes": dict(outcomes)}
    rejected_ids = {event["request_id"] for event in events if event["kind"] == "request_finished"
        and event["data"]["outcome"] in {"quota_rejected", "admission_rejected"}}
    check(case, "quota_rejections_never_queue_or_attempt", all(
        event["kind"] in {"request_registered", "request_finished"} for event in events
        if event.get("request_id") in rejected_ids))
    if "expected_admission_order" in case:
        order = [identities[event["request_id"]] for event in events if event["kind"] == "request_admitted"]
        check(case, "eligible_fifo_order", order == case["expected_admission_order"])
    check(case, "body_free_journal", all(value.encode() not in raw for value in
        (MODEL, PROMPT, *FRAGMENTS, RESPONSE_ID, PRIVATE_ERROR)))
    check(case, "client_only_scope", all(report.get(key) is False for key in FALSE_CLAIMS))
    command = subprocess.run([sys.executable, "-m", "specpilot", "observe", "replay",
        "--run-dir", str(observations), "--output", str(directory / "cli-replay.json")],
        cwd=ROOT, capture_output=True, text=True, timeout=15, check=False)
    check(case, "public_replay_cli_matches", command.returncode == 0 and json.loads(command.stdout) == report)
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in observations.iterdir() if p.is_file()}
    check(case, "replay_is_read_only", before == after)
    case["observed"] = {"counts": counts, "tenants": observed,
                        "access_counters": access, "known_completion_tokens": report["known_completion_tokens"]}


def protect_artifacts(case, directory, gateway):
    """Never upload a leaked fixture key, including when another assertion fails."""
    scanned, redacted = 0, 0
    for path in directory.rglob("*"):
        if not path.is_file():
            continue
        scanned += 1
        original = raw = path.read_bytes()
        for secret in gateway.canaries:
            raw = raw.replace(secret.encode(), b"[REDACTED_FIXTURE_CREDENTIAL]")
        if raw != original:
            redacted += 1
            path.write_bytes(raw)
    # Status snapshots are added to the top-level report after this function;
    # include that in-memory payload in the same failure-preserving boundary.
    original_report = report_bytes = json.dumps(case).encode()
    for secret in gateway.canaries:
        report_bytes = report_bytes.replace(secret.encode(), b"[REDACTED_FIXTURE_CREDENTIAL]")
    report_redacted = report_bytes != original_report
    if report_redacted:
        sanitized = json.loads(report_bytes)
        case.clear()
        case.update(sanitized)
    check(case, "retained_files_contain_no_credentials_or_verifiers", redacted == 0 and not report_redacted)
    private_path = getattr(gateway, "private_path", None)
    check(case, "private_configuration_removed", private_path is not None and not private_path.exists())
    check(case, "private_configuration_outside_artifacts", private_path is not None
        and not private_path.is_relative_to(directory))
    case["credential_audit"] = {"files_scanned": scanned, "files_requiring_redaction": redacted,
                                "report_required_redaction": report_redacted,
                                "secrets_included": False}


def exercise(name, directory):
    case = {"name": name, "checks": [], "passed": False}
    expected, auth_failed, forbidden = {}, 0, 0
    options, gateway = {}, None
    if name == "global-capacity":
        options = {"global_limits": {"max_active_requests": 1, "max_queued_requests": 1},
                   "tenant_limits": {A: {"burst": 2, "requests_per_minute": 1}}}
    elif name == "rate-limit":
        options = {"tenant_limits": {A: {"burst": 1, "requests_per_minute": 1}}}
    elif name == "tenant-limits":
        options = {"tenant_limits": {A: {"max_request_bytes": 512, "max_output_tokens": 8,
                                         "request_timeout_s": 1.0}}}
    try:
        with tenant_upstream() as upstream:
            gateway = TenantGateway(directory, upstream, **options)
            with gateway:
                check(case, "public_readiness_does_not_attest_upstream", gateway.readiness.get("upstream_verified") is False)
                check(case, "readiness_never_contacts_upstream", not upstream.snapshot())
                if name == "access-boundary":
                    for path in ("/healthz", "/readyz"):
                        status, body = gateway.get(path)
                        check(case, path + ":public_minimal", status == 200 and not
                            ({"admission", "counters", "tenant_counters", "access", "run_id"} & set(body)))
                    rejected(case, "missing", gateway.open(key=None), 401, "unauthorized")
                    rejected(case, "malformed", gateway.open(authorization=["Basic " + gateway.keys["a"]]), 401, "unauthorized")
                    rejected(case, "unknown", gateway.open(key="unknown"), 401, "unauthorized")
                    rejected(case, "duplicate", gateway.open(authorization=["Bearer " + gateway.keys["a"]] * 2), 401, "unauthorized")
                    status, _ = gateway.get("/status")
                    check(case, "status_requires_credentials", status == 401)
                    rejected(case, "admin_cannot_generate", gateway.open(key="admin"), 403, "forbidden")
                    check(case, "rejected_auth_never_calls_upstream", not upstream.snapshot())
                    auth_failed, forbidden = 5, 1
                    successful(case, "forged_tenant_selector_ignored", gateway.open(extra_headers=[
                        ("x-specpilot-tenant-id", B), ("x-tenant-id", B), ("x-specpilot-tenant", B)]))
                    gateway.state(active=0, queued=0)
                    status_a, first = gateway.get("/status", key="a", extra_headers={"x-tenant-id": B})
                    status_b, second = gateway.get("/status", key="b")
                    for alias, status, value, seen in ((A, status_a, first, 1), (B, status_b, second, 0)):
                        check(case, alias + ":status_isolated", status == 200 and value.get("tenant_id") == alias
                            and value["counters"]["requests_seen"] == seen
                            and not ({"tenants", "tenant_counters", "access", "run_id"} & set(value))
                            and "tenants" not in value["admission"]
                            and (B if alias == A else A) not in json.dumps(value))
                    admin_status, admin = gateway.get("/status", key="admin")
                    check(case, "admin_has_full_status", admin_status == 200
                        and set(admin["tenant_counters"]) == {A, B} and admin["counters"]["requests_seen"] == 1)
                    case["tenant_status"] = {A: first, B: second}
                    expected = {A: {"outcomes": {"completed": 1}, "attempts": 1}}
                elif name in {"eligible-fifo", "tenant-capacity", "queued-disconnect"}:
                    first = held(case, "a-first", gateway)
                    gateway.state(active=1, queued=0)
                    queued = gateway.open()
                    gateway.state(active=1, queued=1)
                    check(case, "a_queue_does_not_call_upstream", len(upstream.snapshot()) == 1)
                    if name == "tenant-capacity":
                        rejected(case, "a_capacity", gateway.open(), 429, "tenant_capacity")
                        check(case, "capacity_rejection_does_not_call_upstream", len(upstream.snapshot()) == 1)
                    elif name == "queued-disconnect":
                        queued.close()
                        gateway.state(active=1, queued=0)
                        queued = gateway.open()
                        gateway.state(active=1, queued=1)
                        check(case, "cancelled_queue_capacity_reused_without_upstream", len(upstream.snapshot()) == 1)
                    successful(case, "b_passes_while_a_queued", gateway.open(key="b"))
                    state = gateway.state(active=1, queued=1)
                    check(case, "eligible_tenant_bypasses_ineligible_a", len(upstream.snapshot()) == 2
                        and state["admission"]["tenants"][A]["queued"] == 1
                        and state["admission"]["tenants"][B]["active"] == 0)
                    upstream.release.set()
                    successful(case, "a-first", first)
                    successful(case, "a-queued", queued)
                    expected = {A: {"outcomes": {"completed": 2}, "attempts": 2},
                                B: {"outcomes": {"completed": 1}, "attempts": 1}}
                    if name == "tenant-capacity":
                        expected[A]["outcomes"]["quota_rejected"] = 1
                    elif name == "queued-disconnect":
                        expected[A]["outcomes"]["cancelled"] = 1
                    case["expected_admission_order"] = [A, B, A]
                elif name == "global-capacity":
                    first = held(case, "a-first", gateway)
                    queued = gateway.open(key="b")
                    gateway.state(active=1, queued=1)
                    rejected(case, "global_capacity", gateway.open(), 503, "overload")
                    check(case, "global_rejection_does_not_call_upstream", len(upstream.snapshot()) == 1)
                    upstream.release.set()
                    successful(case, "a-first", first)
                    successful(case, "b-queued", queued)
                    gateway.state(active=0, queued=0)
                    successful(case, "rejected_reservation_did_not_charge_a", gateway.open())
                    gateway.state(active=0, queued=0)
                    rejected(case, "only_two_a_tokens_charged", gateway.open(), 429, "rate_limited", retry=True)
                    expected = {A: {"outcomes": {"completed": 2, "admission_rejected": 1, "quota_rejected": 1}, "attempts": 2},
                                B: {"outcomes": {"completed": 1}, "attempts": 1}}
                elif name == "rate-limit":
                    successful(case, "a-burst", gateway.open())
                    gateway.state(active=0, queued=0)
                    rejected(case, "a_rate_first", gateway.open(), 429, "rate_limited", retry=True)
                    check(case, "rate_rejection_does_not_call_upstream", len(upstream.snapshot()) == 1)
                    successful(case, "b_rate_independent", gateway.open(key="b"))
                    rejected(case, "a_rate_repeated", gateway.open(), 429, "rate_limited", retry=True)
                    check(case, "repeat_rejection_does_not_call_upstream", len(upstream.snapshot()) == 2)
                    expected = {A: {"outcomes": {"completed": 1, "quota_rejected": 2}, "attempts": 1},
                                B: {"outcomes": {"completed": 1}, "attempts": 1}}
                elif name == "tenant-limits":
                    rejected(case, "a_output_limit", gateway.open(maximum=9), 400, "invalid_request")
                    value = payload("success")
                    value["max_tokens"] = 8
                    padded = json.dumps(value).encode() + b" " * 600
                    rejected(case, "a_body_limit", gateway.open(raw=padded), 413, "request_too_large")
                    check(case, "tenant_input_limits_prevent_upstream", not upstream.snapshot())
                    first = held(case, "a_deadline", gateway, maximum=8)
                    other = gateway.open("hold", key="b", raw=json.dumps(payload("hold")).encode() + b" " * 600)
                    check(case, "b_independent_stream_started", FRAGMENTS[0].encode() in other.first_event())
                    wire_check(case, "a_deadline", first.read(), status=200, done=False, error=True)
                    wait_for(lambda: upstream.snapshot()[0]["disconnected"], label="tenant deadline closes upstream")
                    state = gateway.state(active=1, queued=0)
                    check(case, "b_deadline_independent", state["admission"]["tenants"][B]["active"] == 1
                        and upstream.snapshot()[1]["disconnected"] is False)
                    upstream.release.set()
                    successful(case, "b_body_and_output_limits_independent", other)
                    expected = {A: {"outcomes": {"invalid_request": 2, "timeout": 1}, "attempts": 1},
                                B: {"outcomes": {"completed": 1}, "attempts": 1}}
                elif name == "stream-disconnect":
                    first = held(case, "a_disconnect", gateway)
                    first.close()
                    wait_for(lambda: upstream.snapshot()[0]["disconnected"], label="tenant stream disconnect closes upstream")
                    gateway.state(active=0, queued=0)
                    successful(case, "a_capacity_reused", gateway.open())
                    successful(case, "b_unaffected", gateway.open(key="b"))
                    expected = {A: {"outcomes": {"cancelled": 1, "completed": 1}, "attempts": 2},
                                B: {"outcomes": {"completed": 1}, "attempts": 1}}
                elif name == "key-rotation":
                    successful(case, "a_original_key", gateway.open())
                    successful(case, "a_rotated_key", gateway.open(key="a-rotated"))
                    rejected(case, "unknown_rotated_key", gateway.open(key="unknown"), 401, "unauthorized")
                    status, own = gateway.get("/status", key="a-rotated")
                    check(case, "rotated_key_keeps_same_tenant", status == 200 and own["tenant_id"] == A
                        and own["counters"]["requests_seen"] == 2)
                    auth_failed = 1
                    expected = {A: {"outcomes": {"completed": 2}, "attempts": 2}}
                elif name == "shutdown":
                    held(case, "a_shutdown", gateway)
                    held(case, "b_shutdown", gateway, key="b")
                    gateway.open()
                    gateway.open(key="b")
                    gateway.state(active=2, queued=2)
                    check(case, "both_queues_not_sent_upstream", len(upstream.snapshot()) == 2)
                    gateway.stop()
                    wait_for(lambda: len(upstream.snapshot()) == 2 and
                        all(row["disconnected"] for row in upstream.snapshot()), label="both tenants disconnect on shutdown")
                    check(case, "shutdown_closed_both_upstream_connections", all(row["disconnected"] for row in upstream.snapshot()))
                    expected = {A: {"outcomes": {"cancelled": 2}, "attempts": 1},
                                B: {"outcomes": {"cancelled": 2}, "attempts": 1}}
                else:
                    raise ValueError("unknown tenant fixture scenario")
                if name != "shutdown":
                    case["status_before_shutdown"] = gateway.state(active=0, queued=0)
            expected_attempts = sum(value["attempts"] for value in expected.values())
            snapshot = upstream.snapshot()
            check(case, "owned_gateway_stopped", gateway.returncode in (0, -signal.SIGTERM))
            check(case, "no_forced_kill", gateway.forced is False)
            check(case, "actual_upstream_request_count", len(snapshot) == expected_attempts)
            check(case, "upstream_requests_valid", all(row["valid"] for row in snapshot))
            check(case, "no_fixture_wait_exhausted", all(not row.get("fixture_wait_expired") for row in snapshot))
            check(case, "credentials_and_tenant_selectors_not_forwarded", len(upstream.header_records) == expected_attempts
                and all(not any(row.values()) for row in upstream.header_records))
            case["transport"] = {"upstream_requests": snapshot, "upstream_headers": upstream.header_records,
                "gateway_exit_code": gateway.returncode, "forced_kill": gateway.forced}
        audit(case, directory, gateway, expected, auth_failed=auth_failed, forbidden=forbidden)
    except Exception as exc:
        case["failure"] = {"type": type(exc).__name__}
    finally:
        if gateway is not None:
            protect_artifacts(case, directory, gateway)
    case["passed"] = bool(case["checks"]) and all(item["passed"] for item in case["checks"]) and "failure" not in case
    case["artifacts"] = [{"path": path.relative_to(directory).as_posix(), "bytes": path.stat().st_size,
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in sorted(directory.rglob("*")) if path.is_file()]
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="New directory for credential-free tenant fixture evidence")
    args = parser.parse_args()
    output = Path(args.output_dir).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except OSError as exc:
        parser.error(f"output directory must be new and writable ({type(exc).__name__})")
    summary = {"schema_version": 1, "validator": "authenticated-tenant-asgi-cpu-fixtures",
        "specpilot_version": __version__, "python_version": platform.python_version(),
        "contains_fixture_data": True, "source": "synthetic_uvicorn_and_localhost_http",
        "model_download_started": False, "model_execution_verified": False,
        "engine_abort_verified": False, **{name: False for name in FALSE_CLAIMS},
        "github_actions": os.environ.get("GITHUB_ACTIONS") == "true", "started_at_utc": now(),
        "finished_at_utc": None, "cases": [], "passed": False}
    for name in ("access-boundary", "eligible-fifo", "tenant-capacity", "global-capacity",
                 "rate-limit", "tenant-limits", "queued-disconnect", "stream-disconnect", "key-rotation", "shutdown"):
        directory = output / "cases" / name
        directory.mkdir(parents=True, exist_ok=False)
        case = exercise(name, directory)
        summary["cases"].append(case)
        summary["finished_at_utc"] = now()
        write_json(output / "tenancy_validation.json", summary)
        print(f"{name}: {'passed' if case['passed'] else 'failed'}", flush=True)
    summary["passed"] = all(case["passed"] for case in summary["cases"])
    summary["status"] = "passed" if summary["passed"] else "failed"
    summary["checks_run"] = sum(len(case["checks"]) for case in summary["cases"])
    summary["checks_passed"] = sum(item["passed"] for case in summary["cases"] for item in case["checks"])
    summary["finished_at_utc"] = now()
    write_json(output / "tenancy_validation.json", summary)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
