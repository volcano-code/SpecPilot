#!/usr/bin/env python3
"""Exercise text applications and complete offered-request accounting over TLS.

The application client and all four deployed containers are real. The upstream
is a deliberately bounded CPU HTTP/SSE fixture, with private in-memory payload
matching. Timing, token usage and output are synthetic, not model performance
or semantic-quality evidence. Existing two-hour acceptance is a separate gate.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import secrets
import socket
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from specpilot.io import write_json
from specpilot.observability import replay_observations
from validate_service import (FRAGMENTS, MODEL, PRIVATE_ERROR, RESPONSE_ID,
                              UpstreamHandler, UpstreamServer, now, wait_for)
from validate_service_deployment import (CommandFailure, PORT, UPLOAD_MANIFEST,
    check, digest, file_record, protect_artifacts, seal_artifacts)
from validate_service_stack import (GRAFANA_PORT, HTTPS_PORT, PROMETHEUS_PORT,
                                    StackAcceptance)


SUMMARY = "application_validation.json"
MAX_ARTIFACT_BYTES = 32 * 1024 * 1024
MAX_ARTIFACT_FILES = 160
MAX_FIXTURE_REQUESTS = 64
MAX_FIXTURE_CAPACITY = 128
INPUT_CANARY = "application-private-input-canary"
TENANTS = ("t001", "t002")
MODES = frozenset({"success", "hold", "gap", "malformed"})


def verify_artifacts(directory):
    """A separate upload invocation checks scan completion, budgets and hashes."""
    directory = Path(directory).resolve()
    report = json.loads((directory / SUMMARY).read_text())
    manifest = json.loads((directory / UPLOAD_MANIFEST).read_text())
    if (set(manifest) != {"schema_version", "files"} or manifest.get("schema_version") != 1
            or report.get("safe_to_upload") is not True
            or report.get("privacy", {}).get("scan_complete") is not True
            or report.get("privacy", {}).get("secrets_included") is not False):
        raise ValueError("Artifact privacy scan was not completed")
    paths = list(directory.rglob("*"))
    if any(path.is_symlink() or not (path.is_file() or path.is_dir()) for path in paths):
        raise ValueError("Artifact contains an unsupported filesystem entry")
    actual = [file_record(path, directory) for path in sorted(paths)
              if path.is_file() and path != directory / UPLOAD_MANIFEST]
    if (actual != manifest.get("files") or len(actual) > MAX_ARTIFACT_FILES
            or sum(row["bytes"] for row in actual) > MAX_ARTIFACT_BYTES):
        raise ValueError("Artifact changed or exceeded its evidence budget")
    return True


def payload_key(value):
    """Private lookup only; neither payload nor its hash becomes public evidence."""
    return hashlib.sha256(json.dumps({name: value[name] for name in (
        "model", "messages", "max_tokens")}, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class ApplicationUpstream(UpstreamServer):
    """Own bounded fixture history and the exact payloads expected this case."""

    def __init__(self, *, max_requests=MAX_FIXTURE_REQUESTS):
        if type(max_requests) is not int or not 1 <= max_requests <= MAX_FIXTURE_CAPACITY:
            raise ValueError("Fixture request budget must be an integer from 1 to 128")
        super().__init__()
        self.max_requests = max_requests
        self.RequestHandlerClass = ApplicationUpstreamHandler
        self.expected = {}
        self.header_records, self.canaries = [], []
        self.closed = threading.Event()
        self.case_index = -1

    def configure(self, plan, modes):
        if len(modes) != len(plan["requests"]) or any(mode not in MODES for mode in modes):
            raise ValueError("Fixture modes do not match the fixed plan")
        expected = {}
        for index, (request, mode) in enumerate(zip(plan["requests"], modes)):
            key = payload_key({"model": plan["model"], **request})
            if key in expected:
                raise ValueError("Fixture payloads must identify distinct requests")
            expected[key] = {"request_id": f"r{index + 1:06d}", "mode": mode, "seen": False,
                "released": threading.Event(), "first_received": threading.Event()}
        with self.lock:
            self.case_index += 1
            self.expected = expected
        return {entry["request_id"]: entry for entry in expected.values()}

    def release_current(self):
        with self.lock:
            for entry in self.expected.values():
                entry["released"].set()


class ApplicationUpstreamHandler(UpstreamHandler):
    """Validate realistic messages without retaining user inputs or output text."""

    def wait_condition(self, entry, name, index, *, timeout=8):
        deadline = time.monotonic() + timeout
        while not entry[name].is_set() and not self.server.closed.is_set():
            if self.peer_closed():
                self.update(index, disconnected=True)
                return False
            if time.monotonic() >= deadline:
                self.update(index, fixture_wait_expired=True)
                return False
        return not self.server.closed.is_set()

    def do_POST(self):
        index = None
        self.connection.settimeout(5)
        self.close_connection = True
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                raise ValueError("Fixture request size")
            value = json.loads(self.rfile.read(length))
            required = {"model", "messages", "max_tokens", "stream", "stream_options", "temperature", "n"}
            valid = (self.path == "/v1/chat/completions" and set(value) == required
                and value.get("model") == MODEL and value.get("stream") is True
                and value.get("stream_options") == {"include_usage": True}
                and value.get("temperature") == 0 and value.get("n") == 1)
            with self.server.lock:
                if len(self.server.records) >= self.server.max_requests:
                    raise ValueError("Fixture request budget exhausted")
                entry = self.server.expected.get(payload_key(value)) if valid else None
                valid = bool(valid and entry is not None and not entry["seen"])
                index = len(self.server.records)
                self.server.records.append({"index": index, "case_index": self.server.case_index,
                    "request_id": entry["request_id"] if valid else None,
                    "mode": entry["mode"] if valid else "invalid", "valid": valid,
                    "disconnected": False, "finished": False})
                self.server.header_records.append({
                    "authorization_present": bool(self.headers.get_all("Authorization")),
                    "tenant_selector_present": any(self.headers.get(name) is not None for name in
                        ("x-specpilot-tenant-id", "x-tenant-id", "x-specpilot-tenant")),
                    "credential_canary_present": any(secret in header
                        for _, header in self.headers.items() for secret in self.server.canaries)})
                if valid:
                    entry["seen"] = True
            if not valid:
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            common = {"id": RESPONSE_ID, "object": "chat.completion.chunk", "model": MODEL}
            self.event({**common, "choices": [{"index": 0, "delta": {
                "role": "assistant", "content": FRAGMENTS[0]}, "finish_reason": None}]})
            self.update(index, first_content_sent=True)
            if entry["mode"] == "hold" and not self.wait_condition(entry, "released", index):
                return
            if entry["mode"] == "gap":
                # Start the injected gap only after the real application callback
                # received the first fragment. Proxy buffering cannot hide it.
                if not self.wait_condition(entry, "first_received", index):
                    return
                self.server.closed.wait(.35)
            if entry["mode"] == "malformed":
                self.event('{"broken": "' + PRIVATE_ERROR)
                return
            self.event({**common, "choices": [{"index": 0, "delta": {
                "content": FRAGMENTS[1]}, "finish_reason": None}]})
            self.event({**common, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            self.event({**common, "choices": [], "usage": {
                "prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}})
            self.event("[DONE]")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if index is not None:
                self.update(index, handler_exception=type(exc).__name__)
        finally:
            if index is not None:
                self.update(index, finished=True)


@contextmanager
def application_upstream(*, max_requests=MAX_FIXTURE_REQUESTS):
    server = ApplicationUpstream(max_requests=max_requests)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .025})
    thread.start()
    try:
        yield server
    finally:
        server.closed.set()
        server.release_current()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        if thread.is_alive():
            raise RuntimeError("Application fixture listener did not stop")


def fixture_request(case, ordinal, tenant, *, arrival=0, deadline=10, gap_slo=8):
    """Representative text workloads; fixture behavior is not in the app schema."""
    from specpilot.application_workload import coding_messages, rag_messages
    marker = f"{INPUT_CANARY}:{case}:{ordinal}"
    if tenant == TENANTS[0]:
        workload = "coding"
        messages = coding_messages(
            "Review this retry loop for correctness. " + marker,
            "def retry(operation, attempts):\n    for _ in range(attempts):\n        return operation()\n")
    else:
        workload = "rag"
        messages = rag_messages(
            "How should a failed deployment be rolled back? " + marker,
            [{"id": "operations", "text": "Keep the prior image digest and configuration; stop new admission, drain active work, then restore the prior deployment."},
             {"id": "readiness", "text": "Admission readiness does not establish that the model or its GPU is ready."}])
    return {"tenant": tenant, "workload": workload, "arrival_s": arrival,
            "messages": messages, "max_tokens": 32, "deadline_s": deadline,
            "slo": {"ttft_s": 8, "gap_s": gap_slo, "e2e_s": 9}}


def fixture_plan(name, *, max_concurrency=8):
    if name == "balanced":
        rows = [fixture_request(name, index, TENANTS[index % 2], arrival=(index // 2) * .5)
                for index in range(8)]
        modes = ["success"] * 8
    elif name == "tenant-burst":
        rows = [fixture_request(name, index, TENANTS[0] if index < 6 else TENANTS[1])
                for index in range(8)]
        modes = ["hold"] * 8
    elif name == "stream-gap":
        rows = [fixture_request(name, 0, TENANTS[0], gap_slo=.05),
                fixture_request(name, 1, TENANTS[1])]
        modes = ["gap", "success"]
    elif name == "client-queue":
        max_concurrency = 1
        rows = [fixture_request(name, 0, TENANTS[0]),
                fixture_request(name, 1, TENANTS[0], deadline=.05),
                fixture_request(name, 2, TENANTS[1])]
        modes = ["gap", "success", "success"]
    elif name == "partial-failure":
        rows = [fixture_request(name, 0, TENANTS[0], deadline=.8),
                fixture_request(name, 1, TENANTS[1])]
        modes = ["hold", "malformed"]
    elif name in {"recovery", "wrong-ca"}:
        rows = [fixture_request(name, index, tenant) for index, tenant in enumerate(TENANTS)]
        modes = ["success", "success"]
    else:
        raise ValueError("Unknown fixed application case")
    return {"schema_version": 1, "model": MODEL, "max_concurrency": max_concurrency,
            "requests": rows}, modes


class ApplicationAcceptance(StackAcceptance):
    def __init__(self, output, image):
        super().__init__(output, image, cycles=1)
        self.canaries.append(INPUT_CANARY)
        self.executions = []
        self.report.update(validator="linux-application-workload-cpu-acceptance",
            source="application_client_and_actual_tls_stack_with_synthetic_upstream",
            application_execution_verified=False, offered_accounting_verified=False,
            semantic_quality_verified=False, application_protocol_complete=False,
            evidence_budget={"max_files": MAX_ARTIFACT_FILES, "max_bytes": MAX_ARTIFACT_BYTES,
                             "max_fixture_requests": MAX_FIXTURE_REQUESTS})

    def credentials(self, upstream):
        super().credentials(upstream)
        token = secrets.token_urlsafe(48)
        verifier = digest(token.encode())
        self.keys["secondary"] = token
        self.canaries.extend((token, verifier))
        upstream.canaries.extend((token, verifier))
        path = self.config_dir / "service.json"
        value = json.loads(path.read_text())
        value.update(max_active_requests=2, max_queued_requests=2, request_timeout_s=10,
                     max_request_bytes=32768, max_output_tokens=64)
        first = value["access"]["tenants"][0]
        first.update(tenant_id=TENANTS[0], request_timeout_s=10, max_request_bytes=32768,
                     max_output_tokens=64)
        second = {**first, "tenant_id": TENANTS[1], "token_sha256": [verifier]}
        value["access"]["tenants"] = [first, second]
        path.chmod(0o600)
        path.write_text(json.dumps(value, allow_nan=False))
        path.chmod(0o400)

    async def release_burst(self, upstream, before_seen, before_failed):
        """Release only after all eight planned arrivals hit bounded admission."""
        deadline = asyncio.get_running_loop().time() + 8
        while asyncio.get_running_loop().time() < deadline:
            code, raw, _ = await asyncio.to_thread(self.get, "/status", "admin")
            state = json.loads(raw)
            gate, counters = state.get("admission", {}), state.get("counters", {})
            if (code == 200 and counters.get("requests_seen") == before_seen + 8
                    and counters.get("requests_failed") == before_failed + 4
                    and gate.get("active") == 2 and gate.get("queued") == 2):
                self.require("burst_observed_two_active_two_queued_four_rejections", True)
                self.report["burst_release"] = {"planned_arrivals": 8, "observed_active": 2,
                    "observed_queued": 2, "observed_rejected": 4,
                    "release_condition": "all_offered_arrivals_accounted_at_gateway"}
                upstream.release_current()
                return
            await asyncio.sleep(.025)
        raise TimeoutError("Fixed tenant burst did not reach its observed admission barrier")

    def application_endpoint(self, name):
        return {"base_url": f"https://127.0.0.1:{HTTPS_PORT}",
                "ca_file": self.tls / ("wrong-ca.crt" if name == "wrong-ca" else "ca.crt")}

    async def dispatch(self, name, plan, upstream, destination):
        from specpilot.application import run_application
        entries = upstream.configure(plan, self.current_modes)
        received = {request_id: [] for request_id in entries}

        async def on_content(request_id, fragment):
            if request_id not in received or len(received[request_id]) >= 2:
                raise ValueError("Application received unexpected fixture content")
            received[request_id].append(fragment)
            if len(received[request_id]) == 1:
                entries[request_id]["first_received"].set()

        before = self.status()
        worker = asyncio.create_task(run_application(plan, **self.application_endpoint(name),
            credentials={TENANTS[0]: self.keys["tenant"], TENANTS[1]: self.keys["secondary"]},
            output_dir=destination, on_content=on_content))
        try:
            if name == "tenant-burst":
                await self.release_burst(upstream, before["counters"]["requests_seen"],
                                         before["counters"]["requests_failed"])
            result = await worker
        finally:
            upstream.release_current()
            if not worker.done():
                worker.cancel()
                try:
                    await worker
                except asyncio.CancelledError:
                    pass
        return result, received

    def run_case(self, name, upstream):
        from specpilot.application import replay_application_run
        self.stage_start("application-" + name)
        plan, self.current_modes = fixture_plan(name)
        for request in plan["requests"]:
            self.canaries.extend(message["content"] for message in request["messages"])
        destination = self.output / "applications" / name
        result, received = asyncio.run(self.dispatch(name, plan, upstream, destination))
        self.status()
        replayed = replay_application_run(destination)
        self.require(name + "_independent_application_replay_matches", replayed == result)
        self.require(name + "_complete_offered_accounting",
            result.get("evidence_valid") is True and result.get("accounting_complete") is True
            and result.get("capture_complete") is True
            and result.get("offered") == len(plan["requests"]))
        observations = replay_observations(destination / "observations")
        self.require(name + "_client_capture_replays", observations.get("capture_complete") is True)
        rows = observations["requests"]
        outcomes = Counter(row["outcome"] for row in rows)
        expected = {
            "balanced": {"completed": 8},
            "tenant-burst": {"completed": 4, "http_error": 4},
            "stream-gap": {"completed": 2},
            "client-queue": {"completed": 2, "client_queue_timeout": 1},
            "partial-failure": {"timeout": 1, "protocol_error": 1},
            "recovery": {"completed": 2},
            "wrong-ca": {"network_error": 2},
        }[name]
        self.require(name + "_all_terminal_outcomes_match", dict(outcomes) == expected)
        for row in rows:
            fragments = received[row["request_id"]]
            expected_content = list(FRAGMENTS) if row["outcome"] == "completed" else (
                [FRAGMENTS[0]] if name == "partial-failure" else [])
            self.require(name + "_" + row["request_id"] + "_actual_application_content",
                         fragments == expected_content)
        if name == "stream-gap":
            self.require("completed_gap_miss_is_not_goodput", result.get("good_requests") == 1
                and result.get("slo_attainment_offered") == .5
                and result.get("all_requests_slo_passed") is False)
        if name == "client-queue":
            expired = next(row for row in rows if row["request_id"] == "r000002")
            self.require("client_queue_expiry_has_no_http_attempt", expired["attempts"] == []
                and expired["outcome"] == "client_queue_timeout")
        if name == "tenant-burst":
            rejected = [row for row in rows if row["outcome"] == "http_error"]
            self.require("burst_rejections_remain_in_offered_denominator", result.get("offered") == 8
                and result.get("good_requests") == 4 and result.get("slo_attainment_offered") == .5
                and all(row["attempts"][-1]["http_status"] == 429 for row in rejected))
        self.executions.append({"case": name, "directory": destination, "result": result,
                                "observations": observations})
        self.report.setdefault("applications", []).append({"case": name,
            "plan": file_record(destination / "plan.json", self.output),
            "report": file_record(destination / "report.json", self.output),
            "delivery": file_record(destination / "delivery.json", self.output),
            "offered": len(plan["requests"]), "outcomes": dict(outcomes),
            "attempts": observations["counts"]["attempts_started"],
            "good_requests": result.get("good_requests"),
            "slo_attainment_offered": result.get("slo_attainment_offered"),
            "duration_s": result.get("duration_s"), "replay_matches": True})

    def reconcile(self, upstream):
        self.stage_start("application-to-gateway-and-backend-reconciliation")
        state = self.status()
        self.require("all_application_capacity_released", all(gate[key] == 0
            for gate in (state["admission"], *state["admission"]["tenants"].values())
            for key in ("active", "queued", "live_tickets")))
        self.require("expected_gateway_aggregate_application_counts",
            state["counters"]["requests_seen"] == 24
            and state["counters"]["requests_completed"] == 18
            and state["counters"]["requests_failed"] == 6
            and state["counters"]["recording_failures"] == state["counters"]["cleanup_failures"] == 0)
        self.monitoring(completed=18)
        runs = self.run_directories()
        self.require("one_application_gateway_lifetime", len(runs) == 1)
        self.stop(self.compose_ids["gateway"], "application-run")
        service = replay_observations(runs[0] / "observations")
        self.require("closed_application_gateway_capture_replays", service.get("capture_complete") is True
            and service["counts"]["requests_registered"] == service["counts"]["requests_finished"] == 24
            and service["counts"]["attempts_started"] == service["counts"]["attempts_finished"] == 20)
        service_rows = {row["request_id"]: row for row in service["requests"]}
        bound = {}
        outcomes = Counter(row["outcome"] for row in service_rows.values())
        self.require("gateway_terminal_outcomes_preserve_injected_failures",
            outcomes["completed"] == 18 and outcomes["protocol_error"] == 1
            and outcomes["quota_rejected"] + outcomes["admission_rejected"] == 4
            and outcomes["cancelled"] + outcomes["timeout"] == 1
            and sum(outcomes.values()) == 24)
        for case_index, execution in enumerate(self.executions):
            directory = execution["directory"]
            plan = json.loads((directory / "plan.json").read_text())
            deliveries = json.loads((directory / "delivery.json").read_text())["requests"]
            planned = {row["request_id"]: row for row in plan["requests"]}
            observed = {row["request_id"]: row for row in execution["observations"]["requests"]}
            for delivery in deliveries:
                request_id = delivery["request_id"]
                gateway_id = delivery["gateway_request_id"]
                client = observed[request_id]
                if gateway_id is None:
                    self.require(execution["case"] + "_" + request_id + "_no_gateway_identity_expected",
                        client["outcome"] == "client_queue_timeout"
                        or (execution["case"] == "wrong-ca" and client["outcome"] == "network_error"
                            and client["attempts"][-1]["http_status"] is None))
                    continue
                self.require(execution["case"] + "_" + request_id + "_unique_gateway_identity",
                    gateway_id in service_rows and gateway_id not in bound)
                gateway = service_rows[gateway_id]
                self.require(execution["case"] + "_" + request_id + "_authenticated_tenant_matches",
                    gateway["tenant_id"] == planned[request_id]["tenant_id"])
                allowed = {"completed": {"completed"}, "http_error": {"quota_rejected", "admission_rejected"},
                           "protocol_error": {"protocol_error"}, "timeout": {"cancelled", "timeout"}}
                self.require(execution["case"] + "_" + request_id + "_client_gateway_outcomes_reconcile",
                    gateway["outcome"] in allowed.get(client["outcome"], set()))
                if client["outcome"] == "http_error":
                    self.require(execution["case"] + "_" + request_id + "_overload_has_no_backend_attempt",
                                 gateway["attempts"] == [])
                bound[gateway_id] = {"case_index": case_index, "request_id": request_id,
                                     "attempts": len(gateway["attempts"])}
        self.require("every_gateway_request_joins_exactly_one_offered_request", set(bound) == set(service_rows))
        wait_for(lambda: all(row["finished"] for row in upstream.snapshot()),
                 label="all application fixture handlers finished")
        records = upstream.snapshot()
        expected_attempts = {(row["case_index"], row["request_id"])
                             for row in bound.values() if row["attempts"] == 1}
        actual_attempts = {(row["case_index"], row["request_id"]) for row in records}
        self.require("every_backend_attempt_matches_a_private_payload_and_gateway_attempt",
            len(records) == len(actual_attempts) == len(expected_attempts) == 20
            and actual_attempts == expected_attempts
            and all(row["valid"] and row["finished"] and not row.get("fixture_wait_expired")
                    and not row.get("handler_exception") for row in records))
        self.require("application_deadline_closed_actual_upstream_socket",
            sum(row["disconnected"] for row in records) == 1
            and any(row["case_index"] == 4 and row["request_id"] == "r000001"
                    and row["disconnected"] for row in records))
        headers = upstream.header_records
        self.require("all_application_credentials_and_tenant_selectors_stayed_private",
            len(headers) == 20 and all(not any(row.values()) for row in headers))
        self.require("all_twenty_seven_offered_requests_have_terminal_client_outcomes",
            sum(row["observations"]["counts"]["requests_registered"] for row in self.executions) == 27
            and sum(row["observations"]["counts"]["requests_finished"] for row in self.executions) == 27
            and sum(row["observations"]["counts"]["attempts_started"] for row in self.executions) == 26
            and sum(row["observations"]["counts"]["requests_completed"] for row in self.executions) == 18)
        self.audit_run(runs[0], "gateway", requests=24, attempts=20, outcomes=dict(outcomes))
        self.report["reconciliation"] = {"offered": 27, "client_terminal": 27, "client_attempts": 26,
            "gateway_registered": 24, "gateway_terminal": 24, "backend_attempts": 20,
            "completed": 18, "client_failures": 9, "gateway_outcomes": dict(outcomes),
            "all_gateway_identities_bound": True, "all_backend_payloads_matched": True,
            "upstream_closed_on_client_deadline": True,
            "private_payload_hashes_retained": False}
        self.report["upstream"] = {"requests": records, "header_checks": headers,
            "bounded_history_capacity": MAX_FIXTURE_REQUESTS, "request_bodies_retained": False}
        self.report["application_protocol_complete"] = True
        self.report["application_execution_verified"] = True
        self.report["offered_accounting_verified"] = True

    def exercise(self):
        self.source_and_build()
        self.report["source_context"]["artifact_name"] = os.environ.get("SPECPILOT_APPLICATION_ARTIFACT")
        packages = sorted(({"name": distribution.metadata["Name"], "version": distribution.version}
            for distribution in importlib.metadata.distributions()), key=lambda value: value["name"].lower())
        write_json(self.output / "application-host-packages.json", {"packages": packages,
            "scope": "host application client; container dependencies are recorded separately"})
        self.require("host_application_client_uses_pinned_httpx",
                     importlib.metadata.version("httpx") == "0.28.1")
        for port in (PORT, HTTPS_PORT, PROMETHEUS_PORT, GRAFANA_PORT):
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", port))
        self.images_and_certificates()
        with application_upstream() as upstream:
            self.prepare(upstream)
            write_json(self.output / "application-source-context.json", {"files": [file_record(ROOT / relative, ROOT)
                for relative in ("scripts/validate_application.py", "specpilot/application.py",
                    "specpilot/application_client.py", "specpilot/application_workload.py",
                    ".github/workflows/application-acceptance.yml", "tests/test_application_acceptance.py")]})
            self.runtime()
            self.require("application_readiness_has_no_backend_attempt", not upstream.snapshot())
            for name in ("balanced", "tenant-burst", "stream-gap", "client-queue", "partial-failure", "recovery", "wrong-ca"):
                self.run_case(name, upstream)
            self.reconcile(upstream)

    def finish(self):
        protect_artifacts(self.report, self.output, self.canaries)
        files = [path for path in self.output.rglob("*") if path.is_file()]
        check(self.report, "application_retained_evidence_within_budget",
            len(files) + 1 <= MAX_ARTIFACT_FILES
            and sum(path.stat().st_size for path in files) + 1024 * 1024 <= MAX_ARTIFACT_BYTES)
        self.report["finished_at_utc"] = now()
        self.report["checks_run"] = len(self.report["checks"])
        self.report["checks_passed"] = sum(row["passed"] for row in self.report["checks"])
        self.report["passed"] = (bool(self.report["checks"]) and all(row["passed"] for row in self.report["checks"])
            and "failure" not in self.report and all(self.report.get(key) is True for key in (
                "application_protocol_complete", "application_execution_verified", "offered_accounting_verified",
                "container_execution_verified", "tls_execution_verified", "prometheus_execution_verified",
                "grafana_execution_verified")))
        if not self.report["passed"]:
            self.report["application_execution_verified"] = False
            self.report["offered_accounting_verified"] = False
        self.report["safe_to_upload"] = True
        write_json(self.output / SUMMARY, self.report)
        if any(secret.encode() in path.read_bytes() for path in self.output.rglob("*")
               if path.is_file() for secret in self.canaries):
            raise RuntimeError("Final artifact privacy check failed")
        seal_artifacts(self.output)
        verify_artifacts(self.output)
        print("application acceptance: " + ("passed" if self.report["passed"] else "failed"), flush=True)
        return 0 if self.report["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-dir", help="New directory for bounded sanitized evidence")
    action.add_argument("--verify-artifacts", help="Independently verify the completed scan and hashes")
    parser.add_argument("--image", default="specpilot-service:dev12-application-acceptance")
    args = parser.parse_args(argv)
    if args.verify_artifacts:
        try:
            verify_artifacts(args.verify_artifacts)
        except (OSError, ValueError, TypeError, KeyError):
            print("Artifact upload blocked: scan missing, incomplete, changed or over budget.", file=sys.stderr)
            return 1
        print("Sanitized application artifact manifest verified.")
        return 0
    if re.fullmatch(r"[a-z0-9][a-z0-9._/-]*(?::[A-Za-z0-9][A-Za-z0-9._-]{0,127})?", args.image) is None:
        parser.error("--image must be a local Docker image tag")
    output = Path(args.output_dir).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except OSError:
        parser.error("output directory must be new and writable")
    acceptance = ApplicationAcceptance(output, args.image)
    try:
        acceptance.exercise()
    except Exception as exc:
        acceptance.report["failure"] = {"stage": acceptance.stage, "type": type(exc).__name__}
        if isinstance(exc, CommandFailure):
            acceptance.report["failure"]["exit_code"] = exc.returncode
    finally:
        try:
            acceptance.cleanup()
        except Exception as exc:
            acceptance.report["cleanup_failure"] = {"type": type(exc).__name__}
            check(acceptance.report, "cleanup_completed", False)
    return acceptance.finish()


if __name__ == "__main__":
    raise SystemExit(main())
