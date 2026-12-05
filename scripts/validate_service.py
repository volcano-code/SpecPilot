#!/usr/bin/env python3
"""Retain actual loopback ASGI admission/cancellation evidence; no model or GPU."""

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
import os
from pathlib import Path
import platform
import select
import signal
import socket
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot import __version__
from specpilot.io import write_json
from specpilot.observability import replay_observations


MODEL = "service-fixture-model-canary"
PROMPT = "service-fixture-prompt-canary:"
FRAGMENTS = ("service-first-content-canary", "service-final-content-canary")
RESPONSE_ID = "service-upstream-identifier-canary"
PRIVATE_ERROR = "private-malformed-upstream-canary"
FALSE_CLAIMS = ("gpu_execution_verified", "engine_phase_timings_available",
                "round_linkage_available", "eligible_for_training", "performance_claims_allowed")


def now():
    return datetime.now(timezone.utc).isoformat()


def check(case, name, result):
    case["checks"].append({"name": name, "passed": result is True})


def wait_for(predicate, *, timeout=8, label="fixture condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        threading.Event().wait(.025)
    raise TimeoutError(label)


class UpstreamServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self):
        super().__init__(("127.0.0.1", 0), UpstreamHandler)
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.records = []

    def snapshot(self):
        with self.lock:
            return [dict(record) for record in self.records]


class UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def event(self, value):
        encoded = value if isinstance(value, str) else json.dumps(value, allow_nan=False)
        self.wfile.write(("data: " + encoded + "\n\n").encode())
        self.wfile.flush()

    def update(self, index, **values):
        with self.server.lock:
            self.server.records[index].update(values)

    def peer_closed(self):
        readable, _, _ = select.select([self.connection], [], [], .025)
        if not readable:
            return False
        try:
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def do_POST(self):
        index = None
        self.connection.settimeout(5)
        self.close_connection = True
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 256 * 1024:
                raise ValueError("fixture request size")
            payload = json.loads(self.rfile.read(length))
            text = payload["messages"][-1]["content"]
            mode = text.removeprefix(PROMPT)
            valid = (self.path == "/v1/chat/completions" and payload.get("model") == MODEL
                     and payload.get("stream") is True
                     and payload.get("stream_options", {}).get("include_usage") is True
                     and text.startswith(PROMPT) and mode in {"success", "hold", "malformed"})
            with self.server.lock:
                index = len(self.server.records)
                self.server.records.append({"index": index, "mode": mode if valid else "invalid",
                                            "valid": valid, "disconnected": False, "finished": False})
            if not valid:
                self.send_error(400)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            common = {"id": RESPONSE_ID, "object": "chat.completion.chunk", "model": MODEL}
            self.event({**common, "choices": [{"index": 0, "delta": {
                "role": "assistant", "content": FRAGMENTS[0]}, "finish_reason": None}]})
            self.update(index, first_content_sent=True)
            if mode == "hold":
                deadline = time.monotonic() + 12
                while not self.server.release.is_set():
                    if self.peer_closed():
                        self.update(index, disconnected=True)
                        return
                    if time.monotonic() >= deadline:
                        self.update(index, fixture_wait_expired=True)
                        return
            if mode == "malformed":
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
def upstream_fixture():
    server = UpstreamServer()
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


def payload(mode):
    return {"model": MODEL, "messages": [{"role": "user", "content": PROMPT + mode}],
            "max_tokens": 16, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}


class ClientRequest:
    def __init__(self, port, mode, *, timeout_ms=None):
        self.connection = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
        self.response = None
        self.prefix = b""
        headers = {"Content-Type": "application/json", "Connection": "close"}
        if timeout_ms is not None:
            headers["x-specpilot-timeout-ms"] = str(timeout_ms)
        self.connection.request("POST", "/v1/chat/completions", json.dumps(payload(mode)), headers)
        self.transport = self.connection.sock

    def headers(self):
        if self.response is None:
            self.response = self.connection.getresponse()
        return self.response

    def first_event(self):
        response = self.headers()
        while not self.prefix.endswith(b"\n\n"):
            line = response.readline()
            if not line:
                raise EOFError("fixture gateway ended before content")
            self.prefix += line
            if len(self.prefix) > 256 * 1024:
                raise ValueError("fixture first event too large")
        return self.prefix

    def read(self):
        response = self.headers()
        return response.status, self.prefix + response.read()

    def close(self):
        if self.transport is not None:
            try:
                self.transport.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self.response is not None:
            self.response.close()
        self.connection.close()


class Gateway:
    def __init__(self, directory, upstream):
        self.directory, self.upstream = directory, upstream
        self.process = None
        self.clients = []
        self.forced = False
        self.logs = []
        self.returncode = None
        self.stop_elapsed_s = None

    def __enter__(self):
        config = {"schema_version": 1, "upstream_base_url":
                  f"http://127.0.0.1:{self.upstream.server_address[1]}", "model": MODEL,
                  "max_active_requests": 1, "max_queued_requests": 1,
                  "request_timeout_s": 6, "max_output_tokens": 32,
                  "shutdown_timeout_s": 1}
        config_path = self.directory / "config.json"
        write_json(config_path, config)
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            self.port = reservation.getsockname()[1]
        self.logs = [(self.directory / name).open("xb") for name in ("stdout.log", "stderr.log")]
        environment = dict(os.environ, PYTHONUNBUFFERED="1")
        self.process = subprocess.Popen([sys.executable, "-m", "specpilot", "service", "serve",
            "--config", str(config_path), "--output-dir", str(self.directory / "gateway"),
            "--port", str(self.port)], cwd=ROOT, env=environment, start_new_session=True,
            stdout=self.logs[0], stderr=self.logs[1])
        try:
            def ready():
                if self.process.poll() is not None:
                    raise RuntimeError("gateway process exited before readiness")
                try:
                    status, value = self.get("/readyz")
                except (OSError, http.client.HTTPException):
                    return None
                return value if status == 200 else None
            self.readiness = wait_for(ready, label="gateway readiness")
            return self
        except BaseException:
            self.stop()
            raise

    def get(self, path):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=.5)
        try:
            connection.request("GET", path, headers={"Connection": "close"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def state(self, *, active, queued):
        def matches():
            status, value = self.get("/status")
            admission = value.get("admission", {})
            return value if status == 200 and admission.get("active") == active and admission.get("queued") == queued else None
        return wait_for(matches, label="gateway admission state")

    def open(self, mode, *, timeout_ms=None):
        client = ClientRequest(self.port, mode, timeout_ms=timeout_ms)
        self.clients.append(client)
        return client

    def stop(self):
        start = time.monotonic()
        if self.process is not None and self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                self.forced = True
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=3)
        if self.process is not None:
            self.returncode = self.process.returncode
        self.stop_elapsed_s = time.monotonic() - start
        for client in self.clients:
            client.close()
        for log in self.logs:
            log.close()

    def __exit__(self, *args):
        self.stop()


def wire_check(case, name, response, *, status, done, error=False):
    actual_status, raw = response
    check(case, name + ":status", actual_status == status)
    check(case, name + ":done", (b"data: [DONE]" in raw) == done)
    check(case, name + ":sanitized_failure", PRIVATE_ERROR.encode() not in raw)
    if error:
        check(case, name + ":error_event", b'"error"' in raw)
    case.setdefault("wire", []).append({"name": name, "http_status": actual_status,
        "response_bytes": len(raw), "response_sha256": hashlib.sha256(raw).hexdigest(),
        "done_present": b"data: [DONE]" in raw, "error_present": b'"error"' in raw})


def audit(case, directory, expected_requests, expected_attempts, outcomes, *, completed):
    observations = directory / "gateway" / "observations"
    final_run = json.loads((directory / "gateway" / "run.json").read_text())
    check(case, "service_closed_cleanly", final_run.get("status") == "closed" and final_run.get("failure") is None)
    check(case, "service_cleanup_complete", final_run.get("cleanup_complete") is True)
    check(case, "service_capture_accepted", final_run.get("passed") is True and final_run.get("capture_complete") is True)
    final_admission = final_run.get("admission", {})
    check(case, "shutdown_released_all_capacity", all(final_admission.get(key) == 0
          for key in ("active", "queued", "live_tickets")))
    check(case, "shutdown_stopped_admission", final_admission.get("accepting") is False)
    final_counters = final_run.get("counters", {})
    check(case, "service_counts_match_wire_cases", final_counters.get("requests_seen") == expected_requests
          and final_counters.get("requests_completed") == completed
          and final_counters.get("requests_failed") == expected_requests - completed)
    check(case, "no_service_recording_or_cleanup_failure", final_counters.get("recording_failures") == 0
          and final_counters.get("cleanup_failures") == 0)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in observations.iterdir() if p.is_file()}
    report = replay_observations(observations, timeout_s=10)
    write_json(directory / "replayed.json", report)
    events_path = observations / "events.jsonl"
    raw = events_path.read_bytes()
    events = [json.loads(line) for line in raw.splitlines()]
    terminal = Counter(event["data"]["outcome"] for event in events if event["kind"] == "request_finished")
    check(case, "capture_valid_and_complete", all(report.get(key) is True for key in ("valid", "passed", "capture_complete")))
    check(case, "request_count", report["counts"]["requests_registered"] == expected_requests)
    check(case, "request_terminal_count", report["counts"]["requests_finished"] == expected_requests)
    check(case, "attempt_count", report["counts"]["attempts_started"] == expected_attempts)
    check(case, "attempt_terminal_count", report["counts"]["attempts_finished"] == expected_attempts)
    check(case, "completed_request_count", report["counts"]["requests_completed"] == completed)
    check(case, "no_incomplete_request", report["counts"]["requests_incomplete"] == 0)
    check(case, "no_incomplete_attempt", report["counts"]["attempts_incomplete"] == 0)
    if outcomes is not None:
        check(case, "independently_expected_outcomes", dict(terminal) == outcomes)
    else:
        check(case, "shutdown_has_only_failed_request_terminals",
              sum(terminal.values()) == expected_requests and set(terminal) <= {"cancelled", "service_unavailable"})
    check(case, "versioned_gateway_contract", bool(events) and all(event["schema_version"] == 2 for event in events))
    if "response_request_id" in case:
        check(case, "response_id_joins_observed_request", case["response_request_id"] in
              {event["request_id"] for event in events if event["kind"] == "request_registered"})
    check(case, "body_free_journal", all(canary.encode() not in raw for canary in (MODEL, PROMPT, *FRAGMENTS, RESPONSE_ID, PRIVATE_ERROR)))
    check(case, "client_only_scope", all(report.get(key) is False for key in FALSE_CLAIMS))
    check(case, "successful_usage_count", report["known_completion_tokens"] == completed * 3)
    command = subprocess.run([sys.executable, "-m", "specpilot", "observe", "replay",
        "--run-dir", str(observations), "--output", str(directory / "cli-replay.json")],
        cwd=ROOT, capture_output=True, text=True, timeout=15, check=False)
    check(case, "public_replay_cli", command.returncode == 0)
    check(case, "independent_cli_replay_matches", command.returncode == 0 and json.loads(command.stdout) == report)
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in observations.iterdir() if p.is_file()}
    check(case, "replay_does_not_mutate_input", before == after)
    case["observed"] = {"counts": report["counts"], "request_outcomes": dict(terminal),
                        "known_completion_tokens": report["known_completion_tokens"]}


def exercise(name, directory):
    case = {"name": name, "checks": [], "passed": False}
    expected_requests, expected_attempts, completed = 1, 1, 1
    outcomes = {"completed": 1}
    try:
        with upstream_fixture() as upstream:
            with Gateway(directory, upstream) as gateway:
                check(case, "readiness_does_not_attest_upstream", gateway.readiness.get("upstream_verified") is False)
                check(case, "readiness_does_not_contact_upstream", not upstream.snapshot())
                health_status, _ = gateway.get("/healthz")
                check(case, "health_endpoint", health_status == 200)
                if name == "success":
                    request = gateway.open("success")
                    wire_check(case, "success", request.read(), status=200, done=True)
                    check(case, "local_response_identity", bool(request.headers().getheader("x-specpilot-request-id")))
                    case["response_request_id"] = request.headers().getheader("x-specpilot-request-id")
                elif name in {"overload", "queue-timeout", "queued-disconnect", "shutdown"}:
                    first = gateway.open("hold")
                    check(case, "first_request_streaming", FRAGMENTS[0].encode() in first.first_event())
                    gateway.state(active=1, queued=0)
                    second = gateway.open("success", timeout_ms=1000 if name == "queue-timeout" else None)
                    gateway.state(active=1, queued=1)
                    check(case, "queued_request_not_sent_upstream", len(upstream.snapshot()) == 1)
                    expected_requests, expected_attempts = 2, 1
                    if name == "overload":
                        third = gateway.open("success")
                        wire_check(case, "overload", third.read(), status=503, done=False, error=True)
                        check(case, "overload_does_not_send_upstream", len(upstream.snapshot()) == 1)
                        upstream.release.set()
                        wire_check(case, "first", first.read(), status=200, done=True)
                        wire_check(case, "queued", second.read(), status=200, done=True)
                        expected_requests, expected_attempts, completed = 3, 2, 2
                        outcomes = {"completed": 2, "admission_rejected": 1}
                    elif name == "queue-timeout":
                        wire_check(case, "queue-timeout", second.read(), status=504, done=False, error=True)
                        gateway.state(active=1, queued=0)
                        check(case, "expired_request_never_sent_upstream", len(upstream.snapshot()) == 1)
                        upstream.release.set()
                        wire_check(case, "first", first.read(), status=200, done=True)
                        outcomes = {"completed": 1, "client_queue_timeout": 1}
                    elif name == "queued-disconnect":
                        second.close()
                        gateway.state(active=1, queued=0)
                        check(case, "cancelled_queue_never_sent_upstream", len(upstream.snapshot()) == 1)
                        upstream.release.set()
                        wire_check(case, "first", first.read(), status=200, done=True)
                        outcomes = {"completed": 1, "cancelled": 1}
                    else:
                        gateway.stop()
                        wait_for(lambda: upstream.snapshot()[0]["disconnected"], label="shutdown upstream disconnect")
                        check(case, "shutdown_closed_upstream", upstream.snapshot()[0]["disconnected"] is True)
                        completed, outcomes = 0, None
                elif name in {"stream-disconnect", "upstream-timeout"}:
                    first = gateway.open("hold", timeout_ms=1000 if name == "upstream-timeout" else None)
                    check(case, "partial_content_observed", FRAGMENTS[0].encode() in first.first_event())
                    if name == "stream-disconnect":
                        first.close()
                    else:
                        wire_check(case, "upstream-timeout", first.read(), status=200, done=False, error=True)
                    wait_for(lambda: upstream.snapshot()[0]["disconnected"], label="upstream socket cancellation")
                    check(case, "upstream_transport_closed", upstream.snapshot()[0]["disconnected"] is True)
                    gateway.state(active=0, queued=0)
                    following = gateway.open("success")
                    wire_check(case, "capacity-reused", following.read(), status=200, done=True)
                    expected_requests, expected_attempts = 2, 2
                    outcomes = {"completed": 1, "cancelled" if name == "stream-disconnect" else "timeout": 1}
                elif name == "malformed-stream":
                    request = gateway.open("malformed")
                    wire_check(case, "malformed", request.read(), status=200, done=False, error=True)
                    completed, outcomes = 0, {"protocol_error": 1}
                else:
                    raise ValueError("unknown fixture scenario")
                if name != "shutdown":
                    final_status = gateway.state(active=0, queued=0)
                    admission = final_status["admission"]
                    check(case, "all_live_capacity_released", admission.get("live_tickets") == 0)
                    check(case, "active_bound_preserved", admission.get("peak_active", 2) <= 1)
                    check(case, "queue_bound_preserved", admission.get("peak_queued", 2) <= 1)
                    case["status_before_shutdown"] = final_status
            # Uvicorn may re-raise the received SIGTERM after normal ASGI
            # shutdown. Closed replay evidence below remains the success gate.
            check(case, "owned_gateway_stopped", gateway.returncode in (0, -signal.SIGTERM))
            check(case, "no_forced_process_kill", gateway.forced is False)
            snapshot = upstream.snapshot()
            check(case, "actual_upstream_request_count", len(snapshot) == expected_attempts)
            check(case, "upstream_requests_valid", all(record["valid"] for record in snapshot))
            check(case, "no_fixture_wait_exhausted", all(not record.get("fixture_wait_expired") for record in snapshot))
            case["transport"] = {"upstream_requests": snapshot, "gateway_exit_code": gateway.returncode,
                                 "forced_kill": gateway.forced}
        audit(case, directory, expected_requests, expected_attempts, outcomes, completed=completed)
    except Exception as exc:
        case["failure"] = {"type": type(exc).__name__}
    case["passed"] = bool(case["checks"]) and all(item["passed"] for item in case["checks"]) and "failure" not in case
    case["artifacts"] = [{"path": path.relative_to(directory).as_posix(), "bytes": path.stat().st_size,
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                         for path in sorted(directory.rglob("*")) if path.is_file()]
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="New directory for labelled service fixture evidence")
    args = parser.parse_args()
    output = Path(args.output_dir).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except OSError as exc:
        parser.error(f"output directory must be new and writable ({type(exc).__name__})")
    summary = {"schema_version": 1, "validator": "bounded-asgi-service-cpu-fixtures",
        "specpilot_version": __version__, "python_version": platform.python_version(),
        "contains_fixture_data": True, "source": "synthetic_uvicorn_and_localhost_http",
        "model_download_started": False, "model_execution_verified": False,
        "engine_abort_verified": False, **{name: False for name in FALSE_CLAIMS},
        "github_actions": os.environ.get("GITHUB_ACTIONS") == "true", "started_at_utc": now(),
        "finished_at_utc": None, "cases": [], "passed": False}
    for name in ("success", "overload", "queue-timeout", "queued-disconnect", "stream-disconnect",
                 "upstream-timeout", "malformed-stream", "shutdown"):
        directory = output / "cases" / name
        directory.mkdir(parents=True, exist_ok=False)
        case = exercise(name, directory)
        summary["cases"].append(case)
        summary["finished_at_utc"] = now()
        write_json(output / "service_validation.json", summary)
        print(f"{name}: {'passed' if case['passed'] else 'failed'}", flush=True)
    summary["passed"] = all(case["passed"] for case in summary["cases"])
    summary["status"] = "passed" if summary["passed"] else "failed"
    summary["checks_run"] = sum(len(case["checks"]) for case in summary["cases"])
    summary["checks_passed"] = sum(item["passed"] for case in summary["cases"] for item in case["checks"])
    summary["finished_at_utc"] = now()
    write_json(output / "service_validation.json", summary)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
