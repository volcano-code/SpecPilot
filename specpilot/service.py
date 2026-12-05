"""Single-process ASGI admission and streaming gateway for one local engine.

The gateway owns HTTP connections, request deadlines and its admission slots.
It does not own the engine scheduler or certify that closing HTTP stops GPU work.
Optional HTTPX/Uvicorn dependencies are loaded only when the service starts.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path
import re
import uuid

from . import __version__
from .admission import AdmissionExpired, AdmissionGate, AdmissionRejected, TenantLimit
from .io import write_json
from .observability import ObservationError, RequestJournal
from .phase1_http import ObservationRecordingError, Phase1HTTPError, _endpoint
from .rounds import strict_json_loads
from .service_backend import DownstreamDisconnected
from .service_access import AccessConfig, AuthenticationError, Authenticator
from .service_logs import OperationalLogConfig, OperationalLogError, RotatingOperationalLog
from .service_metrics import CONTENT_TYPE, ServiceMetrics


_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z")
_COUNTERS = ("requests_seen", "requests_completed", "requests_failed", "overload",
             "invalid_request", "deadline_exceeded", "client_disconnected",
             "cancelled", "upstream_failed", "recording_failures", "cleanup_failures")
_ERRORS = {
    "invalid_request": (400, "Request does not match the supported text-stream contract."),
    "request_too_large": (413, "Request body exceeds the configured byte limit."),
    "overload": (503, "Gateway admission capacity is full."),
    "tenant_capacity": (429, "Tenant admission capacity is full."),
    "rate_limited": (429, "Tenant request rate limit was reached."),
    "service_unavailable": (503, "Gateway is not accepting requests."),
    "deadline_exceeded": (504, "The shared request deadline was exceeded."),
    "upstream_failed": (502, "The upstream stream did not complete successfully."),
    "recording_failed": (503, "Gateway observation recording failed."),
    "internal_error": (500, "The gateway could not complete this request."),
}


@dataclass(frozen=True, slots=True)
class ServiceConfig:
    upstream_base_url: str
    model: str
    schema_version: int = 1
    max_active_requests: int = 4
    max_queued_requests: int = 16
    request_timeout_s: float = 60.0
    max_request_bytes: int = 262144
    max_output_tokens: int = 2048
    shutdown_timeout_s: float = 5.0
    journal_max_events: int = 1000000
    journal_max_bytes: int = 67108864
    journal_max_requests: int = 100000
    access: AccessConfig | None = None
    operational_log: OperationalLogConfig | None = None

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported service configuration version")
        _endpoint(self.upstream_base_url, "/v1/chat/completions")
        if not isinstance(self.model, str) or _MODEL.fullmatch(self.model) is None:
            raise ValueError("model must be a bounded ASCII model alias")
        for name, lower, upper in (
            ("max_active_requests", 1, 256), ("max_queued_requests", 0, 4096),
            ("max_request_bytes", 256, 1048576), ("max_output_tokens", 1, 65536),
            ("journal_max_events", 1, 1000000), ("journal_max_bytes", 1024, 67108864),
            ("journal_max_requests", 1, 100000),
        ):
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
        for name, upper in (("request_timeout_s", 3600), ("shutdown_timeout_s", 30)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value <= upper or not math.isfinite(value):
                raise ValueError(f"{name} must be finite, positive and at most {upper}")
        if isinstance(self.access, dict):
            object.__setattr__(self, "access", AccessConfig.from_dict(self.access))
        if self.access is not None and not isinstance(self.access, AccessConfig):
            raise ValueError("access must be a supported access configuration")
        if self.access is not None:
            for tenant in self.access.tenants:
                for name in ("max_active_requests", "max_queued_requests", "request_timeout_s",
                             "max_request_bytes", "max_output_tokens"):
                    if getattr(tenant, name) > getattr(self, name):
                        raise ValueError("Tenant limits cannot exceed the gateway limits")
        if isinstance(self.operational_log, dict):
            object.__setattr__(self, "operational_log", OperationalLogConfig.from_dict(self.operational_log))
        if self.operational_log is not None and not isinstance(self.operational_log, OperationalLogConfig):
            raise ValueError("operational_log must be a supported logging configuration")

    @classmethod
    def from_dict(cls, value):
        names = {field.name for field in fields(cls)}
        if not isinstance(value, dict) or set(value) - names or not {"model", "upstream_base_url"} <= set(value):
            raise ValueError("Service configuration has unknown or missing fields")
        if "access" in value and not isinstance(value["access"], dict):
            raise ValueError("Explicit service access must be a configuration object")
        if "operational_log" in value and not isinstance(value["operational_log"], dict):
            raise ValueError("Explicit operational logging must be a configuration object")
        return cls(**value)

    def as_dict(self):
        value = asdict(self)
        if self.access is None:
            value.pop("access")
        else:
            value["access"] = self.access.as_dict()
        if self.operational_log is None:
            value.pop("operational_log")
        else:
            value["operational_log"] = self.operational_log.as_dict()
        return value

    def summary(self):
        normalized = self.as_dict()
        if self.access is not None:
            normalized["access"] = self.access.public_dict()
        digest = hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":"),
                                           allow_nan=False).encode()).hexdigest()
        result = {"schema_version": 1, "operation": "service_config_validate", "passed": True,
                "config": normalized, "config_sha256": digest,
                "scope": "single_process_loopback_text_stream_gateway",
                "configuration_only": True, "upstream_verified": False,
                "model_execution_verified": False, "gpu_execution_verified": False,
                "performance_claims_allowed": False}
        if self.access is not None:
            result["credential_verifiers_included"] = False
            result["config_hash_scope"] = "public_policy_without_credentials"
        return result


def load_service_config(path):
    with Path(path).expanduser().open("rb") as stream:
        raw = stream.read(262145)
    if len(raw) > 262144:
        raise ValueError("Service configuration exceeds 256 KiB")
    try:
        value = strict_json_loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError("Service configuration must be strict UTF-8 JSON") from None
    return ServiceConfig.from_dict(value)


def validate_service_config(path):
    """Validate a configuration without creating files or contacting the engine."""
    return load_service_config(path).summary()


class _RequestError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class _ClientDisconnected(Exception):
    pass


@dataclass(eq=False)
class _RequestState:
    request_id: str
    deadline: float
    ticket: object = None
    registered: bool = False
    queued: bool = False
    admitted: bool = False
    attempt_id: str | None = None
    attempt_outcome: str | None = None
    recording_failed: bool = False
    response_started: bool = False
    response_finished: bool = False
    disconnected: bool = False
    interrupted_cleanup: bool = False
    tenant: object = None
    retry_after_s: int | None = None
    started: float = 0.0


class _RequestEvents:
    """Remember committed attempt outcomes without storing response payloads."""

    def __init__(self, app, state):
        self.app, self.state = app, state

    def emit(self, kind, request_id, **data):
        if request_id != self.state.request_id:
            raise ObservationError("Gateway request identity mismatch")
        self.app._record(self.state, kind, **data)


class Gateway:
    """One ASGI application, one bounded queue, one finite observation journal."""

    def __init__(self, config: ServiceConfig, output_dir):
        self.config = config
        self.output_dir = Path(output_dir).expanduser().absolute()
        self._auth = (Authenticator(config.access) if config.access is not None
                      and config.access.mode == "bearer" else None)
        policies = config.access.tenants if self._auth else ()
        limits = {p.tenant_id: TenantLimit(p.max_active_requests, p.max_queued_requests,
                                         p.requests_per_minute, p.burst) for p in policies}
        self.gate = AdmissionGate(config.max_active_requests, config.max_queued_requests,
                                  tenant_limits=limits if self._auth else None)
        self.run_id = uuid.uuid4().hex
        self._journal = self._client = None
        self._operational = None
        self._operational_report = None
        self._metrics = ServiceMetrics(tuple(p.tenant_id for p in policies))
        self._started = self._closing = self._closed = False
        self._fatal = None
        self._failure_event = asyncio.Event()
        self._start_lock, self._close_lock = asyncio.Lock(), asyncio.Lock()
        self._owners = set()
        self._counters = Counter({name: 0 for name in _COUNTERS})
        self._access_counters = Counter(authentication_failed=0, authorization_failed=0,
                                        authenticated_generation=0, authenticated_status=0,
                                        authenticated_metrics=0)
        if self._auth:
            self._counters.update(tenant_capacity=0, rate_limited=0)
        self._tenant_counters = {p.tenant_id: Counter(self._counters) for p in policies}
        self._report = None

    def _count(self, name, state=None):
        self._counters[name] += 1
        if state is not None and state.tenant is not None:
            self._tenant_counters[state.tenant.tenant_id][name] += 1

    def status(self):
        state = "failed" if self._fatal else "closed" if self._closed else "draining" if self._closing else "running" if self._started else "starting"
        result = {"schema_version": 1, "status": state, "run_id": self.run_id,
                "admission": self.gate.snapshot(), "counters": dict(self._counters),
                "upstream_verified": False, "model_execution_verified": False,
                "gpu_execution_verified": False, "performance_claims_allowed": False,
                "failure": self._fatal}
        if self._auth:
            result["access"] = {"mode": "bearer", "counters": dict(self._access_counters)}
            result["tenant_counters"] = {key: dict(value) for key, value in self._tenant_counters.items()}
        if self._operational is not None:
            result["operational_log"] = self._operational_report or self._operational.snapshot()
        return result

    def _log(self, kind, **fields):
        if self._operational is None:
            return
        try:
            self._operational.emit(kind, **fields)
        except OperationalLogError:
            self._fail("operational_log_write_failed")

    def _tenant_status(self, tenant):
        full = self.status()
        return {"schema_version": 1, "status": full["status"], "tenant_id": tenant.tenant_id,
                "admission": full["admission"]["tenants"][tenant.tenant_id],
                "counters": dict(self._tenant_counters[tenant.tenant_id]),
                "limits": {name: getattr(tenant, name) for name in (
                    "request_timeout_s", "max_request_bytes", "max_output_tokens")},
                "upstream_verified": False, "model_execution_verified": False,
                "gpu_execution_verified": False, "performance_claims_allowed": False}

    def _fail(self, code):
        if self._fatal is None:
            self._fatal = code
        self._failure_event.set()
        self.gate.stop()

    async def start(self):
        async with self._start_lock:
            if self._started:
                return
            if self._closed or self._closing:
                raise RuntimeError("A closed gateway cannot be restarted")
            from .service_backend import create_backend_client
            client = create_backend_client(self.config.max_active_requests)
            try:
                self.output_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
                self._journal = RequestJournal(
                    self.output_dir / "observations", run_id=self.run_id,
                    producer="service_gateway_authenticated" if self._auth else "service_gateway",
                    max_events=self.config.journal_max_events,
                    max_bytes=self.config.journal_max_bytes,
                    max_requests=self.config.journal_max_requests)
                self._client = client
                if self.config.operational_log is not None:
                    self._operational = RotatingOperationalLog(
                        self.output_dir / "operational", self.config.operational_log,
                        tenant_ids=tuple(self._tenant_counters))
                self._started = True
                self._log("service_started")
                if self._fatal:
                    raise OperationalLogError("Gateway operational logging could not start")
                write_json(self.output_dir / "run.json", {
                    **self.status(), "specpilot_version": __version__,
                    "config": self.config.summary(), "capture_complete": False,
                    "observation_directory": "observations", "passed": False})
            except BaseException:
                await client.aclose()
                if self._journal is not None:
                    self._journal.close(completed=False)
                if self._operational is not None:
                    try:
                        self._operational.close()
                    except OperationalLogError:
                        pass
                self._fatal = "service_initialization_failed"
                self._closed = True
                raise

    def _record(self, state, kind, **data):
        try:
            self._journal.emit(kind, state.request_id, **data)
        except Exception:
            state.recording_failed = True
            self._count("recording_failures", state)
            self._fail("observation_recording_failed")
            raise ObservationError("Gateway observation recording failed") from None
        except BaseException:
            state.recording_failed = True
            self._fail("observation_recording_interrupted")
            raise
        if kind == "request_registered":
            state.registered = True
        elif kind == "request_queued":
            state.queued = True
        elif kind == "request_admitted":
            state.admitted = True
        elif kind == "attempt_started":
            state.attempt_id = data["attempt_id"]
        elif kind == "attempt_finished":
            state.attempt_outcome = data["outcome"]

    async def _cancel_tasks(self, tasks, reason, state=None):
        tasks = {task for task in tasks if task is not None}
        for task in tasks:
            if not task.done():
                task.cancel(reason)
        if not tasks:
            return True
        done, pending = await asyncio.wait(tasks, timeout=self.config.shutdown_timeout_s)
        for task in done:
            if not task.cancelled():
                task.exception()
        if pending:
            self._count("cleanup_failures", state)
            self._fail("request_cleanup_timeout")
        return not pending

    async def close(self):
        async with self._close_lock:
            if self._closed:
                return self._report or self.status()
            self._closing = True
            self.gate.stop()
            self._log("service_draining")
            owners = self._owners - {asyncio.current_task()}
            if owners:
                _, pending = await asyncio.wait(owners, timeout=self.config.shutdown_timeout_s)
                await self._cancel_tasks(pending, "service_stopping")
            if self._client is not None:
                task = asyncio.create_task(self._client.aclose())
                done, pending = await asyncio.wait({task}, timeout=self.config.shutdown_timeout_s)
                if pending:
                    task.cancel()
                    self._fail("backend_client_cleanup_timeout")
                elif not task.cancelled() and task.exception() is not None:
                    self._fail("backend_client_cleanup_failed")
            observation = None
            if self._owners or self.gate.snapshot()["live_tickets"]:
                self._fail("service_shutdown_incomplete")
            clean = not self._owners and self.gate.snapshot()["live_tickets"] == 0 and self._fatal is None
            if self._journal is not None:
                try:
                    observation = self._journal.close(completed=clean)
                    write_json(self.output_dir / "observations.json", observation)
                except Exception:
                    self._fail("observation_close_failed")
            if self._operational is not None:
                self._log("service_failed", failure=self._fatal) if self._fatal else self._log("service_closed")
                try:
                    self._operational_report = self._operational.close()
                    if self._operational_report.get("passed") is not True:
                        self._fail("operational_log_close_failed")
                except OperationalLogError:
                    self._fail("operational_log_close_failed")
            clean = clean and self._fatal is None
            self._closed = True
            self._report = {**self.status(), "specpilot_version": __version__,
                "config": self.config.summary(), "observation_directory": "observations",
                "observation_report": "observations.json", "cleanup_complete": clean,
                "capture_complete": bool(observation and observation["capture_complete"]),
                "passed": bool(clean and self._fatal is None and observation and observation["passed"])}
            if self._started:
                try:
                    write_json(self.output_dir / "run.json", self._report)
                except Exception:
                    self._fatal = "service_report_write_failed"
                    self._report.update(status="failed", failure=self._fatal, passed=False)
                    raise ObservationError("Gateway final report could not be retained") from None
            return self._report

    @staticmethod
    async def _json_response(send, status, value, *, request_id=None, extra_headers=()):
        body = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                   (b"cache-control", b"no-store")]
        if request_id is not None:
            headers.append((b"x-specpilot-request-id", request_id.encode()))
        headers.extend(extra_headers)
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def _authenticate(self, scope, send):
        try:
            return self._auth.authenticate(scope.get("headers", []))
        except AuthenticationError:
            self._access_counters["authentication_failed"] += 1
            try:
                async with asyncio.timeout(0.25):
                    await self._json_response(send, 401, {"error": {"code": "unauthorized"}},
                        extra_headers=((b"www-authenticate", b'Bearer realm="specpilot"'),))
            except (OSError, TimeoutError):
                pass
            return None

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
            return
        if scope["type"] != "http":
            raise ValueError("Gateway supports HTTP and lifespan only")
        started = asyncio.get_running_loop().time()
        path, method = scope.get("path", ""), scope.get("method", "")
        if path == "/metrics" and method == "GET":
            if self._auth:
                principal = await self._authenticate(scope, send)
                if principal is None:
                    return
                if principal.role != "admin":
                    self._access_counters["authorization_failed"] += 1
                    try:
                        async with asyncio.timeout(0.25):
                            await self._json_response(send, 403, {"error": {"code": "forbidden"}})
                    except (OSError, TimeoutError):
                        pass
                    return
                self._access_counters["authenticated_metrics"] += 1
            try:
                body = self._metrics.render(self.status())
            except (TypeError, ValueError, OverflowError):
                self._fail("metrics_recording_failed")
                await self._json_response(send, 503, {"error": {"code": "metrics_unavailable"}})
                return
            await send({"type": "http.response.start", "status": 200, "headers": [
                (b"content-type", CONTENT_TYPE.encode("ascii")),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"cache-control", b"no-store")]})
            await send({"type": "http.response.body", "body": body, "more_body": False})
            return
        if method == "GET" and path in {"/healthz", "/readyz", "/status"}:
            principal = None
            if path == "/status" and self._auth:
                principal = await self._authenticate(scope, send)
                if principal is None:
                    return
                self._access_counters["authenticated_status"] += 1
            ready = self._started and not (self._fatal or self._closing or self._closed)
            value = (self._tenant_status(principal.tenant) if principal and principal.role == "tenant"
                     else self.status()) if path == "/status" else {
                "status": "ok" if path == "/healthz" else "ready" if ready else "unavailable",
                "service": "specpilot-gateway", "version": __version__,
                "scope": "gateway_admission", "upstream_verified": False}
            await self._json_response(send, 503 if path == "/readyz" and not ready else 200, value)
            return
        if path != "/v1/chat/completions":
            await self._json_response(send, 404, {"error": {"code": "not_found"}})
            return
        if method != "POST":
            await self._json_response(send, 405, {"error": {"code": "method_not_allowed"}})
            return
        tenant = None
        if self._auth:
            principal = await self._authenticate(scope, send)
            if principal is None:
                return
            if principal.role != "tenant":
                self._access_counters["authorization_failed"] += 1
                try:
                    async with asyncio.timeout(0.25):
                        await self._json_response(send, 403, {"error": {"code": "forbidden"}})
                except (OSError, TimeoutError):
                    pass
                return
            tenant = principal.tenant
        if not self._started or self._fatal or self._closing or self._closed:
            await self._json_response(send, 503, {"error": {"code": "service_unavailable"}})
            return
        if self._auth:
            self._access_counters["authenticated_generation"] += 1
        await self._request(scope, receive, send, tenant=tenant, started=started)

    async def _lifespan(self, receive, send):
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                try:
                    await self.start()
                except Exception:
                    await send({"type": "lifespan.startup.failed", "message": "Gateway startup failed"})
                    return
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                try:
                    result = await self.close()
                    if result.get("failure"):
                        raise ObservationError("Gateway shutdown failed")
                except Exception:
                    await send({"type": "lifespan.shutdown.failed", "message": "Gateway shutdown failed"})
                    return
                await send({"type": "lifespan.shutdown.complete"})
                return

    def _headers(self, scope, started, tenant=None):
        headers = {}
        for name, value in scope.get("headers", []):
            name = name.lower()
            if name in {b"content-type", b"content-length", b"x-specpilot-timeout-ms", b"content-encoding"}:
                if name in headers:
                    raise _RequestError("invalid_request")
                headers[name] = value
        if scope.get("query_string", b""):
            raise _RequestError("invalid_request")
        if headers.get(b"content-type", b"").split(b";", 1)[0].strip().lower() != b"application/json":
            raise _RequestError("invalid_request")
        if headers.get(b"content-encoding", b"identity").strip().lower() not in {b"", b"identity"}:
            raise _RequestError("invalid_request")
        length = headers.get(b"content-length")
        if length is not None:
            if not re.fullmatch(rb"[0-9]{1,12}", length):
                raise _RequestError("invalid_request")
            if int(length) > (tenant.max_request_bytes if tenant else self.config.max_request_bytes):
                raise _RequestError("request_too_large")
        budget = tenant.request_timeout_s if tenant else self.config.request_timeout_s
        requested = headers.get(b"x-specpilot-timeout-ms")
        if requested is not None:
            if not re.fullmatch(rb"[0-9]{1,8}", requested) or not 0 < int(requested) <= budget * 1000:
                raise _RequestError("invalid_request")
            budget = int(requested) / 1000
        return started + budget, None if length is None else int(length)

    async def _receive(self, receive, body_ready, expected_length, max_bytes=None):
        maximum = self.config.max_request_bytes if max_bytes is None else max_bytes
        body = bytearray()
        complete = False
        while True:
            message = await receive()
            if message.get("type") == "http.disconnect":
                raise _ClientDisconnected
            if message.get("type") != "http.request" or complete:
                raise _RequestError("invalid_request")
            chunk = message.get("body", b"")
            if not isinstance(chunk, bytes) or type(message.get("more_body", False)) is not bool:
                raise _RequestError("invalid_request")
            if len(body) + len(chunk) > maximum:
                raise _RequestError("request_too_large")
            body.extend(chunk)
            if not message.get("more_body", False):
                if expected_length is not None and expected_length != len(body):
                    raise _RequestError("invalid_request")
                complete = True
                body_ready.set_result(bytes(body))
                body.clear()

    def _payload(self, raw, tenant=None):
        try:
            payload = strict_json_loads(raw.decode("utf-8"))
            allowed = {"model", "messages", "stream", "stream_options", "max_tokens", "temperature", "top_p", "stop", "n"}
            if not isinstance(payload, dict) or set(payload) - allowed:
                raise ValueError
            if payload.get("model") != self.config.model or payload.get("stream") is not True:
                raise ValueError
            messages = payload.get("messages")
            if not isinstance(messages, list) or not 1 <= len(messages) <= 128:
                raise ValueError
            for message in messages:
                if (not isinstance(message, dict) or set(message) != {"role", "content"}
                        or message["role"] not in {"system", "user", "assistant"}
                        or not isinstance(message["content"], str)):
                    raise ValueError
                message["content"].encode("utf-8")
            cap = tenant.max_output_tokens if tenant else self.config.max_output_tokens
            maximum = payload.get("max_tokens", cap)
            if type(maximum) is not int or not 1 <= maximum <= cap:
                raise ValueError
            if "n" in payload and (type(payload["n"]) is not int or payload["n"] != 1):
                raise ValueError
            for name, lower, upper in (("temperature", 0, 2), ("top_p", 0, 1)):
                if name in payload:
                    value = payload[name]
                    if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
                        raise ValueError
                    if name == "top_p" and value == 0:
                        raise ValueError
            if "stop" in payload:
                stop = payload["stop"]
                stops = [stop] if isinstance(stop, str) else stop
                if not isinstance(stops, list) or not 1 <= len(stops) <= 4:
                    raise ValueError
                for item in stops:
                    if not isinstance(item, str) or not 1 <= len(item) <= 256:
                        raise ValueError
                    item.encode("utf-8")
            options = payload.get("stream_options", {"include_usage": True})
            if not isinstance(options, dict) or set(options) - {"include_usage"} or any(type(v) is not bool for v in options.values()):
                raise ValueError
            return {**payload, "max_tokens": maximum, "stream_options": options}
        except (ValueError, TypeError, UnicodeError, RecursionError, OverflowError):
            raise _RequestError("invalid_request") from None

    async def _work(self, state, body_ready, send):
        from .service_backend import relay_chat
        await state.ticket.wait()
        self._record(state, "request_admitted")
        if asyncio.get_running_loop().time() >= state.deadline:
            raise AdmissionExpired("request deadline exceeded")
        payload = self._payload(await body_ready, state.tenant)

        async def send_event(data):
            if not state.response_started:
                await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/event-stream; charset=utf-8"),
                                (b"cache-control", b"no-cache"),
                                (b"x-accel-buffering", b"no"),
                                (b"x-specpilot-request-id", state.request_id.encode())]})
                state.response_started = True
            frame = "".join("data: " + line + "\n" for line in data.split("\n")) + "\n"
            await send({"type": "http.response.body", "body": frame.encode("utf-8"),
                        "more_body": True})

        await relay_chat(self._client, self.config.upstream_base_url, payload,
                        journal=_RequestEvents(self, state), request_id=state.request_id,
                        send_event=send_event, deadline=state.deadline)
        if asyncio.get_running_loop().time() >= state.deadline:
            raise TimeoutError
        await send_event("[DONE]")
        await send({"type": "http.response.body", "body": b"", "more_body": False})
        state.response_finished = True

    async def _error_response(self, state, send, code):
        if state.disconnected or state.response_finished:
            return
        status, message = _ERRORS[code]
        error = {"error": {"code": code, "message": message, "type": "gateway_error"}}
        async def deliver():
            if state.response_started:
                data = ("data: " + json.dumps(error, separators=(",", ":")) + "\n\n").encode()
                await send({"type": "http.response.body", "body": data, "more_body": False})
            else:
                headers = ((b"retry-after", str(state.retry_after_s).encode()),) if state.retry_after_s is not None else ()
                await self._json_response(send, status, error, request_id=state.request_id,
                                          extra_headers=headers)
        try:
            # Error signalling has a separate, small cleanup grace. Generation
            # never gets a fresh request budget after timeout.
            async with asyncio.timeout(0.25):
                await deliver()
            state.response_finished = True
        except (OSError, TimeoutError):
            state.disconnected = True

    async def _request(self, scope, receive, send, *, tenant=None, started=None):
        loop = asyncio.get_running_loop()
        started = loop.time() if started is None else started
        state = _RequestState(uuid.uuid4().hex,
                              started + (tenant.request_timeout_s if tenant else self.config.request_timeout_s),
                              tenant=tenant, started=started)
        owner = asyncio.current_task()
        self._owners.add(owner)
        self._count("requests_seen", state)
        work = receiver = fatal_wait = body_ready = None
        outcome, error_code, cancel_reason = "service_unavailable", None, "caller_cancelled"
        interrupted = False
        try:
            identity = {"tenant_id": tenant.tenant_id} if tenant else {}
            self._record(state, "request_registered", planned_ns=None,
                         completion_rule="content_finish_done", **identity)
            state.deadline, length = self._headers(scope, started, tenant)
            state.ticket = self.gate.reserve(state.request_id, state.deadline,
                                             tenant_id=tenant.tenant_id if tenant else None)
            self._record(state, "request_queued")
            body_ready = loop.create_future()
            receiver = asyncio.create_task(self._receive(receive, body_ready, length,
                tenant.max_request_bytes if tenant else self.config.max_request_bytes))
            work = asyncio.create_task(self._work(state, body_ready, send))
            fatal_wait = asyncio.create_task(self._failure_event.wait())
            done, _ = await asyncio.wait({work, receiver, fatal_wait},
                                        timeout=max(0, state.deadline - loop.time()),
                                        return_when=asyncio.FIRST_COMPLETED)
            if work in done:
                await work
                outcome = "completed"
            elif receiver in done:
                await receiver
            elif fatal_wait in done:
                raise ObservationError("Gateway observation recording failed")
            else:
                raise TimeoutError
        except AdmissionRejected as exc:
            if exc.code == "overload":
                outcome, error_code = "admission_rejected", "overload"
                self._count("overload", state)
            elif exc.code in {"tenant_capacity", "rate_limited"}:
                outcome, error_code = "quota_rejected", exc.code
                state.retry_after_s = exc.retry_after_s
                self._count(exc.code, state)
            else:
                outcome, error_code = "service_unavailable", "service_unavailable"
        except (AdmissionExpired, TimeoutError):
            outcome = "client_queue_timeout" if state.queued and not state.admitted else "timeout"
            error_code, cancel_reason = "deadline_exceeded", "request_deadline_exceeded"
            self._count("deadline_exceeded", state)
        except _RequestError as exc:
            outcome, error_code = "invalid_request", exc.code
            self._count("invalid_request", state)
        except _ClientDisconnected:
            outcome, cancel_reason, state.disconnected = "cancelled", "client_disconnected", True
            self._count("client_disconnected", state)
        except asyncio.CancelledError:
            outcome, cancel_reason, interrupted = "cancelled", "service_stopping" if self._closing else "caller_cancelled", True
            state.disconnected = True
            self._count("cancelled", state)
        except (ObservationError, ObservationRecordingError):
            outcome = "internal_error" if state.attempt_id else "service_unavailable"
            error_code = "recording_failed"
            self._fail("observation_recording_failed")
        except Phase1HTTPError as exc:
            outcome, error_code = exc.outcome, "upstream_failed"
            self._count("upstream_failed", state)
        except (OSError, DownstreamDisconnected):
            outcome, state.disconnected = "cancelled", True
            self._count("client_disconnected", state)
        except Exception:
            outcome, error_code = "internal_error" if state.attempt_id else "service_unavailable", "internal_error"
        finally:
            # The owner can be cancelled again while its upstream response is
            # asynchronously closing. A separate, bounded finalizer keeps that
            # second signal from abandoning capacity and terminal records.
            finalizer = asyncio.create_task(self._finish_request(
                state, owner, send, work, receiver, fatal_wait, body_ready,
                outcome, error_code, cancel_reason))
            while True:
                try:
                    await asyncio.shield(finalizer)
                    break
                except asyncio.CancelledError:
                    interrupted = state.disconnected = state.interrupted_cleanup = True
                    if finalizer.cancelled():
                        self._fail("request_finalizer_cancelled")
                        break
        if interrupted:
            raise asyncio.CancelledError

    async def _finish_request(self, state, owner, send, work, receiver, fatal_wait,
                              body_ready, outcome, error_code, cancel_reason):
        owned_tasks = {task for task in (work, receiver, fatal_wait) if task is not None}
        try:
            cleanup_complete = await self._cancel_tasks(owned_tasks, cancel_reason, state)
            if not cleanup_complete:
                error_code = "service_unavailable"
            if error_code:
                await self._error_response(state, send, error_code)
        except Exception:
            state.disconnected = True
            if outcome == "completed":
                outcome = "cancelled"
        finally:
            cleanup_complete = all(task.done() for task in owned_tasks)
            if not cleanup_complete:
                self._fail("request_cleanup_incomplete")
            if body_ready is not None and not body_ready.done():
                body_ready.cancel()
            if state.interrupted_cleanup and not state.response_finished:
                outcome = "cancelled"
            # A failed upstream terminal is authoritative. Downstream may
            # only turn a successful upstream into a failed request.
            if state.attempt_outcome and state.attempt_outcome != "completed":
                outcome = state.attempt_outcome
            if state.registered and not state.recording_failed and cleanup_complete:
                try:
                    self._record(state, "request_finished", outcome=outcome)
                except ObservationError:
                    pass
            if state.ticket is not None and cleanup_complete:
                self.gate.release(state.ticket)
            # An already delivered response cannot be retracted, but an audit
            # recording failure makes the managed request fail. Keep counters,
            # histograms and operational terminal summaries consistent.
            if state.recording_failed:
                outcome = "internal_error"
            self._count("requests_completed" if outcome == "completed" else "requests_failed", state)
            elapsed = max(0.0, asyncio.get_running_loop().time() - state.started)
            try:
                self._metrics.observe_request(outcome, elapsed,
                    tenant_id=state.tenant.tenant_id if state.tenant else None)
            except (TypeError, ValueError, OverflowError):
                self._fail("metrics_recording_failed")
            self._log("request_finished", request_id=state.request_id, outcome=outcome,
                      elapsed_s=elapsed, tenant_id=state.tenant.tenant_id if state.tenant else None)
            self._owners.discard(owner)


def create_app(config, output_dir):
    if isinstance(config, dict):
        config = ServiceConfig.from_dict(config)
    if not isinstance(config, ServiceConfig):
        raise TypeError("config must be a ServiceConfig or configuration object")
    return Gateway(config, output_dir)


def run_service(config_path, output_dir, *, host="127.0.0.1", port=18080):
    """Run one loopback ASGI worker in the separate optional service environment."""
    if host != "127.0.0.1" or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Service listener must be 127.0.0.1 with a valid port")
    config = config_path if isinstance(config_path, ServiceConfig) else load_service_config(config_path)
    try:
        import uvicorn
        import httpx  # noqa: F401 -- check extras before creating evidence paths
    except ImportError:
        raise RuntimeError("Install SpecPilot's service extra in a separate service environment") from None
    app = create_app(config, output_dir)
    uvicorn.run(app, host=host, port=port, workers=1, loop="asyncio", http="h11",
                lifespan="on", proxy_headers=False, access_log=False, server_header=False,
                timeout_keep_alive=5, timeout_graceful_shutdown=math.ceil(config.shutdown_timeout_s),
                limit_concurrency=config.max_active_requests + config.max_queued_requests + 16,
                backlog=min(2048, config.max_active_requests + config.max_queued_requests + 32),
                log_level="warning")
    return 1 if app._fatal or not app._started else 0
