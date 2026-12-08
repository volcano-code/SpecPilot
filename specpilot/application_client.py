"""A bounded async text client for SpecPilot's public chat endpoint.

Application text is delivered only to the optional in-memory async callback.
Returned outcomes and optional lifecycle journals contain neither bodies nor
credentials, URLs, response IDs or content hashes. The one optional gateway ID
is a validated opaque correlation token, separate from an upstream response ID.
HTTPX is an optional dependency from the ``service`` extra.
"""
from __future__ import annotations

import asyncio
from http.cookiejar import CookieJar, DefaultCookiePolicy
import json
import math
from pathlib import Path
import re
import ssl
from urllib.parse import urlsplit, urlunsplit

from .phase1_http import (
    ChatStreamValidator, MAX_TIMEOUT_S, ObservationRecordingError,
    Phase1HTTPError, SSEDecoder, _StreamObservation, validate_stream_payload,
)


MAX_REQUEST_BYTES = 1024 * 1024
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z")
_GATEWAY_ID = re.compile(r"[0-9a-f]{32}\Z")


def _endpoint(base_url):
    """Accept the gateway root or /v1; plaintext is literal loopback only."""
    if not isinstance(base_url, str) or any(ord(c) <= 32 or ord(c) == 127 for c in base_url):
        raise ValueError("base_url must be an explicit HTTPS or loopback HTTP gateway URL")
    try:
        value = urlsplit(base_url)
        port = value.port
        if (value.scheme not in {"http", "https"} or not value.hostname
                or value.username is not None or value.password is not None
                or value.query or value.fragment
                or value.path not in {"", "/", "/v1", "/v1/"}
                or (port is not None and not 1 <= port <= 65535)
                or (value.scheme == "http" and value.hostname not in {"127.0.0.1", "::1"})):
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("base_url must be an HTTPS or literal-loopback HTTP gateway root or /v1 URL") from None
    return value.scheme, urlunsplit((value.scheme, value.netloc, "/v1/chat/completions", "", ""))


def validate_payload(payload):
    """Validate and snapshot the supported text API before any HTTP attempt.

    The returned bytes own the request snapshot. Later application mutations
    cannot change a request while it is waiting for its network connection.
    Errors use fixed messages and never interpolate private input.
    """
    try:
        allowed = {"model", "messages", "stream", "stream_options", "max_tokens",
                   "temperature", "top_p", "stop", "n"}
        if not isinstance(payload, dict) or set(payload) - allowed:
            raise ValueError
        model, maximum, require_usage = validate_stream_payload(payload)
        if _MODEL.fullmatch(model) is None or maximum > 65536:
            raise ValueError
        messages = payload.get("messages")
        if not isinstance(messages, list) or not 1 <= len(messages) <= 128:
            raise ValueError
        for message in messages:
            if (not isinstance(message, dict) or set(message) != {"role", "content"}
                    or message["role"] not in {"system", "user", "assistant"}
                    or not isinstance(message["content"], str)):
                raise ValueError
        if sum(len(message["content"]) for message in messages) > MAX_REQUEST_BYTES:
            raise ValueError
        if "n" in payload and (type(payload["n"]) is not int or payload["n"] != 1):
            raise ValueError
        for name, lower, upper in (("temperature", 0, 2), ("top_p", 0, 1)):
            if name in payload:
                value = payload[name]
                if (type(value) not in (int, float) or not math.isfinite(value)
                        or not lower <= value <= upper or (name == "top_p" and value == 0)):
                    raise ValueError
        options = payload.get("stream_options", {})
        if not isinstance(options, dict) or set(options) - {"include_usage"}:
            raise ValueError
        if "stop" in payload:
            stops = [payload["stop"]] if isinstance(payload["stop"], str) else payload["stop"]
            if (not isinstance(stops, list) or not 1 <= len(stops) <= 4
                    or any(not isinstance(item, str) or not 1 <= len(item) <= 256 for item in stops)):
                raise ValueError
        raw = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError
    except (ValueError, TypeError, UnicodeError, RecursionError, OverflowError):
        raise ValueError("payload must match the bounded single-choice text chat contract") from None
    return raw, model, maximum, require_usage


class _NoCookies(DefaultCookiePolicy):
    def set_ok(self, cookie, request):
        return False

    def return_ok(self, cookie, request):
        return False


class _CallbackFailed(RuntimeError):
    pass


class _ApplicationObservation(_StreamObservation):
    def __init__(self, journal, request_id, require_usage):
        super().__init__(journal, request_id, require_usage)
        self.content_bytes = 0
        self.fragment = None

    def emit(self, kind, **data):
        if self.journal is not None:
            super().emit(kind, **data)

    def register(self):
        self.emit("request_registered", planned_ns=None, completion_rule=self.rule)

    def start(self):
        self.emit("attempt_started", attempt_index=1)
        self.started = True

    def content(self, fragment):
        super().content(fragment)
        self.content_bytes += len(fragment.encode("utf-8"))
        self.fragment = fragment

    def end(self, outcome):
        if not self.failed:
            if self.started:
                self.emit("attempt_finished", outcome=outcome)
            self.emit("request_finished", outcome=outcome)


class ApplicationClient:
    """An owned, context-managed client; every call makes at most one attempt.

    HTTPS always verifies certificate trust and hostname, optionally using a
    caller-provided CA file. There is no insecure TLS switch. Connections do not
    use proxy environment variables, redirects, retries, cookies or idle pools.
    HTTP is available only for a literal loopback address.

    ``complete`` returns a finite, body-free outcome for HTTP/transport/protocol
    and callback failures. Caller cancellation is re-raised after recording its
    terminal. Recorder failures are fatal. A callback may already have received
    partial text when a later frame fails; only ``outcome == 'completed'`` means
    the complete text/finish/optional-usage/DONE contract passed.
    """

    def __init__(self, base_url, *, api_key, ca_file=None, max_connections=128):
        scheme, endpoint = _endpoint(base_url)
        if (not isinstance(api_key, str) or not 1 <= len(api_key) <= 8192
                or any(not 33 <= ord(c) <= 126 for c in api_key)):
            raise ValueError("api_key must be a bounded nonempty ASCII bearer token")
        if type(max_connections) is not int or not 1 <= max_connections <= 256:
            raise ValueError("max_connections must be an integer in [1, 256]")
        if ca_file is not None and scheme != "https":
            raise ValueError("ca_file requires HTTPS")
        try:
            if ca_file is not None and not isinstance(ca_file, (str, Path)):
                raise ValueError
            context = ssl.create_default_context(cafile=ca_file)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            context.check_hostname = True
            context.verify_mode = ssl.CERT_REQUIRED
        except (OSError, ValueError, TypeError, ssl.SSLError):
            raise ValueError("ca_file could not initialize a verified TLS context") from None
        import httpx
        self._client = httpx.AsyncClient(
            verify=context, trust_env=False, follow_redirects=False, timeout=None,
            cookies=CookieJar(policy=_NoCookies()),
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=0),
        )
        self._endpoint = endpoint
        self._api_key = api_key
        self._entered = False
        self._closed = False

    async def __aenter__(self):
        if self._entered or self._closed:
            raise RuntimeError("ApplicationClient must enter its context exactly once")
        await self._client.__aenter__()
        self._entered = True
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.aclose()

    async def aclose(self):
        self._closed = True
        await self._client.aclose()

    async def complete(self, payload, *, deadline, journal=None, request_id=None,
                       registered=False, on_content=None):
        """Send one text request under an absolute ``asyncio`` loop deadline.

        The caller's deadline may start at planned arrival, before a client
        queue. This same deadline covers connection, TLS, headers, all stream
        reads, awaited callbacks and response-context exit. It is not reset on
        progress. There is no automatic server-timeout header, whose accepted
        tenant cap is deployment-specific.

        With ``registered=True`` the caller has already registered this logical
        request, usually along with the entire offered plan. This method emits
        its attempt and request terminal. Otherwise it registers the request
        with no planned time. Expiry before HTTP start emits a no-attempt
        ``client_queue_timeout``. Optional ``on_content`` must be an async
        callable; its text and exception details never enter the result/journal.
        """
        import httpx
        if not self._entered or self._closed:
            raise RuntimeError("ApplicationClient must be used inside its active async context")
        loop = asyncio.get_running_loop()
        try:
            if (type(deadline) not in (int, float) or not math.isfinite(deadline)
                    or deadline - loop.time() > MAX_TIMEOUT_S):
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            raise ValueError("deadline must be finite and no more than 3600 seconds ahead") from None
        if (type(registered) is not bool or (registered and (journal is None or request_id is None))
                or (request_id is not None and (journal is None or not isinstance(request_id, str)
                                                or not request_id))):
            raise ValueError("registered requests require their journal and nonempty local request_id")
        if on_content is not None and not callable(on_content):
            raise ValueError("on_content must be an async callable")
        body, model, maximum, require_usage = validate_payload(payload)
        observation = _ApplicationObservation(journal, request_id, require_usage)
        validator = ChatStreamValidator(model, maximum, require_usage, observation)
        status = gateway_id = None
        attempted = False

        def check():
            if loop.time() >= deadline:
                raise TimeoutError("Application request deadline exceeded")

        decoder = SSEDecoder(check=check)

        async def consume(data):
            check()
            observation.fragment = None
            done = validator.accept(data)
            fragment, observation.fragment = observation.fragment, None
            if fragment is not None and on_content is not None:
                try:
                    await on_content(fragment)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    raise _CallbackFailed from None
            check()
            return done

        if not registered:
            observation.register()
        outcome = "internal_error"
        try:
            if loop.time() >= deadline:
                outcome = "client_queue_timeout"
            else:
                async with asyncio.timeout_at(deadline):
                    observation.start()
                    attempted = True
                    async with self._client.stream(
                        "POST", self._endpoint, content=body,
                        headers={"Authorization": "Bearer " + self._api_key,
                                 "Content-Type": "application/json", "Accept": "text/event-stream",
                                 "Accept-Encoding": "identity", "Connection": "close"},
                        follow_redirects=False, timeout=None,
                    ) as response:
                        status = response.status_code
                        if type(status) is not int or not 100 <= status <= 599:
                            raise Phase1HTTPError("HTTP response status is invalid")
                        observation.emit("response_headers", http_status=status)
                        identifiers = response.headers.get_list("x-specpilot-request-id")
                        if identifiers:
                            if len(identifiers) != 1 or _GATEWAY_ID.fullmatch(identifiers[0]) is None:
                                raise Phase1HTTPError("Gateway correlation header is invalid")
                            gateway_id = identifiers[0]
                        check()
                        if status != 200:
                            raise Phase1HTTPError("HTTP request was rejected", outcome="http_error")
                        if response.headers.get("content-encoding", "identity").strip().lower() not in ("", "identity"):
                            raise Phase1HTTPError("Encoded response bodies are not supported")
                        if response.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "text/event-stream":
                            raise Phase1HTTPError("Streaming response must use text/event-stream")
                        async for block in response.aiter_raw():
                            check()
                            for data in decoder.feed(block):
                                if await consume(data):
                                    break
                            if validator.done:
                                break
                        if not validator.done:
                            for data in decoder.finish():
                                if await consume(data):
                                    break
                        validator.result(status)
                    check()
                outcome = "completed"
        except asyncio.CancelledError:
            observation.end("cancelled")
            raise
        except ObservationRecordingError:
            raise
        except (TimeoutError, httpx.TimeoutException):
            outcome = "timeout"
        except httpx.RemoteProtocolError:
            outcome = "incomplete_stream" if status is not None else "network_error"
        except (httpx.RequestError, OSError):
            outcome = "network_error"
        except Phase1HTTPError as exc:
            outcome = exc.outcome
        except UnicodeError:
            outcome = "protocol_error"
        except (KeyboardInterrupt, SystemExit):
            observation.end("cancelled")
            raise
        except Exception:
            outcome = "internal_error"
        observation.end(outcome)
        return {"outcome": outcome, "http_status": status, "attempted": attempted,
                "attempt_id": observation.attempt_id if attempted else None,
                "gateway_request_id": gateway_id, "finish_reason": validator.finish,
                "done_received": validator.done, "content_events": observation.content_index,
                "content_bytes": observation.content_bytes, "usage": validator.usage}
