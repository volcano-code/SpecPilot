"""Cancellable, backpressured loopback upstream relay for the text gateway.

The caller owns the absolute request deadline, request terminals and client
response. This adapter owns one actual upstream attempt and closes its transport
before reporting success. Closing HTTP is not evidence of GPU work cancellation.
Optional HTTPX is loaded only when a service client/relay is used.
"""
from __future__ import annotations

import asyncio
from http.cookiejar import CookieJar, DefaultCookiePolicy
import json
import math

from .phase1_http import (
    ChatStreamValidator, ObservationRecordingError, Phase1HTTPError, SSEDecoder,
    _StreamObservation, _endpoint, validate_stream_payload,
)


class DownstreamDisconnected(RuntimeError):
    """The caller's stream sink could no longer accept a response."""


class _NoUpstreamCookies(DefaultCookiePolicy):
    def set_ok(self, cookie, request):
        return False

    def return_ok(self, cookie, request):
        return False


class _AttemptObservation(_StreamObservation):
    def start(self):
        self.emit("attempt_started", attempt_index=1)
        self.started = True

    def end(self, outcome):
        if self.started and not self.failed:
            self.emit("attempt_finished", outcome=outcome)
            self.started = False


def create_backend_client(max_connections: int):
    """Create the owned client without proxies, cookies, retries or idle pools."""
    if type(max_connections) is not int or max_connections < 1:
        raise ValueError("max_connections must be a positive integer")
    import httpx
    return httpx.AsyncClient(
        trust_env=False, follow_redirects=False, timeout=None,
        cookies=CookieJar(policy=_NoUpstreamCookies()),
        limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=0),
    )


def _cancel_outcome(exc: asyncio.CancelledError, deadline: float | None) -> str:
    # Only fixed owner-supplied reasons affect classification. The message is
    # never copied into the journal or a response.
    reason = exc.args[0] if exc.args else None
    if reason == "request_deadline_exceeded":
        return "timeout"
    if reason in ("client_disconnected", "service_stopping", "caller_cancelled"):
        return "cancelled"
    if deadline is not None and asyncio.get_running_loop().time() >= deadline:
        return "timeout"
    return "cancelled"


async def relay_chat(client, base_url: str, payload: dict, *, journal,
                     request_id: str, send_event, deadline: float | None = None) -> dict:
    """Forward validated JSON SSE events, preserving downstream backpressure.

    The logical request must already be registered/admitted. ``send_event`` is
    awaited for each data string and never receives ``[DONE]``. Only after this
    function returns may the gateway send that final marker and mark delivery
    complete. The returned result contains no prompt, content, or server ID.

    ``deadline`` is the owner's same absolute asyncio-loop time. It checks
    buffered parsing and classifies cancellation; the owner must also cancel
    this task when that deadline expires during a blocked network/sink await.
    There are no retries or background workers. A cancelled response context is
    closed before the attempt terminal is emitted and before the error escapes.
    """
    import httpx
    host, port = _endpoint(base_url, "/v1/chat/completions")
    expected_model, max_tokens, require_usage = validate_stream_payload(payload)
    if journal is None or not isinstance(request_id, str) or not request_id:
        raise ValueError("relay_chat requires an observation journal and request_id")
    if not callable(send_event):
        raise ValueError("send_event must be an async callable")
    if deadline is not None and (isinstance(deadline, bool)
            or not isinstance(deadline, (int, float)) or not math.isfinite(deadline)):
        raise ValueError("deadline must be a finite absolute loop time")
    # Validate serialization before emitting an actual HTTP-attempt start.
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    loop = asyncio.get_running_loop()

    def check_deadline():
        if deadline is not None and loop.time() >= deadline:
            raise TimeoutError("HTTP total deadline exceeded")

    check_deadline()
    observation = _AttemptObservation(journal, request_id, require_usage)
    validator = ChatStreamValidator(expected_model, max_tokens, require_usage, observation)
    decoder = SSEDecoder(check=check_deadline)
    headers_received = False
    try:
        observation.start()
        async with client.stream(
            "POST", f"http://{host}:{port}/v1/chat/completions", content=body,
            headers={"Accept": "text/event-stream", "Accept-Encoding": "identity",
                     "Content-Type": "application/json", "Connection": "close"},
            follow_redirects=False, timeout=None,
        ) as response:
            status = response.status_code
            if type(status) is not int or not 100 <= status <= 599:
                raise Phase1HTTPError("HTTP upstream returned an invalid status")
            observation.emit("response_headers", http_status=status)
            headers_received = True
            check_deadline()
            if status != 200:
                raise Phase1HTTPError(f"HTTP upstream returned status {status}", outcome="http_error")
            if response.headers.get("content-encoding", "identity").strip().lower() not in ("", "identity"):
                raise Phase1HTTPError("Encoded upstream response bodies are not supported")
            if response.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "text/event-stream":
                raise Phase1HTTPError("Streaming response must use text/event-stream")

            async def consume(data):
                check_deadline()
                if validator.accept(data):
                    return True
                try:
                    await send_event(data)
                except OSError:
                    raise DownstreamDisconnected("Downstream response disconnected") from None
                check_deadline()
                return False

            async for block in response.aiter_raw():
                check_deadline()
                for data in decoder.feed(block):
                    if await consume(data):
                        break
                if validator.done:
                    break
            if not validator.done:
                for data in decoder.finish():
                    if await consume(data):
                        break
            result = validator.result(status)
        # A framed DONE cannot mask a failed/late context exit.
        check_deadline()
    except asyncio.CancelledError as exc:
        observation.end(_cancel_outcome(exc, deadline))
        raise
    except ObservationRecordingError:
        # The recorder already stopped admission; no invented terminal.
        raise
    except DownstreamDisconnected:
        observation.end("cancelled")
        raise
    except (TimeoutError, httpx.TimeoutException):
        observation.end("timeout")
        raise TimeoutError("HTTP total deadline exceeded") from None
    except httpx.RemoteProtocolError:
        outcome = "incomplete_stream" if headers_received else "network_error"
        observation.end(outcome)
        raise Phase1HTTPError("HTTP upstream transport ended unexpectedly", outcome=outcome) from None
    except (httpx.RequestError, OSError):
        observation.end("network_error")
        raise Phase1HTTPError("HTTP upstream transport failed", outcome="network_error") from None
    except Phase1HTTPError as exc:
        observation.end(exc.outcome)
        raise
    except UnicodeError:
        observation.end("protocol_error")
        raise Phase1HTTPError("Completion content is not UTF-8") from None
    except (KeyboardInterrupt, SystemExit):
        observation.end("cancelled")
        raise
    except Exception:
        observation.end("internal_error")
        raise
    observation.end("completed")
    return {**result, "attempt_id": observation.attempt_id, "downstream_done_sent": False}
