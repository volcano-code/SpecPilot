"""Bounded localhost HTTP probes for the modern Target-only smoke adapter.

Transport success is protocol evidence, not proof of model provenance or GPU
execution. These helpers never retain response text, follow redirects, or use
environment proxy settings. A socket watchdog enforces one absolute deadline,
including slowly trickled response headers and bodies.
"""
from __future__ import annotations

from contextlib import contextmanager
import codecs
import hashlib
import http.client
import json
import math
import re
import socket
import threading
import time
import uuid
from urllib.parse import urlsplit

from .rounds import strict_json_loads


MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_EVENT_CHARS = 256 * 1024
MAX_LINE_CHARS = 64 * 1024
MAX_TIMEOUT_S = 3600.0


class Phase1HTTPError(RuntimeError):
    """Sanitized protocol failure; server payloads are deliberately omitted."""

    def __init__(self, message: str, *, outcome: str = "protocol_error"):
        super().__init__(message)
        self.outcome = outcome


class ObservationRecordingError(RuntimeError):
    """The client could not retain its observations; capture cannot pass."""


class _StreamObservation:
    """Translate validated protocol facts without retaining server identifiers."""

    def __init__(self, journal, request_id, require_usage):
        self.journal = journal
        self.request_id = uuid.uuid4().hex if request_id is None else request_id
        self.attempt_id = uuid.uuid4().hex
        self.rule = "content_finish_usage_done" if require_usage else "content_finish_done"
        self.started = False
        self.failed = False
        self.content_index = 0

    def emit(self, kind, **data):
        try:
            self.journal.emit(kind, self.request_id,
                attempt_id=None if kind in {"request_registered", "request_finished"} else self.attempt_id,
                **data)
        except Exception:
            self.failed = True
            raise ObservationRecordingError("Request observation recording failed") from None
        except BaseException:
            # Interrupted recorder writes can leave only a verified prefix.
            # Do not append a terminal after an uncertain write.
            self.failed = True
            raise

    def start(self):
        self.emit("request_registered", planned_ns=None, completion_rule=self.rule)
        self.emit("attempt_started", attempt_index=1)
        self.started = True

    def content(self, fragment):
        self.content_index += 1
        self.emit("content_observed", content_index=self.content_index,
                  content_bytes=len(fragment.encode("utf-8")))

    def end(self, outcome):
        if self.started and not self.failed:
            self.emit("attempt_finished", outcome=outcome)
            self.emit("request_finished", outcome=outcome)


def _observation_outcome(exc):
    if isinstance(exc, KeyboardInterrupt):
        return "cancelled"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "timeout"
    if isinstance(exc, Phase1HTTPError):
        return exc.outcome
    if isinstance(exc, UnicodeError):
        return "protocol_error"
    return "internal_error"


def _endpoint(base_url: str, path: str) -> tuple[str, int]:
    if not isinstance(base_url, str):
        raise ValueError("base_url must be an explicit loopback HTTP endpoint")
    try:
        parsed = urlsplit(base_url)
        port = parsed.port
    except (TypeError, ValueError) as exc:
        raise ValueError("base_url must be an explicit loopback HTTP endpoint") from exc
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment
            or port is None or not 1 <= port <= 65535):
        raise ValueError("base_url must be http://127.0.0.1:<port>")
    if (not isinstance(path, str) or not path.startswith("/")
            or path.startswith("//") or any(ord(c) < 33 for c in path)
            or "#" in path):
        raise ValueError("path must be an absolute local HTTP path")
    return "127.0.0.1", port


def _timeout(value: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("timeout_s must be finite, positive, and at most 3600 seconds") from exc
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(result) or not 0 < result <= MAX_TIMEOUT_S):
        raise ValueError("timeout_s must be finite, positive, and at most 3600 seconds")
    return result


@contextmanager
def _response(base_url: str, path: str, *, timeout_s: float,
              payload: dict | None = None, stream: bool = False,
              observation: _StreamObservation | None = None):
    host, port = _endpoint(base_url, path)
    deadline = time.monotonic() + _timeout(timeout_s)
    if payload is not None and not isinstance(payload, dict):
        raise ValueError("HTTP payload must be a JSON object")
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=max(0.001, deadline - time.monotonic()))
    expired = threading.Event()
    watchdog = None
    response = None

    def check_deadline() -> None:
        if expired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError("HTTP total deadline exceeded")

    try:
        if observation is not None:
            observation.start()
        # Connect has a bounded socket timeout. After connect we retain the
        # socket: HTTPConnection can clear its own reference after headers.
        conn.connect()
        check_deadline()
        transport = conn.sock

        def expire() -> None:
            expired.set()
            try:
                transport.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        watchdog = threading.Timer(max(0, deadline - time.monotonic()), expire)
        watchdog.daemon = True
        watchdog.start()
        headers = {"Accept": "text/event-stream" if stream else "application/json",
                   "Connection": "close"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        conn.request("GET" if body is None else "POST", path, body=body, headers=headers)
        response = conn.getresponse()
        if type(response.status) is not int or not 100 <= response.status <= 599:
            raise Phase1HTTPError("HTTP probe returned an invalid status")
        if observation is not None:
            observation.emit("response_headers", http_status=response.status)
        check_deadline()
        if response.status != 200:
            raise Phase1HTTPError(f"HTTP probe returned status {response.status}", outcome="http_error")
        encoding = response.getheader("Content-Encoding", "identity").strip().lower()
        if encoding not in ("", "identity"):
            raise Phase1HTTPError("Encoded HTTP bodies are not supported by smoke probes")
        if stream and response.getheader("Content-Type", "").split(";", 1)[0].strip().lower() != "text/event-stream":
            raise Phase1HTTPError("Streaming response must use text/event-stream")
        yield response, check_deadline
        check_deadline()
    except (TimeoutError, socket.timeout) as exc:
        raise TimeoutError("HTTP total deadline exceeded") from exc
    except (OSError, http.client.HTTPException) as exc:
        if expired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError("HTTP total deadline exceeded") from exc
        raise Phase1HTTPError("HTTP transport failed", outcome="network_error") from exc
    finally:
        if watchdog is not None:
            watchdog.cancel()
        if response is not None:
            response.close()
        conn.close()
        if watchdog is not None:
            watchdog.join(timeout=0.1)


def _chunks(response: http.client.HTTPResponse, check_deadline):
    total = 0
    while True:
        check_deadline()
        block = response.read1(8192)
        check_deadline()
        if not block:
            if response.length not in (None, 0):
                raise Phase1HTTPError("HTTP response ended before its declared content length", outcome="incomplete_stream")
            break
        total += len(block)
        if total > MAX_RESPONSE_BYTES:
            raise Phase1HTTPError("HTTP response exceeded the evidence size limit")
        yield block


def _json_object(raw: str) -> dict:
    try:
        value = strict_json_loads(raw)
    except (ValueError, RecursionError) as exc:
        raise Phase1HTTPError("HTTP response contains invalid JSON") from exc
    if not isinstance(value, dict):
        raise Phase1HTTPError("HTTP JSON response must be an object")
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, float) and not math.isfinite(item):
            raise Phase1HTTPError("HTTP response contains non-finite JSON numbers")
    return value


def request_json(base_url: str, path: str, *, timeout_s: float,
                 payload: dict | None = None) -> tuple[int, dict]:
    """Return one strict JSON object from an HTTP 200 loopback response."""
    with _response(base_url, path, timeout_s=timeout_s, payload=payload) as (response, check):
        raw = b"".join(_chunks(response, check))
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise Phase1HTTPError("HTTP JSON response is not UTF-8") from exc
        return response.status, _json_object(decoded)


def health(base_url: str, *, timeout_s: float) -> dict:
    """Check HTTP status independently of whether /health has a JSON body."""
    with _response(base_url, "/health", timeout_s=timeout_s) as (response, check):
        size = sum(len(block) for block in _chunks(response, check))
        return {"http_status": response.status, "response_bytes": size}


def _lines(response: http.client.HTTPResponse, check_deadline):
    decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
    pending = ""
    try:
        for block in _chunks(response, check_deadline):
            pending += decoder.decode(block)
            while True:
                match = re.search(r"\r\n|\r|\n", pending)
                if match is None or (match.group() == "\r" and match.end() == len(pending)):
                    break
                line, pending = pending[:match.start()], pending[match.end():]
                if len(line) > MAX_LINE_CHARS:
                    raise Phase1HTTPError("SSE line exceeded the evidence size limit")
                yield line
            if len(pending) > MAX_LINE_CHARS:
                raise Phase1HTTPError("SSE line exceeded the evidence size limit")
        pending += decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        raise Phase1HTTPError("SSE response is not UTF-8") from exc
    # A final CR is a complete SSE line terminator, including CR-only streams.
    if pending.endswith("\r"):
        yield pending[:-1]
        pending = ""
    if pending:
        raise Phase1HTTPError("SSE response ended with an incomplete line", outcome="incomplete_stream")


def _events(response: http.client.HTTPResponse, check_deadline):
    data_lines: list[str] = []
    event_type = "message"
    event_chars = 0
    for line in _lines(response, check_deadline):
        if line == "":
            if event_type == "error":
                raise Phase1HTTPError("Server reported an SSE error")
            if data_lines:
                if event_type not in ("message", ""):
                    raise Phase1HTTPError("Unsupported SSE event type")
                yield "\n".join(data_lines)
            data_lines, event_type, event_chars = [], "message", 0
            continue
        if line.startswith(":"):
            continue
        field, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field == "data":
            event_chars += len(value) + 1
            if event_chars > MAX_EVENT_CHARS:
                raise Phase1HTTPError("SSE event exceeded the evidence size limit")
            data_lines.append(value)
        elif field == "event":
            event_type = value
    # EOF is not a substitute for the terminating blank line of an SSE frame.
    if data_lines or event_type != "message":
        raise Phase1HTTPError("SSE response ended with an incomplete frame", outcome="incomplete_stream")


def _usage(value: object, max_tokens: int) -> dict:
    if not isinstance(value, dict):
        raise Phase1HTTPError("Completion usage must be an object")
    selected = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        count = value.get(name)
        if type(count) is not int or count < 0:
            raise Phase1HTTPError("Completion usage contains invalid token counts")
        selected[name] = count
    if (not 1 <= selected["completion_tokens"] <= max_tokens
            or selected["total_tokens"] != selected["prompt_tokens"] + selected["completion_tokens"]):
        raise Phase1HTTPError("Completion usage violates the request token budget")
    return selected


def stream_chat(base_url: str, *, timeout_s: float, payload: dict,
                journal=None, request_id: str | None = None) -> dict:
    """Validate a complete single-choice text stream and return sanitized evidence.

    A framed [DONE], a normal finish reason and nonempty text are all required.
    This checks a protocol exchange only; callers must independently establish
    process ownership and model/source identity. An optional RequestJournal
    records client observations only. The caller owns and closes that journal;
    recording failures propagate and cannot qualify a successful capture.
    """
    if not isinstance(payload, dict) or payload.get("stream") is not True:
        raise ValueError("stream_chat requires stream=True")
    expected_model = payload.get("model")
    max_tokens = payload.get("max_tokens")
    if not isinstance(expected_model, str) or not expected_model.strip():
        raise ValueError("stream_chat requires a nonempty model")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("stream_chat requires a positive integer max_tokens")
    options = payload.get("stream_options")
    if options is None:
        options = {}
    if (not isinstance(options, dict)
            or set(options) - {"include_usage", "continuous_usage_stats"}
            or any(type(value) is not bool for value in options.values())):
        raise ValueError("stream_options must contain supported boolean options")
    if options.get("continuous_usage_stats", False):
        raise ValueError("Continuous usage summaries are not supported by smoke probes")
    require_usage = options.get("include_usage", False)
    if journal is None and request_id is not None:
        raise ValueError("request_id requires an observation journal")
    observation = None if journal is None else _StreamObservation(journal, request_id, require_usage)
    try:
        result = _consume_chat(base_url, timeout_s=timeout_s, payload=payload,
                               expected_model=expected_model, max_tokens=max_tokens,
                               require_usage=require_usage, observation=observation)
    except BaseException as exc:
        if observation is not None:
            observation.end(_observation_outcome(exc))
        raise
    # A valid DONE frame alone cannot qualify completion: _response performs
    # its final deadline check and closes the transport before this terminal.
    if observation is not None:
        observation.end("completed")
    return result


def _consume_chat(base_url, *, timeout_s, payload, expected_model, max_tokens,
                  require_usage, observation):
    identifier = None
    finish = None
    content: list[str] = []
    usage = None
    count = 0
    result = None
    with _response(base_url, "/v1/chat/completions", timeout_s=timeout_s,
                   payload=payload, stream=True, observation=observation) as (response, check):
        for data in _events(response, check):
            check()
            if data == "[DONE]":
                if observation is not None:
                    observation.emit("done_observed")
                text = "".join(content)
                if finish is None or not text.strip():
                    raise Phase1HTTPError("Completion ended without finished assistant text")
                if require_usage and usage is None:
                    raise Phase1HTTPError("Completion ended without the requested usage summary")
                result = {"http_status": response.status, "finish_reason": finish,
                        "response_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "response_text_length": len(text), "chunk_count": count,
                        "usage": usage, "done_received": True}
                break
            chunk = _json_object(data)
            if "error" in chunk:
                raise Phase1HTTPError("Server reported a completion error")
            current_id = chunk.get("id")
            if not isinstance(current_id, str) or not current_id or len(current_id) > 256:
                raise Phase1HTTPError("Completion chunk has no valid id")
            if identifier is None:
                identifier = current_id
            if current_id != identifier or chunk.get("model") != expected_model:
                raise Phase1HTTPError("Completion stream identity changed or model differs")
            if chunk.get("object") != "chat.completion.chunk":
                raise Phase1HTTPError("Completion object is not a chat completion chunk")
            choices = chunk.get("choices")
            if not isinstance(choices, list) or len(choices) > 1:
                raise Phase1HTTPError("Completion must have one choice")
            if chunk.get("usage") is not None:
                if usage is not None:
                    raise Phase1HTTPError("Completion contains duplicate usage summaries")
                usage = _usage(chunk["usage"], max_tokens)
                if observation is not None:
                    observation.emit("usage_observed", completion_tokens=usage["completion_tokens"])
            if not choices:
                if finish is None or chunk.get("usage") is None:
                    raise Phase1HTTPError("Empty completion choices require final usage")
                continue
            if finish is not None:
                raise Phase1HTTPError("Completion supplied another choice after finishing")
            choice = choices[0]
            if not isinstance(choice, dict) or type(choice.get("index")) is not int or choice["index"] != 0:
                raise Phase1HTTPError("Completion choice index must be zero")
            delta = choice.get("delta")
            if not isinstance(delta, dict) or delta.get("role") not in (None, "assistant"):
                raise Phase1HTTPError("Completion delta is not an assistant message")
            if delta.get("tool_calls") or delta.get("refusal"):
                raise Phase1HTTPError("Smoke completion must contain assistant text")
            fragment = delta.get("content")
            if fragment is not None:
                if not isinstance(fragment, str):
                    raise Phase1HTTPError("Completion content is not text")
                content.append(fragment)
                if fragment and observation is not None:
                    observation.content(fragment)
            reason = choice.get("finish_reason")
            if reason is not None:
                if reason not in ("stop", "length"):
                    raise Phase1HTTPError("Completion finish reason is not successful")
                finish = reason
                if observation is not None:
                    observation.emit("finish_observed", finish_reason=finish)
            count += 1
    if result is None:
        raise Phase1HTTPError("Completion stream ended before [DONE]", outcome="incomplete_stream")
    return result
