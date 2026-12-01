"""Client-side, fixed-arrival HTTP/SSE measurements.

The worker limit bounds transport concurrency, not the offered arrival process.
Both latency and the request timeout include any client queue. No GPU execution
or tokenization is inferred from receiving an HTTP response.
"""

from __future__ import annotations

import codecs
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import http.client
import hashlib
import json
import math
from pathlib import Path
import socket
import threading
import time
from typing import Callable, Iterator
from urllib.parse import urlsplit, urlunsplit
import uuid

from .trace import load_trace


class StreamProtocolError(Exception):
    """A deliberately body-free protocol error."""


def _positive_number(value: object, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(number) or number < 0 or (not allow_zero and number == 0):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")
    return number


def _redact(value: object, api_key: str | None) -> object:
    """Never persist authorization fields or an explicitly supplied credential."""
    if isinstance(value, dict):
        secret_names = {"api_key", "apikey", "authorization", "password", "access_token"}
        return {
            str(key): "[REDACTED]" if str(key).lower().replace("-", "_") in secret_names
            else _redact(item, api_key)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item, api_key) for item in value]
    if isinstance(value, str) and api_key:
        return value.replace(api_key, "[REDACTED]")
    return value


def _endpoint(base_url: str) -> tuple[str, str, int | None, str, str]:
    if not isinstance(base_url, str):
        raise ValueError("base_url must be an HTTP(S) URL")
    try:
        parts = urlsplit(base_url)
        port = parts.port
    except ValueError:
        raise ValueError("base_url must be a valid HTTP(S) URL") from None
    if (parts.scheme not in {"http", "https"} or not parts.hostname
            or parts.username is not None or parts.password is not None
            or parts.query or parts.fragment):
        raise ValueError("base_url must be HTTP(S), without credentials, query or fragment")
    path = parts.path.rstrip("/")
    if path.endswith("/v1/completions"):
        pass
    elif path.endswith("/v1"):
        path += "/completions"
    else:
        path += "/v1/completions"
    normalized = urlunsplit((parts.scheme, parts.netloc, path, "", ""))
    return parts.scheme, parts.hostname, port, path, normalized


def _iter_sse(response: http.client.HTTPResponse, remaining: Callable[[], None]) -> Iterator[tuple[str, str]]:
    """Parse UTF-8 SSE, including split reads, CRLF/CR and multiline data.

    A blank line dispatches an event. Pending data at EOF is discarded as
    required by SSE framing; it must not turn a truncated stream into success.
    """
    decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
    text_buffer = ""
    data_lines: list[str] = []
    event_type = "message"
    event_size = 0
    max_event_chars = 8 * 1024 * 1024

    def consume_line(line: str) -> tuple[str, str] | None:
        nonlocal data_lines, event_type, event_size
        if line == "":
            result = (event_type, "\n".join(data_lines)) if data_lines else None
            data_lines, event_type, event_size = [], "message", 0
            return result
        if line.startswith(":"):
            return None
        field, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field == "data":
            event_size += len(value)
            if event_size > max_event_chars:
                raise StreamProtocolError("sse_event_too_large")
            data_lines.append(value)
        elif field == "event":
            event_type = value
        return None

    while True:
        remaining()
        block = response.read1(65536)
        at_eof = not block
        text_buffer += decoder.decode(block, final=at_eof)
        if len(text_buffer) > max_event_chars:
            raise StreamProtocolError("sse_line_too_large")
        start = 0
        index = 0
        while index < len(text_buffer):
            char = text_buffer[index]
            if char not in "\r\n":
                index += 1
                continue
            if char == "\r" and index + 1 == len(text_buffer) and not at_eof:
                break
            line = text_buffer[start:index]
            index += 1
            if char == "\r" and index < len(text_buffer) and text_buffer[index] == "\n":
                index += 1
            start = index
            event = consume_line(line)
            if event is not None:
                yield event
        text_buffer = text_buffer[start:]
        if at_eof:
            return


def _measure_request(
    row: dict, queued_s: float, origin: float,
    endpoint: tuple[str, str, int | None, str, str], model: str,
    timeout_s: float, api_key: str | None, emit: Callable[[dict], None],
) -> dict:
    planned_s = row["arrival_s"]
    result = {
        "schema_version": 1, "request_id": row["request_id"],
        "split": row["split"], "metadata": _redact(row["metadata"], api_key),
        "planned_arrival_s": planned_s, "queued_at_s": queued_s,
        "client_dispatch_lag_s": max(0.0, queued_s - planned_s),
        "send_s": None, "first_content_s": None, "end_s": None,
        "client_queue_s": None, "client_lag_s": None,
        "ttft_s": None, "server_ttft_s": None, "e2e_s": None,
        "server_e2e_s": None, "max_content_gap_s": None,
        "final_stall_s": None, "max_stream_silence_s": None,
        "content_event_count": 0, "completion_tokens": None,
        "token_count_source": None, "finish_reason": None,
        "done_received": False, "http_status": None,
        "complete": False, "status": "incomplete_stream", "error": None,
    }
    deadline = origin + planned_s + timeout_s
    connection: http.client.HTTPConnection | None = None
    response: http.client.HTTPResponse | None = None
    transport_socket: socket.socket | None = None
    last_content_s: float | None = None

    def check_remaining() -> None:
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            raise TimeoutError
        current_socket = transport_socket or (connection.sock if connection is not None else None)
        if current_socket is not None:
            current_socket.settimeout(remaining_s)

    try:
        if time.monotonic() >= deadline:
            result["status"] = "client_queue_timeout"
            result["error"] = "deadline_expired_before_http_start"
            return result
        scheme, host, port, path, _ = endpoint
        connection_type = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        connection = connection_type(host, port=port, timeout=deadline - time.monotonic())
        body = json.dumps({
            "model": model, "prompt": row["prompt"], "max_tokens": row["max_tokens"],
            "temperature": row["temperature"], "n": 1, "stream": True,
            "stream_options": {"include_usage": True},
        }, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        result["send_s"] = time.monotonic() - origin
        result["client_queue_s"] = max(0.0, result["send_s"] - queued_s)
        result["client_lag_s"] = max(0.0, result["send_s"] - planned_s)
        # HTTP start includes connection establishment. No redirects are followed,
        # preventing credentials from being forwarded to a different endpoint.
        connection.request("POST", path, body=body, headers=headers)
        transport_socket = connection.sock
        check_remaining()
        response = connection.getresponse()
        result["http_status"] = response.status
        if response.status < 200 or response.status >= 300:
            result["status"], result["error"] = "http_error", "non_success_http_status"
            return result
        content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "text/event-stream":
            raise StreamProtocolError("expected_text_event_stream")
        for event_type, data in _iter_sse(response, check_remaining):
            if event_type in {"ping", "heartbeat"}:
                continue
            if data.strip() == "[DONE]":
                result["done_received"] = True
                break
            try:
                item = json.loads(data, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
            except (ValueError, TypeError):
                raise StreamProtocolError("invalid_sse_json") from None
            if not isinstance(item, dict):
                raise StreamProtocolError("sse_payload_must_be_object")
            if "error" in item or event_type == "error":
                raise StreamProtocolError("server_stream_error")
            usage = item.get("usage")
            if isinstance(usage, dict):
                count = usage.get("completion_tokens")
                if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                    result["completion_tokens"] = count
                    result["token_count_source"] = "server_usage"
                else:
                    result["completion_tokens"] = None
                    result["token_count_source"] = None
            choices = item.get("choices", [])
            if not isinstance(choices, list):
                raise StreamProtocolError("invalid_choices")
            for choice in choices:
                if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                    raise StreamProtocolError("unexpected_choice")
                text = choice.get("text")
                if text is None and isinstance(choice.get("delta"), dict):
                    text = choice["delta"].get("content")
                if text is not None and not isinstance(text, str):
                    raise StreamProtocolError("invalid_content")
                if text:
                    observed_s = time.monotonic() - origin
                    if result["first_content_s"] is None:
                        result["first_content_s"] = observed_s
                        result["ttft_s"] = observed_s - planned_s
                        result["server_ttft_s"] = observed_s - result["send_s"]
                    if last_content_s is not None:
                        gap = observed_s - last_content_s
                        result["max_content_gap_s"] = max(result["max_content_gap_s"] or 0.0, gap)
                    last_content_s = observed_s
                    result["content_event_count"] += 1
                    safe_text = _redact(text, api_key)
                    emit({
                        "schema_version": 1, "request_id": row["request_id"],
                        "event_index": result["content_event_count"] - 1,
                        "observed_s": observed_s, "since_planned_s": observed_s - planned_s,
                        "since_http_start_s": observed_s - result["send_s"],
                        "text": safe_text, "content_redacted": safe_text != text,
                        "token_count": None, "measurement_source": "http",
                        "workload_source": _redact(row["metadata"].get("source", "unspecified"), api_key),
                    })
                finish = choice.get("finish_reason")
                if finish is not None:
                    if not isinstance(finish, str) or not finish:
                        raise StreamProtocolError("invalid_finish_reason")
                    result["finish_reason"] = _redact(finish[:128], api_key)
        result["complete"] = result["done_received"] and result["finish_reason"] is not None
        result["status"] = "complete" if result["complete"] else "incomplete_stream"
        if not result["complete"]:
            result["error"] = "missing_done_or_finish_reason"
    except (TimeoutError, socket.timeout):
        result["status"], result["error"] = "timeout", "request_deadline_exceeded"
    except StreamProtocolError as exc:
        result["status"], result["error"] = "protocol_error", str(exc)
    except UnicodeError:
        result["status"], result["error"] = "protocol_error", "invalid_utf8"
    except (OSError, http.client.HTTPException):
        result["status"], result["error"] = "network_error", "http_transport_failed"
    except Exception:
        # Do not persist exception strings: servers/proxies can echo credentials.
        result["status"], result["error"] = "internal_error", "request_processing_failed"
    finally:
        result["end_s"] = time.monotonic() - origin
        result["e2e_s"] = max(0.0, result["end_s"] - planned_s)
        if result["send_s"] is not None:
            result["server_e2e_s"] = max(0.0, result["end_s"] - result["send_s"])
        if last_content_s is not None:
            result["final_stall_s"] = max(0.0, result["end_s"] - last_content_s)
            result["max_stream_silence_s"] = max(result["max_content_gap_s"] or 0.0, result["final_stall_s"])
        if response is not None:
            response.close()
        if connection is not None:
            connection.close()
    return result


def run_benchmark(
    trace_path: str | Path, base_url: str, model: str, output_dir: str | Path,
    *, max_workers: int = 8, timeout_s: float = 60.0,
    api_key: str | None = None, slo_ttft_s: float = 1.0, slo_gap_s: float = 0.2,
) -> dict:
    """Run a finite open-loop trace and persist all offered request outcomes.

    ``timeout_s`` starts at planned arrival, including client concurrency queue.
    ``server_ttft_s`` is client-observed HTTP-start-to-first-content time, not a
    GPU or server-internal measurement. A complete stream needs finish + [DONE].
    Existing measurement files are never overwritten.
    """
    rows = load_trace(trace_path)
    endpoint = _endpoint(base_url)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a nonempty string")
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    timeout_s = _positive_number(timeout_s, "timeout_s")
    slo_ttft_s = _positive_number(slo_ttft_s, "slo_ttft_s", allow_zero=True)
    slo_gap_s = _positive_number(slo_gap_s, "slo_gap_s", allow_zero=True)
    if api_key is not None and (not isinstance(api_key, str) or "\r" in api_key or "\n" in api_key):
        raise ValueError("api_key must be a single-line string")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    files = [destination / name for name in ("metadata.json", "requests.jsonl", "content_events.jsonl", "summary.json")]
    if any(path.exists() for path in files):
        raise FileExistsError("Measurement files already exist; choose a new output directory")
    metadata = _redact({
        "schema_version": 1, "run_id": str(uuid.uuid4()), "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "measurement_source": "http", "gpu_verified": False,
        "hardware_claim": "unverified", "endpoint": endpoint[4], "model": model,
        "trace_path": str(Path(trace_path)), "offered": len(rows),
        "trace_sha256": hashlib.sha256(Path(trace_path).read_bytes()).hexdigest(),
        "workload_sources": sorted({str(row["metadata"].get("source", "unspecified")) for row in rows}),
        "splits": sorted({row["split"] for row in rows}),
        "max_workers": max_workers, "timeout_s": timeout_s,
        "timeout_scope": "planned_arrival_to_stream_end",
        "slo": {"ttft_s": slo_ttft_s, "gap_s": slo_gap_s},
        "stream_completion_rule": "finish_reason_and_done",
        "arrival_schedule": "fixed_open_loop",
        "clock": "monotonic_seconds_from_run_start",
        "send_time_definition": "HTTP attempt start, including connection establishment",
        "gap_definition": "observed content event gaps and final stall; no invented per-token timestamps",
        "log_flush_policy": "Each content event and completed request is flushed; no fsync durability guarantee.",
    }, api_key)
    files[0].write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lock = threading.Lock()
    origin = time.monotonic()
    with files[1].open("x", encoding="utf-8") as request_log, files[2].open("x", encoding="utf-8") as event_log:
        def emit(event: dict) -> None:
            with lock:
                event_log.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                # A stalled stream may never produce an outcome. Make each
                # observed event visible before waiting for its next network read.
                event_log.flush()

        def measure_and_persist(row: dict, queued_s: float) -> dict:
            outcome = _measure_request(row, queued_s, origin, endpoint, model,
                                       timeout_s, api_key, emit)
            with lock:
                request_log.write(json.dumps(outcome, ensure_ascii=False, allow_nan=False) + "\n")
                request_log.flush()
            return outcome

        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="specpilot-http") as executor:
            futures = []
            for row in rows:
                target = origin + row["arrival_s"]
                while (delay := target - time.monotonic()) > 0:
                    time.sleep(min(delay, 0.25))
                queued_s = time.monotonic() - origin
                # Persist inside the task so outcomes appear while the arrival
                # loop is still scheduling and write errors reach future.result().
                future = executor.submit(measure_and_persist, row, queued_s)
                futures.append(future)
            for future in as_completed(futures):
                future.result()
        event_log.flush()
    metadata["duration_s"] = time.monotonic() - origin
    metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
    metadata["status"] = "finished"
    files[0].write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    from .reporting import build_report
    report = build_report(destination)
    files[3].write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
