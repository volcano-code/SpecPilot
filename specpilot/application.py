"""Fixed-arrival application runs with private inputs and replayable public evidence.

Only numeric schedules, local aliases and protocol facts are retained. The
caller owns prompts, documents, credentials and any streamed text callback.
"""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import stat
import time
import uuid

from .application_workload import (coding_messages, evaluate_application_run,
    load_application_plan, public_plan, rag_messages, validate_application_plan)
from .observability import RequestJournal, replay_observations
from .rounds import strict_json_loads


_INPUT_BYTES = 16 * 1024 * 1024
_JOURNAL_BYTES = 64 * 1024 * 1024
_FILES = {"plan.json": 1024 * 1024, "delivery.json": 1024 * 1024,
          "observations/journal.json": 32768, "observations/events.jsonl": _JOURNAL_BYTES}
_OUTCOMES = {"completed", "http_error", "protocol_error", "incomplete_stream",
             "timeout", "network_error", "cancelled", "internal_error",
             "client_queue_timeout", "not_started"}
_HEX_ID = re.compile(r"[0-9a-f]{32}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _signature(value):
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns)


def _unchanged_file(path, signature):
    try:
        if _signature(Path(path).lstat()) != signature:
            raise ValueError("Application evidence changed while it was being read")
    except OSError:
        raise ValueError("Application evidence changed while it was being read") from None


def _read_regular(path, maximum, *, retain=True):
    """Read one stable regular file, hashing the same bytes optionally retained.

    Large event journals use ``retain=False``; this helper never needs a full
    in-memory copy of those files. The signature also binds the later replay to
    the file observed at the outer run-manifest check.
    """
    target = Path(path)
    try:
        before = target.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
            raise ValueError("Application input must be a bounded regular file")
        signature = _signature(before)
        descriptor = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                             | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0))
        digest, size = hashlib.sha256(), 0
        data = bytearray() if retain else None
        with os.fdopen(descriptor, "rb") as stream:
            if _signature(os.fstat(stream.fileno())) != signature:
                raise ValueError("Application input changed while it was being opened")
            while block := stream.read(65536):
                size += len(block)
                if size > maximum:
                    raise ValueError("Application input exceeds its byte budget")
                digest.update(block)
                if data is not None:
                    data.extend(block)
            if size != before.st_size or _signature(os.fstat(stream.fileno())) != signature:
                raise ValueError("Application input changed while it was being read")
            _unchanged_file(target, signature)
    except OSError:
        raise ValueError("Application file could not be read safely") from None
    return (None if data is None else bytes(data),
            {"bytes": size, "sha256": digest.hexdigest()}, signature)


def _json_value(raw):
    try:
        return strict_json_loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError("Application input must be strict UTF-8 JSON") from None


def _read_json(path, maximum):
    raw, _, _ = _read_regular(path, maximum)
    return _json_value(raw)


def _write_new(path, value, *, compact=False):
    data = json.dumps(value, allow_nan=False, ensure_ascii=not compact, sort_keys=True,
                      **({"separators": (",", ":")} if compact else {"indent": 2})).encode("utf-8")
    if not compact:
        data += b"\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)


def load_application_credentials(path):
    """Read an exact private alias-to-bearer-token object, without printing it."""
    target = Path(path)
    if os.name == "posix" and target.exists() and stat.S_IMODE(target.stat().st_mode) & 0o077:
        raise ValueError("Application credential file must not be group/world accessible")
    value = _read_json(target, 32768)
    if (not isinstance(value, dict) or not 1 <= len(value) <= 32
            or any(not isinstance(key, str) or not isinstance(token, str)
                   or re.fullmatch(r"[A-Za-z0-9_-]{16,512}", token) is None
                   for key, token in value.items())):
        raise ValueError("Application credentials must map private tenant aliases to bearer tokens")
    return value


def prepare_application_plan(tasks_path, output_path):
    """Build real coding/context-retrieval messages into a new private plan.

    Preparation and lexical retrieval precede load timing. No local repository
    traversal, arbitrary code execution, external search or model call occurs.
    """
    source = _read_json(tasks_path, _INPUT_BYTES)
    if (not isinstance(source, dict) or set(source) != {
            "schema_version", "model", "max_concurrency", "documents", "requests"}
            or type(source["schema_version"]) is not int or source["schema_version"] != 1
            or not isinstance(source["requests"], list) or not 1 <= len(source["requests"]) <= 1000
            or not isinstance(source["documents"], list)):
        raise ValueError("Application task file has an invalid schema")
    requests = []
    fields = {"tenant", "workload", "arrival_s", "deadline_s", "max_tokens", "slo", "input"}
    for row in source["requests"]:
        if not isinstance(row, dict) or set(row) != fields or not isinstance(row["input"], dict):
            raise ValueError("Application task has unknown or missing fields")
        data = row["input"]
        if row["workload"] == "coding":
            if not {"task", "code"} <= set(data) or set(data) - {"task", "code", "history"}:
                raise ValueError("Coding task requires task/code and optional text history")
            messages = coding_messages(data["task"], data["code"], history=data.get("history", ()))
        elif row["workload"] == "rag":
            if "question" not in data or set(data) - {"question", "top_k"}:
                raise ValueError("Retrieval task requires question and optional top_k")
            messages = rag_messages(data["question"], source["documents"], top_k=data.get("top_k", 3))
        else:
            raise ValueError("Application workload must be coding or rag")
        requests.append({key: value for key, value in row.items() if key != "input"} | {"messages": messages})
    plan = validate_application_plan({key: source[key] for key in ("schema_version", "model", "max_concurrency")}
                                    | {"requests": requests})
    # Validate even an unused corpus; accepted inputs have one documented shape.
    if source["documents"]:
        from .application_workload import retrieve_documents
        retrieve_documents("schema validation", source["documents"], top_k=1)
    target = Path(output_path).expanduser().absolute()
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    _write_new(target, plan, compact=True)
    return {"schema_version": 1, "operation": "application_prepare", "prepared": True,
            "requests": len(requests), "schedule": public_plan(plan),
            "private_plan_written": True, "model_executed": False}


def _file_record(root, name):
    _, record, _ = _read_regular(root / name, _FILES[name], retain=False)
    return {"path": name, **record}


def _manifest_records(value):
    if not isinstance(value, list) or len(value) != len(_FILES):
        raise ValueError("Invalid application file manifest")
    for name, record in zip(sorted(_FILES), value):
        if (not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}
                or record["path"] != name or type(record["bytes"]) is not int
                or not 0 <= record["bytes"] <= _FILES[name]
                or not isinstance(record["sha256"], str) or _SHA256.fullmatch(record["sha256"]) is None):
            raise ValueError("Invalid application file manifest")
    return value


def _deliveries(value, schedule, replay):
    if (not isinstance(value, dict) or set(value) != {"schema_version", "requests"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1):
        raise ValueError("Invalid application delivery schema")
    rows = value["requests"]
    if not isinstance(rows, list) or len(rows) > len(schedule["requests"]):
        raise ValueError("Invalid application delivery count")
    observed = {row["request_id"]: row for row in replay["requests"]}
    offered = {row["request_id"] for row in schedule["requests"]}
    seen, gateway_ids = set(), set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
                "request_id", "gateway_request_id", "attempt_id", "outcome", "attempted"}:
            raise ValueError("Invalid application delivery fields")
        request_id = row["request_id"]
        if not isinstance(request_id, str) or request_id not in offered or request_id in seen:
            raise ValueError("Unknown or duplicate application delivery")
        seen.add(request_id)
        if (not isinstance(row["outcome"], str) or row["outcome"] not in _OUTCOMES
                or type(row["attempted"]) is not bool):
            raise ValueError("Invalid application delivery outcome")
        gateway_id = row["gateway_request_id"]
        if gateway_id is not None:
            if (not isinstance(gateway_id, str) or _HEX_ID.fullmatch(gateway_id) is None
                    or gateway_id in gateway_ids or row["attempted"] is not True):
                raise ValueError("Invalid or reused gateway request identity")
            gateway_ids.add(gateway_id)
        observation = observed.get(request_id)
        if (observation is None or observation["outcome"] != row["outcome"]
                or bool(observation["attempts"]) != row["attempted"]
                or observation["latest_attempt_id"] != row["attempt_id"]):
            raise ValueError("Delivery facts disagree with the client journal")
    terminal_ids = {row["request_id"] for row in replay["requests"] if row["terminal_observed"]}
    return seen == terminal_ids, rows


def replay_application_run(run_dir):
    """Recompute from bounded hash-bound schedule, deliveries and event replay."""
    root = Path(run_dir).expanduser().absolute()
    if root.is_symlink() or (root / "observations").is_symlink():
        raise ValueError("Application evidence directories cannot be symlinks")
    manifest_raw, _, manifest_signature = _read_regular(root / "run.json", 32768)
    manifest = _json_value(manifest_raw)
    if (not isinstance(manifest, dict) or set(manifest) != {"schema_version", "operation", "files"}
            or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
            or manifest["operation"] != "application_run"):
        raise ValueError("Invalid application run manifest")
    expected = _manifest_records(manifest["files"])
    actual, snapshots, signatures = [], {}, {}
    for name in sorted(_FILES):
        retain = name in {"plan.json", "delivery.json"}
        raw, record, signature = _read_regular(root / name, _FILES[name], retain=retain)
        actual.append({"path": name, **record})
        signatures[name] = signature
        if retain:
            snapshots[name] = raw
    if actual != expected:
        raise ValueError("Application evidence changed after the run was sealed")
    # Parse the verified snapshots rather than reopening policy or delivery
    # files after their hash check. Replay itself has stable-file checks; the
    # outer signatures bind that replay to this run's original manifest.
    schedule = _json_value(snapshots["plan.json"])
    replay = replay_observations(root / "observations", max_bytes=_JOURNAL_BYTES,
                                 max_events=100000, max_requests=1000)
    expected_events = next(record["sha256"] for record in actual
                           if record["path"] == "observations/events.jsonl")
    if replay.get("events_sha256") != expected_events:
        raise ValueError("Application observation evidence changed during replay")
    if replay.get("producer") != "application_client" or replay.get("schema_version") != 1:
        raise ValueError("Application run needs its own client observation journal")
    report = evaluate_application_run(schedule, replay)
    delivery_complete, deliveries = _deliveries(
        _json_value(snapshots["delivery.json"]), schedule, replay)
    for name, signature in signatures.items():
        _unchanged_file(root / name, signature)
    _unchanged_file(root / "run.json", manifest_signature)
    if root.is_symlink() or (root / "observations").is_symlink():
        raise ValueError("Application evidence directories cannot be symlinks")
    evidence_valid = replay.get("valid") is True and delivery_complete
    report.update(operation="application_report", evidence_valid=evidence_valid,
        delivery_accounting_complete=delivery_complete,
        all_requests_slo_passed=bool(evidence_valid and report["accounting_complete"]
                                   and report["good_requests"] == report["offered"]),
        deliveries=deliveries,
        plan_file_sha256=next(row["sha256"] for row in actual if row["path"] == "plan.json"),
        observation_events_sha256=replay.get("events_sha256"),
        tls_peer_identity_attested=False, payload_content_attested=False,
        scope="application_client_http_protocol_and_slo_accounting")
    return report


async def run_application(plan, *, base_url, credentials, output_dir, ca_file=None, on_content=None):
    """Offer every predeclared request without stretching arrivals to capacity.

    ``on_content(request_id, text)`` is an optional async caller-owned sink. Its
    latency is part of the absolute deadline. Content is never saved here.
    Cancellation closes all started HTTP calls before closing an incomplete
    journal; future arrivals remain missing rather than receiving invented times.
    """
    from .application_client import ApplicationClient
    plan = validate_application_plan(plan)
    schedule = public_plan(plan)
    aliases = {row["tenant"] for row in plan["requests"]}
    if (not isinstance(credentials, dict) or set(credentials) != aliases
            or any(not isinstance(token, str) or re.fullmatch(r"[A-Za-z0-9_-]{16,512}", token) is None
                   for token in credentials.values())):
        raise ValueError("Credentials must match every private plan tenant exactly")
    if on_content is not None and not callable(on_content):
        raise ValueError("Content sink must be an async callable")
    root = Path(output_dir).expanduser().absolute()
    deliveries = {}
    tasks = []
    journal = None
    finished = False
    async with AsyncExitStack() as stack:
        clients = {}
        for alias in sorted(aliases):
            clients[alias] = await stack.enter_async_context(
                ApplicationClient(base_url, api_key=credentials[alias], ca_file=ca_file))
        root.mkdir(parents=True, exist_ok=False, mode=0o700)
        _write_new(root / "plan.json", schedule)
        journal = RequestJournal(root / "observations", run_id=str(uuid.uuid4()),
            producer="application_client", origin_ns=time.monotonic_ns(),
            max_events=100000, max_bytes=_JOURNAL_BYTES, max_requests=1000)
        gate = asyncio.Semaphore(plan["max_concurrency"])
        loop = asyncio.get_running_loop()

        def finish_without_attempt(request_id, outcome):
            journal.emit("request_finished", request_id, outcome=outcome)
            deliveries[request_id] = {"request_id": request_id, "outcome": outcome,
                "gateway_request_id": None, "attempt_id": None, "attempted": False}

        async def execute(row, public):
            request_id = public["request_id"]
            planned_ns = round(public["arrival_s"] * 1_000_000_000)
            deadline_ns = planned_ns + round(public["deadline_s"] * 1_000_000_000)
            queued = delegated = acquired = False
            try:
                while (remaining := planned_ns - journal.now_ns()) > 0:
                    await asyncio.sleep(remaining / 1_000_000_000)
                journal.emit("request_queued", request_id)
                queued = True
                remaining = (deadline_ns - journal.now_ns()) / 1_000_000_000
                if remaining <= 0:
                    finish_without_attempt(request_id, "client_queue_timeout")
                    return
                deadline = loop.time() + remaining
                try:
                    async with asyncio.timeout_at(deadline):
                        await gate.acquire()
                        acquired = True
                except TimeoutError:
                    finish_without_attempt(request_id, "client_queue_timeout")
                    return
                if journal.now_ns() >= deadline_ns:
                    finish_without_attempt(request_id, "client_queue_timeout")
                    return
                payload = {"model": plan["model"], "messages": row["messages"],
                    "max_tokens": row["max_tokens"], "stream": True,
                    "stream_options": {"include_usage": True}, "temperature": 0, "n": 1}

                async def sink(fragment):
                    result = on_content(request_id, fragment)
                    if not inspect.isawaitable(result):
                        raise TypeError("Content sink must return an awaitable")
                    await result

                delegated = True
                result = await clients[row["tenant"]].complete(payload, deadline=deadline,
                    journal=journal, request_id=request_id, registered=True,
                    on_content=sink if on_content is not None else None)
                deliveries[request_id] = {"request_id": request_id,
                    **{name: result[name] for name in ("outcome", "gateway_request_id", "attempt_id", "attempted")}}
            except asyncio.CancelledError:
                if queued and not delegated:
                    finish_without_attempt(request_id, "cancelled")
                raise
            finally:
                if acquired:
                    gate.release()

        try:
            for row in schedule["requests"]:
                journal.emit("request_registered", row["request_id"],
                    planned_ns=round(row["arrival_s"] * 1_000_000_000),
                    completion_rule="content_finish_usage_done")
            tasks = [asyncio.create_task(execute(row, public))
                     for row, public in zip(plan["requests"], schedule["requests"])]
            await asyncio.gather(*tasks)
            finished = True
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            replay = journal.close(completed=finished)
            # A cancelled call raises after retaining its terminal in the
            # journal. It cannot return a response-header mapping to this owner.
            # Reconstruct only body-free facts actually present in that journal.
            for row in replay["requests"]:
                if row["terminal_observed"] and row["request_id"] not in deliveries:
                    deliveries[row["request_id"]] = {"request_id": row["request_id"],
                        "gateway_request_id": None, "attempt_id": row["latest_attempt_id"],
                        "outcome": row["outcome"], "attempted": bool(row["attempts"])}
            _write_new(root / "delivery.json", {"schema_version": 1,
                "requests": [deliveries[key] for key in sorted(deliveries)]})
            _write_new(root / "run.json", {"schema_version": 1, "operation": "application_run",
                "files": [_file_record(root, name) for name in sorted(_FILES)]})
            report = replay_application_run(root)
            _write_new(root / "report.json", report)
    return report
