"""Bounded asynchronous round/audit recording, independent of CUDA and SGLang.

This module records already measured rounds. It does not infer GPU execution,
make an incomplete measurement complete, or replace source labels. Queue
insertion never waits for free capacity; validation and JSON serialization are
producer work and their wall time is measured explicitly.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Mapping

from .io import write_json
from .rounds import RoundRecord, finite_number, integer, validate_round


class ObserverError(RuntimeError):
    """A recorder failed, was closed, or could not finish within its deadline."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_payload(value: Mapping[str, Any], name: str, maximum_bytes: int) -> tuple[str, dict]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")

    def validate_keys(node: Any) -> None:
        # JSON would coerce integer keys; reject them instead of silently
        # changing identifiers or fields in an audit/provenance snapshot.
        if isinstance(node, dict):
            if any(not isinstance(key, str) for key in node):
                raise ValueError(f"{name} contains a non-string JSON key")
            for item in node.values():
                validate_keys(item)
        elif isinstance(node, (list, tuple)):
            for item in node:
                validate_keys(item)

    try:
        copied = dict(value)
        validate_keys(copied)
        payload = json.dumps(copied, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        if len(payload.encode("utf-8")) > maximum_bytes:
            raise ValueError(f"{name} exceeds max_record_bytes={maximum_bytes}")
        return payload, json.loads(payload)
    except (TypeError, RecursionError) as exc:
        raise ValueError(f"{name} must contain finite, acyclic JSON values") from exc


class RoundObserver:
    """Record validated round JSONL and separate audit events on one writer.

    ``submit`` and ``audit`` return False only when the bounded queue is full.
    Invalid records raise ValueError; writer failure or post-close use raises
    ObserverError. ``close`` stops new admissions, drains calls already admitted
    and queued data, flushes, closes, and writes final observer.json. A timeout
    does not abandon an in-progress writer; call close again after it can finish.

    JSONL files are exclusive-create. Metadata is replaced atomically on normal
    completion or failure, never used to resume or append to an earlier run.
    Flush makes records visible to readers, but no fsync durability is claimed.
    Global prompt/group split identities consume bounded registry space; once
    ``max_identities`` is reached, additional distinct identities are rejected.
    """

    def __init__(
        self, output_dir: str | Path, provenance: Mapping[str, Any], *,
        max_queue: int = 1024, flush_every: int = 32,
        flush_interval_s: float = 0.25, max_record_bytes: int = 1024 * 1024,
        max_identities: int = 1_000_000,
    ) -> None:
        self.max_queue = integer(max_queue, "max_queue", minimum=1)
        self.flush_every = integer(flush_every, "flush_every", minimum=1)
        self.flush_interval_s = finite_number(flush_interval_s, "flush_interval_s")
        if self.flush_interval_s <= 0:
            raise ValueError("flush_interval_s must be positive")
        self.max_record_bytes = integer(max_record_bytes, "max_record_bytes", minimum=1)
        self.max_identities = integer(max_identities, "max_identities", minimum=1)
        _, self._provenance = _json_payload(provenance, "provenance", self.max_record_bytes)
        declared_source = self._provenance.get("source")
        if declared_source is not None and (not isinstance(declared_source, str)
                                            or declared_source not in {"engine", "fixture"}):
            raise ValueError("provenance.source must be engine or fixture when provided")
        self._declared_source = declared_source

        self.output_dir = Path(output_dir)
        self._condition = threading.Condition(threading.RLock())
        self._queue: queue.Queue[tuple[str, str, int]] = queue.Queue(maxsize=max_queue)
        self._accepting = True
        self._active_producers = 0
        self._closing = False
        self._status = "running"
        self._error: BaseException | None = None
        self._error_operation: str | None = None
        self._started = _now()
        self._finished: str | None = None
        self._start_ns = time.monotonic_ns()
        self._finish_ns: int | None = None
        self._counts: Counter[str] = Counter({
            **{f"{kind}_{name}": 0 for kind in ("round", "audit") for name in
               ("attempted", "accepted", "written", "flushed", "dropped", "invalid", "rejected", "abandoned")},
            "io_errors": 0, "close_timeouts": 0, "flushes": 0,
            "dequeued": 0, "producer_completed": 0, "observed_queue_high_water": 0,
        })
        self._timings: Counter[str] = Counter({
            "producer_wall_ns_total": 0, "producer_wall_ns_max": 0,
            "queue_wait_ns_total": 0, "queue_wait_ns_max": 0,
            "write_wall_ns_total": 0, "flush_wall_ns_total": 0,
        })
        self._sources: Counter[str] = Counter()
        self._prompt_splits: dict[str, str] = {}
        self._group_splits: dict[str, str] = {}
        self._pending_flush = 0
        self._last_flush_ns = self._start_ns
        self._streams: dict[str, Any] = {}

        self.output_dir.mkdir(parents=True, exist_ok=True)
        if any(self.output_dir.iterdir()):
            raise ValueError("Observer output directory must be empty")
        created: list[Path] = []
        try:
            for kind, filename in (("round", "rounds.jsonl"), ("audit", "events.jsonl")):
                path = self.output_dir / filename
                self._streams[kind] = path.open("x", encoding="utf-8")
                created.append(path)
            manifest_path = self.output_dir / "observer.json"
            with manifest_path.open("x", encoding="utf-8") as stream:
                created.append(manifest_path)
                stream.write(json.dumps(self.stats(), ensure_ascii=False, allow_nan=False, indent=2) + "\n")
            self._thread = threading.Thread(target=self._writer, name="specpilot-round-observer", daemon=True)
            self._thread.start()
        except BaseException:
            for stream in self._streams.values():
                stream.close()
            for path in created:
                path.unlink(missing_ok=True)
            raise

    def _raise_failed(self) -> None:
        if self._error is not None:
            raise ObserverError(f"Observer writer failed during {self._error_operation} ({type(self._error).__name__})") from self._error

    def _begin(self, kind: str) -> int:
        start = time.monotonic_ns()
        with self._condition:
            self._raise_failed()
            if not self._accepting:
                raise ObserverError("Observer no longer accepts records")
            self._active_producers += 1
            self._counts[f"{kind}_attempted"] += 1
        return start

    def _finish(self, start: int) -> None:
        elapsed = time.monotonic_ns() - start
        with self._condition:
            self._timings["producer_wall_ns_total"] += elapsed
            self._timings["producer_wall_ns_max"] = max(self._timings["producer_wall_ns_max"], elapsed)
            self._counts["producer_completed"] += 1
            self._active_producers -= 1
            self._condition.notify_all()

    def _check_identity(self, row: RoundRecord) -> tuple[set[str], bool]:
        for prompt in row.prompt_ids:
            previous = self._prompt_splits.get(prompt)
            if previous is not None and previous != row.split:
                raise ValueError("split leakage: prompt_id occurs in different splits")
        previous = self._group_splits.get(row.request_group_id)
        if previous is not None and previous != row.split:
            raise ValueError("split leakage: request_group_id occurs in different splits")
        new_prompts = set(row.prompt_ids) - self._prompt_splits.keys()
        new_group = row.request_group_id not in self._group_splits
        size = len(self._prompt_splits) + len(self._group_splits) + len(new_prompts) + int(new_group)
        if size > self.max_identities:
            raise ValueError("Observer split registry reached max_identities")
        return new_prompts, new_group

    def _enqueue(self, kind: str, payload: str, row: RoundRecord | None = None) -> bool:
        with self._condition:
            self._raise_failed()
            # In-flight producers admitted before close may still enqueue. The
            # writer waits for active_producers==0 before accepting an empty
            # queue as proof that shutdown is fully drained.
            identities = self._check_identity(row) if row is not None else None
            try:
                self._queue.put_nowait((kind, payload, time.monotonic_ns()))
            except queue.Full:
                self._counts[f"{kind}_dropped"] += 1
                return False
            self._counts[f"{kind}_accepted"] += 1
            self._counts["observed_queue_high_water"] = max(
                self._counts["observed_queue_high_water"], self._queue.qsize())
            if row is not None:
                assert identities is not None
                new_prompts, new_group = identities
                self._prompt_splits.update({prompt: row.split for prompt in new_prompts})
                if new_group:
                    self._group_splits[row.request_group_id] = row.split
                self._sources[row.source] += 1
            return True

    def submit(self, record: Mapping[str, Any] | RoundRecord) -> bool:
        """Validate, snapshot and try to enqueue one actually observed round."""
        start = self._begin("round")
        try:
            row = validate_round(record)
            if self._declared_source is not None and row.source != self._declared_source:
                raise ValueError("Round source differs from declared observer provenance")
            payload, _ = _json_payload(row.to_dict(), "round", self.max_record_bytes)
            return self._enqueue("round", payload, row)
        except ObserverError:
            with self._condition:
                self._counts["round_rejected"] += 1
            raise
        except (ValueError, TypeError):
            with self._condition:
                self._counts["round_invalid"] += 1
            raise
        finally:
            self._finish(start)

    def audit(self, event: Mapping[str, Any]) -> bool:
        """Snapshot an audit object in events.jsonl, never a training round."""
        start = self._begin("audit")
        try:
            payload, _ = _json_payload(event, "audit event", self.max_record_bytes)
            return self._enqueue("audit", payload)
        except ObserverError:
            with self._condition:
                self._counts["audit_rejected"] += 1
            raise
        except (ValueError, TypeError):
            with self._condition:
                self._counts["audit_invalid"] += 1
            raise
        finally:
            self._finish(start)

    def _write_payload(self, kind: str, payload: str) -> None:
        start = time.monotonic_ns()
        try:
            written = self._streams[kind].write(payload)
            if written != len(payload):
                raise OSError("Incomplete observer JSONL write")
        finally:
            with self._condition:
                self._timings["write_wall_ns_total"] += time.monotonic_ns() - start
        with self._condition:
            self._counts[f"{kind}_written"] += 1
        self._pending_flush += 1

    def _flush(self) -> None:
        start = time.monotonic_ns()
        try:
            for stream in self._streams.values():
                stream.flush()
        finally:
            with self._condition:
                self._timings["flush_wall_ns_total"] += time.monotonic_ns() - start
        self._pending_flush = 0
        self._last_flush_ns = time.monotonic_ns()
        with self._condition:
            self._counts["flushes"] += 1
            for kind in ("round", "audit"):
                self._counts[f"{kind}_flushed"] = self._counts[f"{kind}_written"]

    def _fail(self, error: BaseException, operation: str) -> None:
        with self._condition:
            self._counts["io_errors"] += 1
            if self._error is None:
                self._error = error
                self._error_operation = operation
            self._status = "failed"
            self._accepting = False
            self._closing = True
            self._condition.notify_all()

    def _writer(self) -> None:
        current_kind: str | None = None
        operation = "write"
        try:
            while True:
                with self._condition:
                    drained = self._closing and self._active_producers == 0 and self._queue.empty()
                if drained:
                    break
                try:
                    kind, payload, queued_ns = self._queue.get(timeout=min(self.flush_interval_s, 0.1))
                except queue.Empty:
                    if self._pending_flush:
                        operation = "flush"
                        self._flush()
                    continue
                current_kind = kind
                wait_ns = time.monotonic_ns() - queued_ns
                with self._condition:
                    self._counts["dequeued"] += 1
                    self._timings["queue_wait_ns_total"] += wait_ns
                    self._timings["queue_wait_ns_max"] = max(self._timings["queue_wait_ns_max"], wait_ns)
                try:
                    operation = "write"
                    self._write_payload(kind, payload)
                    current_kind = None
                finally:
                    self._queue.task_done()
                if (self._pending_flush >= self.flush_every or
                        (time.monotonic_ns() - self._last_flush_ns) / 1e9 >= self.flush_interval_s):
                    operation = "flush"
                    self._flush()
            operation = "flush"
            self._flush()
        except BaseException as exc:
            if current_kind is not None:
                with self._condition:
                    self._counts[f"{current_kind}_abandoned"] += 1
            self._fail(exc, operation)
        finally:
            # No accepted payload can enter after this wait: failure blocks new
            # enqueue, or normal close has already drained admitted producers.
            with self._condition:
                while self._active_producers:
                    self._condition.wait(timeout=0.1)
            while True:
                try:
                    kind, _, _ = self._queue.get_nowait()
                except queue.Empty:
                    break
                with self._condition:
                    self._counts[f"{kind}_abandoned"] += 1
                self._queue.task_done()
            for stream in self._streams.values():
                try:
                    stream.close()
                except BaseException as exc:
                    self._fail(exc, "close_stream")
            with self._condition:
                self._accepting = False
                if self._error is None:
                    self._status = "closed"
                self._finished = _now()
                self._finish_ns = time.monotonic_ns()
            try:
                write_json(self.output_dir / "observer.json", self.stats())
            except BaseException as exc:
                self._fail(exc, "write_manifest")

    def stats(self) -> dict:
        """Return an independent, JSON-safe snapshot; metrics are client I/O only."""
        with self._condition:
            counts = dict(self._counts)
            calls = counts["producer_completed"]
            accepted = counts["round_accepted"] + counts["audit_accepted"]
            written = counts["round_written"] + counts["audit_written"]
            dropped = counts["round_dropped"] + counts["audit_dropped"]
            invalid = counts["round_invalid"] + counts["audit_invalid"]
            abandoned = counts["round_abandoned"] + counts["audit_abandoned"]
            rejected = counts["round_rejected"] + counts["audit_rejected"]
            finish = self._finish_ns if self._finish_ns is not None else time.monotonic_ns()
            snapshot = {
                "schema_version": 1, "recorder": "bounded_async_round_observer",
                "status": self._status, "started_at_utc": self._started, "finished_at_utc": self._finished,
                "elapsed_s": (finish - self._start_ns) / 1e9,
                "provenance": self._provenance, "source_counts_accepted": dict(self._sources),
                "provenance_independently_verified": False,
                "gpu_execution_verified_by_observer": False,
                "complete_capture": (self._status == "closed" and accepted == written
                                     and not (dropped or invalid or abandoned or rejected or counts["io_errors"])),
                "counts": counts, "submitted": accepted, "written": written, "dropped": dropped,
                "errors": counts["io_errors"], "active_producers": self._active_producers,
                "queued_records": self._queue.qsize(),
                "split_registry_entries": len(self._prompt_splits) + len(self._group_splits),
                "config": {"max_queue": self.max_queue, "flush_every": self.flush_every,
                           "flush_interval_s": self.flush_interval_s, "max_record_bytes": self.max_record_bytes,
                           "max_identities": self.max_identities},
                "timings": {
                    "producer_wall_ms_total": self._timings["producer_wall_ns_total"] / 1e6,
                    "producer_wall_ms_mean": self._timings["producer_wall_ns_total"] / calls / 1e6 if calls else None,
                    "producer_wall_ms_max": self._timings["producer_wall_ns_max"] / 1e6 if calls else None,
                    "queue_wait_ms_mean": self._timings["queue_wait_ns_total"] / counts["dequeued"] / 1e6 if counts["dequeued"] else None,
                    "queue_wait_ms_max": self._timings["queue_wait_ns_max"] / 1e6 if counts["dequeued"] else None,
                    "write_wall_ms_total": self._timings["write_wall_ns_total"] / 1e6,
                    "flush_wall_ms_total": self._timings["flush_wall_ns_total"] / 1e6,
                },
                "error": (None if self._error is None else {
                    "type": type(self._error).__name__, "operation": self._error_operation}),
                "definitions": {
                    "submitted": "Valid round/audit payloads accepted into the queue; excludes full-queue drops.",
                    "written": "Complete lines accepted by Python's file stream; flush counters are separate.",
                    "complete_capture": "Closed without invalid/rejected/dropped/abandoned records or writer errors; not a GPU timing validity claim.",
                    "producer_wall": "Monotonic wall time of admitted submit/audit calls, including validation, snapshot, locks and enqueue; not CPU or GPU event time.",
                    "queue_wait": "Enqueue to writer dequeue, including host scheduling; not engine latency.",
                    "write_flush_wall": "Host I/O call wall times; these alone do not quantify end-to-end observer perturbation.",
                    "durability": "Buffered writes, count/idle/interval flush and close; no per-record fsync or crash-durability guarantee.",
                    "boundedness": "Queue count and serialized record size are capped; source split registry has a separate entry cap. File length is not capped.",
                },
            }
            return json.loads(json.dumps(snapshot, ensure_ascii=False, allow_nan=False))

    def close(self, timeout_s: float = 10.0) -> dict:
        """Stop new admissions and wait at most timeout_s for drain and final I/O."""
        timeout = finite_number(timeout_s, "timeout_s")
        if timeout <= 0:
            raise ValueError("timeout_s must be positive")
        with self._condition:
            self._accepting = False
            self._closing = True
            if self._status == "running":
                self._status = "closing"
            self._condition.notify_all()
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            with self._condition:
                self._counts["close_timeouts"] += 1
                self._raise_failed()
            raise ObserverError("Observer close deadline exceeded; writer may still finish, and close can be retried")
        with self._condition:
            self._raise_failed()
        return self.stats()

    def __enter__(self) -> "RoundObserver":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.close()
        return False

