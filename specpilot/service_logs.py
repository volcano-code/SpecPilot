"""Private, bounded operational JSONL logs, separate from audit observations.

Only fixed lifecycle codes and terminal request metadata enter this writer.
Rotation deliberately drops the oldest operational records; it never accesses
the immutable RequestJournal. Snapshot reads are entirely in memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
import time


_REQUEST_ID = re.compile(r"[0-9a-f]{32}\Z")
_TENANT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_OUTCOMES = frozenset({
    "completed", "http_error", "protocol_error", "incomplete_stream", "timeout",
    "network_error", "cancelled", "internal_error", "client_queue_timeout",
    "not_started", "admission_rejected", "invalid_request", "service_unavailable",
    "quota_rejected",
})
_LIFECYCLE = frozenset({"service_started", "service_draining", "service_closed", "service_failed"})
_SERVICE_FAILURES = frozenset({
    "service_initialization_failed", "observation_recording_failed",
    "observation_recording_interrupted", "request_cleanup_timeout",
    "backend_client_cleanup_timeout", "backend_client_cleanup_failed",
    "service_shutdown_incomplete", "observation_close_failed",
    "service_report_write_failed", "request_finalizer_cancelled",
    "request_cleanup_incomplete", "operational_log_write_failed",
    "operational_log_close_failed", "metrics_recording_failed",
})
_ERROR_CODES = frozenset({
    "operational_log_create_failed", "operational_log_event_invalid",
    "operational_log_write_failed", "operational_log_rotate_failed",
    "operational_log_integrity_failed", "operational_log_close_failed",
    "operational_log_closed", "operational_log_failed",
})
_MAX_INTEGER = 2**63 - 1
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


@dataclass(frozen=True, slots=True)
class OperationalLogConfig:
    max_bytes: int = 1048576
    backup_count: int = 3

    def __post_init__(self):
        for name, lower, upper in (("max_bytes", 1024, 4194304), ("backup_count", 1, 8)):
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict or set(value) - {"max_bytes", "backup_count"}:
            raise ValueError("Operational log configuration has unknown fields or invalid type")
        return cls(**value)

    def as_dict(self):
        return {"max_bytes": self.max_bytes, "backup_count": self.backup_count}


class OperationalLogError(RuntimeError):
    """Fixed failure code only; filesystem paths and underlying errors are omitted."""

    def __init__(self, code="operational_log_failed"):
        self.code = code if type(code) is str and code in _ERROR_CODES else "operational_log_failed"
        super().__init__(self.code)


@dataclass(slots=True)
class _Segment:
    identity: tuple[int, int]
    bytes: int = 0
    records: int = 0
    digest: object = field(default_factory=hashlib.sha256)


def _identity(info):
    return info.st_dev, info.st_ino


def _open_parent(path):
    """Walk existing directories without following any symlink component."""
    descriptor = os.open(path.anchor, _DIRECTORY_FLAGS)
    try:
        for component in path.parts[1:]:
            following = os.open(component, _DIRECTORY_FLAGS, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = following
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


class RotatingOperationalLog:
    """Exclusive synchronous writer with at most backup_count + 1 retained files.

    The parent directory must exist. The output directory must be new, and all
    path components must be real directories. Aliases must come from the service
    configuration. Invalid events and I/O failures permanently fail the writer.
    A failed writer remains inspectable through snapshot(); close() returns a
    failed summary if retained files can be verified, otherwise a typed error.
    """

    def __init__(self, output_dir, config: OperationalLogConfig, *, tenant_ids=()):
        if type(config) is not OperationalLogConfig:
            raise ValueError("config must be an OperationalLogConfig")
        if (type(tenant_ids) not in (tuple, list) or len(tenant_ids) > 128
                or any(type(alias) is not str or _TENANT_ID.fullmatch(alias) is None
                       for alias in tenant_ids) or len(set(tenant_ids)) != len(tenant_ids)):
            raise ValueError("Operational log tenant aliases must be unique configured aliases")
        self.config = config
        self._tenant_ids = frozenset(tenant_ids)
        self._lock = threading.RLock()
        self._segments = {}
        self._parent_fd = self._dir_fd = self._fd = None
        self._closed = False
        self._failure = self._close_error = None
        self._rotations = self._total_records = self._dropped_records = 0
        try:
            self.output_dir = Path(output_dir).expanduser().absolute()
            if ".." in self.output_dir.parts or not self.output_dir.name:
                raise ValueError
            self._parent_fd = _open_parent(self.output_dir.parent)
            os.mkdir(self.output_dir.name, 0o700, dir_fd=self._parent_fd)
            self._dir_fd = os.open(self.output_dir.name, _DIRECTORY_FLAGS, dir_fd=self._parent_fd)
            os.fchmod(self._dir_fd, 0o700)
            self._directory_identity = _identity(os.fstat(self._dir_fd))
            self._new_active()
        except Exception:
            self._failure = "operational_log_create_failed"
            self._release_handles()
            raise OperationalLogError(self._failure) from None

    @staticmethod
    def _name(index):
        return "events.jsonl" if index == 0 else f"events.jsonl.{index}"

    def _release_handles(self):
        failed = False
        for attribute in ("_fd", "_dir_fd", "_parent_fd"):
            descriptor = getattr(self, attribute)
            setattr(self, attribute, None)
            if descriptor is not None:
                try:
                    os.close(descriptor)
                except OSError:
                    failed = True
        return failed

    def _new_active(self):
        descriptor = os.open(self._name(0), os.O_RDWR | os.O_CREAT | os.O_EXCL
                             | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=self._dir_fd)
        try:
            os.fchmod(descriptor, 0o600)
            segment = _Segment(_identity(os.fstat(descriptor)))
        except BaseException:
            os.close(descriptor)
            raise
        self._fd = descriptor
        self._segments[0] = segment

    @staticmethod
    def _matches_file(info, segment, *, links=1):
        return (stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                and info.st_nlink == links and _identity(info) == segment.identity
                and info.st_size == segment.bytes)

    def _check_layout(self):
        directory = os.stat(self.output_dir.name, dir_fd=self._parent_fd, follow_symlinks=False)
        if (not stat.S_ISDIR(directory.st_mode) or stat.S_IMODE(directory.st_mode) != 0o700
                or _identity(directory) != self._directory_identity
                or _identity(os.fstat(self._dir_fd)) != self._directory_identity):
            raise ValueError
        for index in range(self.config.backup_count + 1):
            try:
                info = os.stat(self._name(index), dir_fd=self._dir_fd, follow_symlinks=False)
            except FileNotFoundError:
                if index in self._segments:
                    raise ValueError from None
            else:
                if index not in self._segments or not self._matches_file(info, self._segments[index]):
                    raise ValueError
        if self._fd is not None and not self._matches_file(os.fstat(self._fd), self._segments[0]):
            raise ValueError

    def _rotate(self):
        os.fsync(self._fd)
        descriptor, self._fd = self._fd, None
        os.close(descriptor)
        oldest = self._segments.get(self.config.backup_count)
        if oldest is not None:
            os.unlink(self._name(self.config.backup_count), dir_fd=self._dir_fd)
            self._dropped_records += oldest.records
            del self._segments[self.config.backup_count]
        for index in sorted(self._segments, reverse=True):
            source, destination = self._name(index), self._name(index + 1)
            segment = self._segments[index]
            # link() creates the destination exclusively, so an unexpected file
            # or symlink is never overwritten, even if it appears mid-rotation.
            os.link(source, destination, src_dir_fd=self._dir_fd,
                    dst_dir_fd=self._dir_fd, follow_symlinks=False)
            for name in (source, destination):
                info = os.stat(name, dir_fd=self._dir_fd, follow_symlinks=False)
                if not self._matches_file(info, segment, links=2):
                    raise ValueError
            os.unlink(source, dir_fd=self._dir_fd)
            self._segments[index + 1] = self._segments.pop(index)
        self._new_active()
        self._rotations += 1

    def emit(self, kind, *, request_id=None, tenant_id=None, outcome=None,
             elapsed_s=None, failure=None, **unexpected):
        """Emit one allowlisted event; unknown fields fail without echoing input."""
        with self._lock:
            if self._closed:
                raise OperationalLogError("operational_log_closed")
            if self._failure is not None:
                raise OperationalLogError(self._failure)
            stage = "operational_log_event_invalid"
            try:
                if unexpected or type(kind) is not str:
                    raise ValueError
                data = {}
                if kind == "request_finished":
                    if (type(request_id) is not str or _REQUEST_ID.fullmatch(request_id) is None
                            or type(outcome) is not str or outcome not in _OUTCOMES
                            or type(elapsed_s) not in (int, float) or failure is not None):
                        raise ValueError
                    elapsed = float(elapsed_s)
                    if elapsed < 0 or not math.isfinite(elapsed):
                        raise ValueError
                    data = {"request_id": request_id, "outcome": outcome, "elapsed_s": elapsed}
                    if tenant_id is not None:
                        if type(tenant_id) is not str or tenant_id not in self._tenant_ids:
                            raise ValueError
                        data["tenant_id"] = tenant_id
                elif kind in _LIFECYCLE:
                    if any(value is not None for value in (request_id, tenant_id, outcome, elapsed_s)):
                        raise ValueError
                    if kind == "service_failed":
                        if type(failure) is not str or failure not in _SERVICE_FAILURES:
                            raise ValueError
                        data["failure"] = failure
                    elif failure is not None:
                        raise ValueError
                else:
                    raise ValueError
                timestamp = time.time_ns()
                if (type(timestamp) is not int or not 0 <= timestamp <= _MAX_INTEGER
                        or self._total_records >= _MAX_INTEGER):
                    raise ValueError
                record = {"schema_version": 1, "sequence": self._total_records + 1,
                          "timestamp_ns": timestamp, "kind": kind, **data}
                payload = (json.dumps(record, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False) + "\n").encode("ascii")
                if len(payload) > min(1024, self.config.max_bytes):
                    raise ValueError
                stage = "operational_log_integrity_failed"
                self._check_layout()
                if self._segments[0].bytes + len(payload) > self.config.max_bytes:
                    stage = "operational_log_rotate_failed"
                    self._rotate()
                stage = "operational_log_write_failed"
                if os.write(self._fd, payload) != len(payload):
                    raise OSError
                segment = self._segments[0]
                segment.digest.update(payload)
                segment.bytes += len(payload)
                segment.records += 1
                self._total_records += 1
            except Exception:
                self._failure = stage
                raise OperationalLogError(stage) from None

    def _summary(self):
        files = [{"file": self._name(index), "bytes": segment.bytes,
                  "records": segment.records, "sha256": segment.digest.hexdigest()}
                 for index, segment in sorted(self._segments.items(), reverse=True)]
        return {"schema_version": 1,
                "status": "failed" if self._failure else "closed" if self._closed else "running",
                "failure": self._failure, "config": self.config.as_dict(),
                "rotations": self._rotations, "total_records": self._total_records,
                "retained_records": sum(item["records"] for item in files),
                "dropped_records": self._dropped_records,
                "retained_bytes": sum(item["bytes"] for item in files), "files": files}

    def snapshot(self):
        """Return bounded counters and cached file metadata without filesystem I/O."""
        with self._lock:
            return self._summary()

    def _verify_files(self):
        self._check_layout()
        for index, segment in self._segments.items():
            descriptor = os.open(self._name(index), os.O_RDONLY | os.O_NOFOLLOW
                                 | os.O_CLOEXEC | os.O_NONBLOCK, dir_fd=self._dir_fd)
            try:
                if not self._matches_file(os.fstat(descriptor), segment):
                    raise ValueError
                digest, size, records = hashlib.sha256(), 0, 0
                while size <= self.config.max_bytes:
                    chunk = os.read(descriptor, min(65536, self.config.max_bytes + 1 - size))
                    if not chunk:
                        break
                    size += len(chunk)
                    records += chunk.count(b"\n")
                    digest.update(chunk)
                if (size != segment.bytes or records != segment.records
                        or digest.digest() != segment.digest.digest()
                        or not self._matches_file(os.fstat(descriptor), segment)):
                    raise ValueError
            finally:
                os.close(descriptor)
        self._check_layout()

    def close(self):
        """Verify only the bounded, known files and release all descriptors."""
        with self._lock:
            if not self._closed:
                self._closed = True
                stage = "operational_log_close_failed"
                try:
                    if self._fd is not None:
                        os.fsync(self._fd)
                    stage = "operational_log_integrity_failed"
                    self._verify_files()
                except Exception:
                    self._failure = self._failure or stage
                    self._close_error = stage
                finally:
                    if self._release_handles():
                        self._failure = self._failure or "operational_log_close_failed"
                        self._close_error = self._close_error or "operational_log_close_failed"
            if self._close_error:
                raise OperationalLogError(self._close_error) from None
            return {**self._summary(), "passed": self._failure is None}
