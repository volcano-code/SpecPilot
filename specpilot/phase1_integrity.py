"""Offline byte checks against commit-bound engine/model file inventories.

An inventory digest binds the supplied metadata, not its author. Successful
verification proves that the observed files match that inventory at inspection
boundaries. It is not independent provenance attestation, a kernel validation,
or protection against files changing after verification.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import time

from .compatibility import load_compatibility_manifest, manifest_sha256, validate_compatibility_manifest
from .rounds import strict_json_loads


_FIELDS = {"schema_version", "kind", "repo", "revision", "origin", "scope",
           "source_prefix", "complete", "files"}
_SCOPES = {
    "engine": ("engine_github_git_tree", "python_source_files", "python/sglang/"),
    "model": ("model_huggingface_tree", "repository_files", ""),
}
_MAX_FILES = 100_000
_MAX_INVENTORY_BYTES = 64 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024
_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_HEX = re.compile(r"[0-9a-f]+\Z")


def _object(value, fields: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{label} has missing or unsupported fields")
    return value


def _relative_path(value: object) -> str:
    if (not isinstance(value, str) or not value or len(value) > 4096
            or "\\" in value or any(ord(char) < 32 or ord(char) == 127 for char in value)):
        raise ValueError("Inventory path must be a safe relative POSIX path")
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise ValueError("Inventory path must be valid UTF-8") from exc
    parts = value.split("/")
    if (PurePosixPath(value).is_absolute() or ":" in parts[0]
            or any(part in {"", ".", ".."} for part in parts)):
        raise ValueError("Inventory path must be a safe relative POSIX path")
    return value


def _profile(value: dict | str | Path) -> dict:
    return (validate_compatibility_manifest(value) if isinstance(value, dict)
            else load_compatibility_manifest(value))


def validate_inventory(value: dict, profile: dict | str | Path | None = None,
                       kind: str | None = None) -> dict:
    """Validate metadata and optional compatibility binding; never inspect files.

    ``complete`` is a declaration from the metadata collector, not a signature.
    Engine inventory scope is every tracked Python file under python/sglang;
    model scope is every file in the pinned model repository, including metadata.
    """
    result = deepcopy(_object(value, _FIELDS, "inventory"))
    if type(result["schema_version"]) is not int or result["schema_version"] != 1:
        raise ValueError("Inventory schema_version must be 1")
    declared_kind = result["kind"]
    if not isinstance(declared_kind, str) or declared_kind not in _SCOPES or (kind is not None and kind != declared_kind):
        raise ValueError("Inventory kind must match engine or model")
    if kind is not None and kind not in _SCOPES:
        raise ValueError("Unsupported inventory kind")
    origin, scope, prefix = _SCOPES[declared_kind]
    if (result["origin"], result["scope"], result["source_prefix"]) != (origin, scope, prefix):
        raise ValueError("Inventory origin/scope/source_prefix do not match its kind")
    if result["complete"] is not True:
        raise ValueError("Inventory metadata traversal is not complete")
    if not isinstance(result["repo"], str) or not _REPO.fullmatch(result["repo"]):
        raise ValueError("Inventory repo must be an owner/repository identifier")
    revision = result["revision"]
    if (not isinstance(revision, str) or len(revision) not in (40, 64)
            or not _HEX.fullmatch(revision)):
        raise ValueError("Inventory revision must be a full lowercase hexadecimal commit")
    files = result["files"]
    if not isinstance(files, list) or not 1 <= len(files) <= _MAX_FILES:
        raise ValueError("Inventory must contain a bounded, nonempty file list")
    paths = set()
    for item in files:
        _object(item, {"path", "size", "digest"}, "inventory file")
        path = _relative_path(item["path"])
        if path in paths:
            raise ValueError("Inventory contains duplicate paths")
        paths.add(path)
        if declared_kind == "engine" and not path.endswith(".py"):
            raise ValueError("Engine inventory scope contains Python source files only")
        if type(item["size"]) is not int or not 0 <= item["size"] < 2**63:
            raise ValueError("Inventory file size must be a nonnegative integer")
        digest = _object(item["digest"], {"algorithm", "value"}, "inventory digest")
        algorithm, encoded = digest["algorithm"], digest["value"]
        lengths = {"git_blob_sha1": 40, "sha256": 64}
        if (not isinstance(algorithm, str) or algorithm not in lengths or not isinstance(encoded, str)
                or len(encoded) != lengths[algorithm] or not _HEX.fullmatch(encoded)):
            raise ValueError("Inventory digest algorithm/value is invalid")
        if declared_kind == "engine" and algorithm != "git_blob_sha1":
            raise ValueError("GitHub Python source inventory requires Git blob SHA-1 identities")
    for path in paths:
        if any(parent.as_posix() in paths for parent in PurePosixPath(path).parents if parent.as_posix() != "."):
            raise ValueError("Inventory file path collides with another file's directory")
    result["files"] = sorted(files, key=lambda item: item["path"])
    if profile is not None:
        normalized = _profile(profile)
        expected = normalized[declared_kind]
        if result["repo"] != expected["repo"] or result["revision"] != expected["revision"]:
            raise ValueError("Inventory repo/revision differs from the compatibility profile")
    return result


def inventory_sha256(value: dict) -> str:
    normalized = validate_inventory(value)
    encoded = json.dumps(normalized, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_inventory(path: str | Path, profile: dict | str | Path | None = None,
                   kind: str | None = None) -> dict:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Inventory must be a regular metadata file")
        if before.st_size > _MAX_INVENTORY_BYTES:
            raise ValueError("Inventory exceeds the metadata size limit")
        raw = stream.read(_MAX_INVENTORY_BYTES + 1)
        after = os.fstat(stream.fileno())
    if len(raw) > _MAX_INVENTORY_BYTES:
        raise ValueError("Inventory exceeds the metadata size limit")
    if len(raw) != before.st_size or _signature(before) != _signature(after):
        raise ValueError("Inventory changed while its metadata was read")
    return validate_inventory(strict_json_loads(raw.decode("utf-8")), profile, kind)


class _FileFailure(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise _FileFailure("verification_deadline_exceeded")


def _signature(value: os.stat_result) -> tuple:
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns)


def _observe(path: Path) -> tuple:
    # HF snapshot file symlinks point outside the snapshot to immutable blobs.
    # Directory symlinks are rejected during the scope scan, avoiding hidden
    # source trees and recursive directory traversal through links.
    link = path.lstat()
    resolved = path.resolve(strict=True)
    target = path.stat()
    return (str(resolved), _signature(link), _signature(target))


def _hash_file(path: Path, expected: dict, deadline: float) -> tuple[dict, tuple]:
    _deadline(deadline)
    before = _observe(path)
    if not stat.S_ISREG(before[2][2]):
        raise _FileFailure("non_regular_file")
    if before[2][3] != expected["size"]:
        raise _FileFailure("size_mismatch")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(before[0], flags)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise _FileFailure("non_regular_file")
        if _signature(opened) != before[2]:
            raise _FileFailure("file_changed_during_verification")
        algorithm = expected["digest"]["algorithm"]
        hasher = (hashlib.sha1(f"blob {expected['size']}\0".encode("ascii"))
                  if algorithm == "git_blob_sha1" else hashlib.sha256())
        size = 0
        while True:
            _deadline(deadline)
            block = os.read(descriptor, _CHUNK_BYTES)
            _deadline(deadline)
            if not block:
                break
            size += len(block)
            if size > expected["size"]:
                raise _FileFailure("file_changed_during_verification")
            hasher.update(block)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if (size != expected["size"] or _signature(after) != _signature(opened)
            or _observe(path) != before):
        raise _FileFailure("file_changed_during_verification")
    observed = hasher.hexdigest()
    if observed != expected["digest"]["value"]:
        raise _FileFailure("digest_mismatch")
    return {"path": expected["path"], "status": "verified", "bytes": size,
            "digest": {"algorithm": algorithm, "value": observed},
            "resolved_path": before[0], "is_symlink": stat.S_ISLNK(before[1][2])}, before


def _ignored_model_file(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return (parts[:2] == (".cache", "huggingface")
            or ("__pycache__" in parts[:-1] and path.endswith(".pyc")))


def _scope_files(root: Path, kind: str, deadline: float) -> tuple[set[str], int]:
    found: set[str] = set()
    ignored = 0
    visited = 0

    def on_error(error):
        raise error

    for parent, directories, files in os.walk(root, followlinks=False, onerror=on_error):
        _deadline(deadline)
        directories.sort()
        files.sort()
        for name in list(directories):
            path = Path(parent) / name
            relative = path.relative_to(root).as_posix()
            if kind == "model" and relative == ".cache/huggingface":
                directories.remove(name)
                ignored += 1
                continue
            if path.is_symlink():
                raise _FileFailure("symlink_directory_not_supported")
        for name in files:
            _deadline(deadline)
            visited += 1
            if visited > _MAX_FILES:
                raise _FileFailure("filesystem_file_count_limit")
            relative = (Path(parent) / name).relative_to(root).as_posix()
            if ((kind == "engine" and not relative.endswith(".py"))
                    or (kind == "model" and _ignored_model_file(relative))):
                ignored += 1
                continue
            found.add(relative)
    return found, ignored


def verify_inventory(inventory_path: str | Path, root_path: str | Path,
                     profile: dict | str | Path, kind: str, *, timeout_s: float = 3600) -> dict:
    """Stream local files and compare a complete, profile-bound inventory.

    The deadline is checked between local file operations and each bounded read;
    this is not a hard timeout for a stalled network filesystem. Files are not
    locked and may change after inspection. Ordinary filesystem failures return
    blocked evidence; invalid metadata/profile inputs raise ValueError.
    """
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or not 0 < timeout_s <= 86400:
        raise ValueError("timeout_s must be finite, positive, and at most 86400 seconds")
    normalized_profile = _profile(profile)
    inventory = load_inventory(inventory_path, normalized_profile, kind)
    root = Path(root_path).expanduser().resolve()
    started = time.monotonic()
    deadline = started + timeout_s
    report = {
        "schema_version": 1, "operation": "verify_inventory", "kind": kind,
        "scope": inventory["scope"], "repo": inventory["repo"], "revision": inventory["revision"],
        "source_prefix": inventory["source_prefix"], "root_path": str(root),
        "inventory_sha256": inventory_sha256(inventory),
        "manifest_sha256": manifest_sha256(normalized_profile),
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "blocked", "ready": False, "files": [], "blockers": [],
        "unexpected_paths": [], "ignored_out_of_scope_entries": 0,
        "expected_file_count": len(inventory["files"]), "verified_file_count": 0,
        "expected_bytes": sum(item["size"] for item in inventory["files"]), "verified_bytes": 0,
        "file_bytes_match_inventory": False, "source_scope_verified": False,
        "model_snapshot_files_verified": False, "inventory_origin": inventory["origin"],
        "origin_is_declared_metadata": True, "source_independently_attested": False,
        "model_execution_verified": False, "gpu_execution_verified": False,
        "performance_claims_allowed": False, "network_used": False,
        "verification_boundary": "supplied inventory; local stable file observations; no post-check immutability",
    }
    observations: dict[str, tuple] = {}
    expected_paths = {item["path"] for item in inventory["files"]}
    try:
        _deadline(deadline)
        if not root.is_dir():
            raise _FileFailure("root_directory_missing")
        found, ignored = _scope_files(root, kind, deadline)
        report["ignored_out_of_scope_entries"] = ignored
        report["unexpected_paths"] = sorted(found - expected_paths)
        if report["unexpected_paths"]:
            report["blockers"].append({"code": "unexpected_files_in_verification_scope"})
        for item in inventory["files"]:
            try:
                verified, observation = _hash_file(root / item["path"], item, deadline)
                report["files"].append(verified)
                observations[item["path"]] = observation
                report["verified_bytes"] += verified["bytes"]
                report["verified_file_count"] += 1
            except _FileFailure as exc:
                report["files"].append({"path": item["path"], "status": "blocked", "code": exc.code})
                report["blockers"].append({"path": item["path"], "code": exc.code})
                if exc.code == "verification_deadline_exceeded":
                    break
            except (OSError, RuntimeError) as exc:
                code = "missing_file" if isinstance(exc, FileNotFoundError) else "file_access_failed"
                report["files"].append({"path": item["path"], "status": "blocked", "code": code})
                report["blockers"].append({"path": item["path"], "code": code})
        # Check earlier files again after later large shards were read, and scan
        # for source additions made while hashing. This is observation, not a
        # filesystem freeze or a promise about later model execution.
        for path, before in observations.items():
            _deadline(deadline)
            try:
                if _observe(root / path) != before:
                    raise _FileFailure("file_changed_during_verification")
            except (OSError, RuntimeError, _FileFailure):
                report["blockers"].append({"path": path, "code": "file_changed_during_verification"})
                for entry in report["files"]:
                    if entry["path"] == path:
                        entry.update(status="blocked", code="file_changed_during_verification")
                        report["verified_file_count"] -= 1
                        report["verified_bytes"] -= entry["bytes"]
                        break
        after_paths, _ = _scope_files(root, kind, deadline)
        if after_paths != found:
            report["blockers"].append({"code": "file_set_changed_during_verification"})
            report["unexpected_paths"] = sorted((found | after_paths) - expected_paths)
        _deadline(deadline)
    except _FileFailure as exc:
        report["blockers"].append({"code": exc.code})
    except (OSError, RuntimeError):
        report["blockers"].append({"code": "filesystem_access_failed"})
    ready = not report["blockers"] and report["verified_file_count"] == report["expected_file_count"]
    report.update(ready=ready, status="matched" if ready else "blocked",
                  file_bytes_match_inventory=ready,
                  source_scope_verified=ready and kind == "engine",
                  model_snapshot_files_verified=ready and kind == "model",
                  elapsed_s=time.monotonic() - started)
    return report
