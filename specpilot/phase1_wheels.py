"""Read-only checks of installed RECORDs and version-bound engine Python files.

RECORD checks establish agreement with local installation metadata, not an
independent signature or proof of the original wheel download. Source checks
compare the installed Python scope with a supplied immutable Git inventory.
Neither operation imports the engine or certifies native/GPU execution.
"""
from __future__ import annotations

import base64
import binascii
import csv
from datetime import datetime, timezone
from email.parser import BytesParser
import hashlib
import importlib.metadata
import io
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import time

from .compatibility import manifest_sha256, validate_compatibility_manifest
from .phase1_dependencies import _read_bounded, parse_hashed_requirements, validate_resolved_lock
from .phase1_integrity import inventory_sha256, load_inventory
from .rounds import strict_json_loads


MAX_FILES = 250_000
MAX_DISTRIBUTIONS = 4096
MAX_METADATA_BYTES = 16 * 1024 * 1024
MAX_HASH_BYTES = 64 * 1024**3
MAX_SINGLE_FILE_BYTES = 8 * 1024**3
CHUNK_BYTES = 1024 * 1024
_HASHES = {"sha256": 32, "sha384": 48, "sha512": 64}
_PACKAGING_REFERENCE = ("sgl-project/sglang", "0.5.23", "297e54fd105e974cdf401e5b4d20253a22c16f90")
_GENERATED = frozenset({"_version.py"})
_OMITTED_PREFIXES = ("kernels/aot/",)


class AuditFailure(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _deadline(limit):
    if time.monotonic() >= limit:
        raise AuditFailure("audit_deadline_exceeded")


def _timeout(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 86400:
        raise ValueError("timeout_s must be finite, positive, and at most 86400 seconds")
    return time.monotonic() + value


def _signature(value):
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _within(path, prefix):
    if not path.is_relative_to(prefix) or path == prefix:
        raise AuditFailure("path_outside_interpreter_prefix")


def _observe(path, prefix):
    _within(path, prefix)
    link = path.lstat()
    resolved = path.resolve(strict=True)
    _within(resolved, prefix)
    target = path.stat()
    if not stat.S_ISREG(target.st_mode):
        raise AuditFailure("non_regular_file")
    return str(resolved), _signature(link), _signature(target)


def _stream(path, prefix, deadline, *, algorithm="sha256", expected_size=None,
            expected_digest=None, git_blob=False, collect=False, observations=None, budget=None):
    _deadline(deadline)
    before = _observe(path, prefix)
    size_limit = MAX_METADATA_BYTES if collect else MAX_SINGLE_FILE_BYTES
    if before[2][3] > size_limit:
        raise AuditFailure("file_size_limit")
    if expected_size is not None and before[2][3] != expected_size:
        raise AuditFailure("size_mismatch")
    if budget is not None and budget["bytes_read"] + before[2][3] > MAX_HASH_BYTES:
        raise AuditFailure("hashed_byte_limit")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(before[0], flags)
    blocks = []
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or _signature(opened) != before[2]:
            raise AuditFailure("file_changed_during_audit")
        hasher = hashlib.new(algorithm)
        if git_blob:
            hasher.update(f"blob {before[2][3]}\0".encode("ascii"))
        size = 0
        while True:
            _deadline(deadline)
            block = os.read(fd, CHUNK_BYTES)
            _deadline(deadline)
            if not block:
                break
            size += len(block)
            if budget is not None:
                budget["bytes_read"] += len(block)
                if budget["bytes_read"] > MAX_HASH_BYTES:
                    raise AuditFailure("hashed_byte_limit")
            if size > before[2][3] or size > size_limit:
                raise AuditFailure("file_changed_during_audit")
            hasher.update(block)
            if collect:
                blocks.append(block)
        if size != before[2][3] or _signature(os.fstat(fd)) != before[2] or _observe(path, prefix) != before:
            raise AuditFailure("file_changed_during_audit")
    finally:
        os.close(fd)
    digest = hasher.hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise AuditFailure("digest_mismatch")
    if observations is not None:
        if path in observations and observations[path] != before:
            raise AuditFailure("file_changed_during_audit")
        observations[path] = before
    return {"bytes": size, "digest": digest, "is_symlink": stat.S_ISLNK(before[1][2])}, b"".join(blocks)


def _recheck(observations, prefix, deadline):
    for path, before in observations.items():
        _deadline(deadline)
        try:
            if _observe(path, prefix) != before:
                raise AuditFailure("file_changed_during_audit")
        except (OSError, RuntimeError):
            raise AuditFailure("file_changed_during_audit") from None


def _profile(path):
    return validate_compatibility_manifest(strict_json_loads(_read_bounded(path).decode("utf-8")))


def _record_path(base, relative, prefix):
    if (not isinstance(relative, str) or not relative or len(relative) > 4096
            or "\\" in relative or any(ord(c) < 32 or ord(c) == 127 for c in relative)):
        raise AuditFailure("unsafe_record_path")
    parts = relative.split("/")
    if PurePosixPath(relative).is_absolute() or ":" in parts[0] or any(p in {"", "."} for p in parts):
        raise AuditFailure("unsafe_record_path")
    # Installed console scripts legitimately use ../../../bin/name. Both the
    # normalized lexical path and its observed target must remain in this prefix.
    path = Path(os.path.abspath(base / relative))
    _within(path, prefix)
    return path


def _parse_digest(value):
    if "=" not in value:
        raise AuditFailure("invalid_record_digest")
    algorithm, encoded = value.split("=", 1)
    if algorithm not in _HASHES:
        raise AuditFailure("unsupported_record_digest")
    try:
        raw = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
        if len(raw) != _HASHES[algorithm] or base64.urlsafe_b64encode(raw).decode().rstrip("=") != encoded:
            raise ValueError("noncanonical")
    except (ValueError, binascii.Error):
        raise AuditFailure("invalid_record_digest") from None
    return algorithm, raw.hex()


def _parse_record(raw, base, record_path, prefix, deadline):
    entries = []
    seen = set()
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
        for row in reader:
            _deadline(deadline)
            if len(row) != 3 or len(entries) >= MAX_FILES:
                raise AuditFailure("invalid_or_oversized_record")
            relative, digest, encoded_size = row
            path = _record_path(base, relative, prefix)
            if path in seen:
                raise AuditFailure("duplicate_record_path")
            seen.add(path)
            if encoded_size and not re.fullmatch(r"[0-9]{1,19}", encoded_size):
                raise AuditFailure("invalid_record_size")
            size = int(encoded_size) if encoded_size else None
            if size is not None and size >= 2**63:
                raise AuditFailure("invalid_record_size")
            algorithm, value = _parse_digest(digest) if digest else (None, None)
            if digest and size is None:
                raise AuditFailure("hashed_record_file_has_no_size")
            if not digest:
                is_generated_metadata = (path.parent == record_path.parent
                                         and path.name in {"RECORD", "INSTALLER", "REQUESTED", "direct_url.json"})
                if not is_generated_metadata and not relative.endswith(".pyc"):
                    raise AuditFailure("unhashed_non_generated_record_file")
            entries.append({"record_path": relative, "path": path, "size": size,
                            "algorithm": algorithm, "digest": value})
    except (UnicodeError, csv.Error):
        raise AuditFailure("invalid_record_csv") from None
    if not entries or record_path not in seen:
        raise AuditFailure("record_does_not_list_itself")
    if not any(entry["algorithm"] is not None and entry["size"] > 0 for entry in entries):
        raise AuditFailure("record_has_no_hashed_payload")
    # This API audits wheel installations, whose minimum metadata is METADATA,
    # WHEEL and RECORD. The first two must participate in the byte check; merely
    # parsing METADATA for a version cannot make a self-only RECORD successful.
    # Do not require a code file: dependency-only metapackage wheels are valid.
    by_path = {entry["path"]: entry for entry in entries}
    for name in ("METADATA", "WHEEL"):
        entry = by_path.get(record_path.parent / name)
        if entry is None or entry["algorithm"] is None:
            raise AuditFailure("required_wheel_metadata_not_hashed")
        if entry["size"] <= 0:
            raise AuditFailure("required_wheel_metadata_empty")
    return entries


def _discover(names, prefix, deadline):
    selected = {name: [] for name in names}
    extras = set()
    count = 0
    for dist in importlib.metadata.distributions():
        _deadline(deadline)
        count += 1
        if count > MAX_DISTRIBUTIONS:
            raise AuditFailure("distribution_count_limit")
        # Physical wheel installs expose a PathDistribution. Reading _path here
        # lets us bound and type-check METADATA/RECORD before importing their text.
        metadata_dir = getattr(dist, "_path", None)
        if not isinstance(metadata_dir, Path) or not metadata_dir.name.endswith(".dist-info"):
            continue
        stem = metadata_dir.name[:-len(".dist-info")]
        if "-" not in stem:
            continue
        name = _canonical(stem.rsplit("-", 1)[0])
        if name in names:
            selected[name].append(metadata_dir.absolute())
        else:
            extras.add(name)
    return selected, sorted(extras)


def _load_distribution(metadata_dir, expected_name, prefix, deadline, observations, budget):
    _within(metadata_dir, prefix)
    if not metadata_dir.is_dir() or metadata_dir.is_symlink():
        raise AuditFailure("invalid_distribution_metadata_directory")
    base = metadata_dir.parent
    meta_result, raw = _stream(metadata_dir / "METADATA", prefix, deadline, collect=True,
                               observations=observations, budget=budget)
    metadata = BytesParser().parsebytes(raw, headersonly=True)
    if len(metadata.get_all("Name", [])) != 1 or len(metadata.get_all("Version", [])) != 1:
        raise AuditFailure("invalid_distribution_identity")
    name, version = metadata["Name"], metadata["Version"]
    if _canonical(name) != expected_name or not isinstance(version, str):
        raise AuditFailure("distribution_identity_mismatch")
    record_path = metadata_dir / "RECORD"
    record_result, raw_record = _stream(record_path, prefix, deadline, collect=True,
                                        observations=observations, budget=budget)
    entries = _parse_record(raw_record, base, record_path, prefix, deadline)
    return {"name": expected_name, "version": version, "metadata_path": str(metadata_dir),
            "metadata_sha256": meta_result["digest"], "record_sha256": record_result["digest"],
            "entries": entries, "base": base}


def _base_report(operation, prefix):
    return {"schema_version": 1, "operation": operation,
            "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            "interpreter": str(Path(sys.executable).absolute()), "prefix": str(prefix),
            "isolated_virtual_environment": sys.prefix != sys.base_prefix,
            "status": "blocked", "passed": False, "blockers": [],
            "wheel_archive_verified": False, "source_independently_attested": False,
            "deployment_ready": False,
            "model_execution_verified": False, "gpu_execution_verified": False,
            "performance_claims_allowed": False, "network_used": False,
            "observation_boundary": "bounded stable local file observations; not protection against later mutation"}


def _failure(exc):
    if isinstance(exc, AuditFailure):
        return exc.code
    return "missing_file" if isinstance(exc, FileNotFoundError) else "file_access_or_metadata_error"


def audit_installed_records(lock_path, *, timeout_s=600):
    """Check every hashed RECORD entry of the current locked distributions.

    A RECORD can be altered with its files; agreement is not authentication of
    the original distribution archive. Unhashed generated metadata/bytecode is
    counted separately. Other distributions are listed but outside this scope.
    """
    deadline = _timeout(timeout_s)
    started = time.monotonic()
    prefix = Path(sys.prefix).resolve()
    report = _base_report("audit_installed_records", prefix)
    report.update(record_consistency_verified=False, distributions=[], unlocked_distributions=[],
                  expected_distribution_count=0, verified_distribution_count=0,
                  hashed_file_count=0, hashed_bytes=0, unhashed_file_count=0)
    observations = {}
    budget = {"bytes_read": 0}
    visited = 0
    try:
        lock_raw = _read_bounded(lock_path)
        packages = parse_hashed_requirements(lock_raw.decode("utf-8"))
        if len(packages) > MAX_DISTRIBUTIONS:
            raise AuditFailure("distribution_count_limit")
        report.update(lock_sha256=hashlib.sha256(lock_raw).hexdigest(), expected_distribution_count=len(packages))
        selected, extras = _discover({p["name"] for p in packages}, prefix, deadline)
        report["unlocked_distributions"] = extras
        for expected in packages:
            _deadline(deadline)
            package = {"name": expected["name"], "expected_version": expected["version"], "passed": False,
                       "hashed_file_count": 0, "hashed_bytes": 0, "unhashed_file_count": 0,
                       "unhashed_paths_sample": [], "blockers": []}
            report["distributions"].append(package)
            try:
                candidates = selected[expected["name"]]
                if len(candidates) != 1:
                    raise AuditFailure("distribution_missing" if not candidates else "duplicate_installed_distribution")
                installed = _load_distribution(candidates[0], expected["name"], prefix, deadline, observations, budget)
                package.update({k: installed[k] for k in ("version", "metadata_path", "metadata_sha256", "record_sha256")})
                package["recorded_file_count"] = len(installed["entries"])
                package["recorded_hashed_file_count"] = sum(entry["algorithm"] is not None for entry in installed["entries"])
                if installed["version"] != expected["version"]:
                    raise AuditFailure("installed_version_mismatch")
                digest = hashlib.sha256()
                for entry in installed["entries"]:
                    _deadline(deadline)
                    visited += 1
                    if visited > MAX_FILES:
                        raise AuditFailure("file_count_limit")
                    try:
                        if entry["algorithm"] is None:
                            before = _observe(entry["path"], prefix)
                            if entry["size"] is not None and before[2][3] != entry["size"]:
                                raise AuditFailure("size_mismatch")
                            if entry["path"] in observations and observations[entry["path"]] != before:
                                raise AuditFailure("file_changed_during_audit")
                            observations[entry["path"]] = before
                            package["unhashed_file_count"] += 1
                            report["unhashed_file_count"] += 1
                            if len(package["unhashed_paths_sample"]) < 32:
                                package["unhashed_paths_sample"].append(entry["record_path"])
                            continue
                        observed, _ = _stream(entry["path"], prefix, deadline, algorithm=entry["algorithm"],
                                              expected_size=entry["size"], expected_digest=entry["digest"],
                                              observations=observations, budget=budget)
                        digest.update((entry["record_path"] + "\0" + entry["algorithm"] + "\0" + observed["digest"] + "\n").encode())
                        package["hashed_file_count"] += 1
                        package["hashed_bytes"] += observed["bytes"]
                        report["hashed_file_count"] += 1
                        report["hashed_bytes"] += observed["bytes"]
                    except (AuditFailure, OSError, RuntimeError) as exc:
                        code = _failure(exc)
                        package["blockers"].append({"path": entry["record_path"], "code": code})
                        if code in {"audit_deadline_exceeded", "file_count_limit", "hashed_byte_limit"} or len(package["blockers"]) >= 128:
                            raise AuditFailure(code)
                package["verified_entries_sha256"] = digest.hexdigest()
                package["passed"] = not package["blockers"]
                if package["passed"]:
                    report["verified_distribution_count"] += 1
                else:
                    report["blockers"].append({"name": expected["name"], "code": "record_file_mismatch"})
            except (AuditFailure, OSError, RuntimeError, ValueError, UnicodeError) as exc:
                code = _failure(exc)
                package["blockers"].append({"code": code})
                report["blockers"].append({"name": expected["name"], "code": code})
                if code in {"audit_deadline_exceeded", "file_count_limit", "hashed_byte_limit"}:
                    break
        _recheck(observations, prefix, deadline)
    except (AuditFailure, OSError, RuntimeError, ValueError, UnicodeError) as exc:
        report["blockers"].append({"code": _failure(exc)})
    passed = not report["blockers"] and report["verified_distribution_count"] == report["expected_distribution_count"] > 0
    report.update(passed=passed, status="record_consistent" if passed else "blocked",
                  record_consistency_verified=passed, bytes_read=budget["bytes_read"],
                  elapsed_s=time.monotonic() - started)
    return report


def _python_files(root, prefix, deadline):
    found = set()
    count = 0
    def on_error(error):
        raise error
    for parent, directories, files in os.walk(root, followlinks=False, onerror=on_error):
        _deadline(deadline)
        for name in directories:
            if (Path(parent) / name).is_symlink():
                raise AuditFailure("symlink_directory_not_supported")
        for name in files:
            count += 1
            if count > MAX_FILES:
                raise AuditFailure("file_count_limit")
            if name.endswith(".py"):
                path = Path(parent) / name
                _within(path.resolve(strict=True), prefix)
                found.add(path.relative_to(root).as_posix())
    return found


def audit_installed_engine_sources(manifest_path, inventory_path, *, timeout_s=300):
    """Compare installed SGLang Python source against one reviewed packaging policy.

    Only the pinned v0.5.23 commit permits kernels/aot omissions and generated
    _version.py. All other missing, extra, modified or unrecorded Python paths
    block this check. Generated bytes are hashed, not claimed to match Git.
    """
    deadline = _timeout(timeout_s)
    started = time.monotonic()
    prefix = Path(sys.prefix).resolve()
    report = _base_report("audit_installed_engine_sources", prefix)
    report.update(installed_python_source_matches_reference=False, all_upstream_python_files_installed=False,
                  installed_python_files=0, matched_source_files=0, matched_source_bytes=0,
                  generated_files=[], omitted_upstream_paths=[], unexpected_omissions=[],
                  extra_python_paths=[], unrecorded_python_paths=[], missing_installed_python_paths=[],
                  recorded_python_outside_package=[])
    observations = {}
    budget = {"bytes_read": 0}
    try:
        profile = _profile(manifest_path)
        inventory = load_inventory(inventory_path, profile, "engine")
        report.update(manifest_sha256=manifest_sha256(profile), inventory_sha256=inventory_sha256(inventory),
                      profile_id=profile["profile_id"],
                      repo=inventory["repo"], revision=inventory["revision"], upstream_python_files=len(inventory["files"]))
        identity = (profile["engine"]["repo"], profile["engine"]["version"], profile["engine"]["revision"])
        if identity != _PACKAGING_REFERENCE:
            raise AuditFailure("unsupported_source_packaging_reference")
        report["packaging_policy"] = {"reference": list(_PACKAGING_REFERENCE),
                                       "allowed_omission_prefixes": list(_OMITTED_PREFIXES),
                                       "allowed_generated_paths": sorted(_GENERATED)}
        selected, _ = _discover({"sglang"}, prefix, deadline)
        if len(selected["sglang"]) != 1:
            raise AuditFailure("distribution_missing" if not selected["sglang"] else "duplicate_installed_distribution")
        installed = _load_distribution(selected["sglang"][0], "sglang", prefix, deadline, observations, budget)
        if installed["version"] != profile["packages"]["sglang"]:
            raise AuditFailure("installed_version_mismatch")
        root = installed["base"] / "sglang"
        _within(root, prefix)
        if not root.is_dir() or root.is_symlink():
            raise AuditFailure("engine_package_directory_missing_or_linked")
        report.update(engine_package_path=str(root), record_sha256=installed["record_sha256"])
        recorded = {}
        for entry in installed["entries"]:
            if entry["path"].name.endswith(".py"):
                if entry["path"].is_relative_to(root):
                    recorded[entry["path"].relative_to(root).as_posix()] = entry
                else:
                    report["recorded_python_outside_package"].append(entry["record_path"])
        if report["recorded_python_outside_package"]:
            report["blockers"].append({"code": "engine_record_python_outside_package"})
        if not recorded:
            raise AuditFailure("engine_record_has_no_python_files")
        actual = _python_files(root, prefix, deadline)
        expected = {item["path"]: item for item in inventory["files"]}
        report["installed_python_files"] = len(actual)
        report["unrecorded_python_paths"] = sorted(actual - recorded.keys())
        report["missing_installed_python_paths"] = sorted(recorded.keys() - actual)
        report["extra_python_paths"] = sorted(recorded.keys() - expected.keys() - _GENERATED)
        report["omitted_upstream_paths"] = sorted(expected.keys() - recorded.keys())
        report["unexpected_omissions"] = [path for path in report["omitted_upstream_paths"] if not path.startswith(_OMITTED_PREFIXES)]
        if report["unrecorded_python_paths"]:
            report["blockers"].append({"code": "unrecorded_installed_python_files"})
        if report["extra_python_paths"]:
            report["blockers"].append({"code": "installed_python_not_in_reference"})
        if report["unexpected_omissions"]:
            report["blockers"].append({"code": "unexpected_upstream_python_omissions"})
        for relative, entry in sorted(recorded.items()):
            _deadline(deadline)
            try:
                # Bind every installed source to its local RECORD as well as Git.
                observed, _ = _stream(entry["path"], prefix, deadline, algorithm=entry["algorithm"],
                                      expected_size=entry["size"], expected_digest=entry["digest"],
                                      observations=observations, budget=budget)
                if relative in expected:
                    source = expected[relative]
                    _stream(entry["path"], prefix, deadline, algorithm="sha1", git_blob=True,
                            expected_size=source["size"], expected_digest=source["digest"]["value"],
                            observations=observations, budget=budget)
                    report["matched_source_files"] += 1
                    report["matched_source_bytes"] += source["size"]
                elif relative in _GENERATED:
                    actual_hash, _ = _stream(entry["path"], prefix, deadline, observations=observations, budget=budget)
                    report["generated_files"].append({"path": relative, "bytes": observed["bytes"],
                                                      "sha256": actual_hash["digest"], "git_source_verified": False})
            except (AuditFailure, OSError, RuntimeError) as exc:
                report["blockers"].append({"path": relative, "code": _failure(exc)})
                if _failure(exc) in {"audit_deadline_exceeded", "hashed_byte_limit"} or len(report["blockers"]) >= 128:
                    break
        _recheck(observations, prefix, deadline)
        if _python_files(root, prefix, deadline) != actual:
            raise AuditFailure("python_file_set_changed_during_audit")
    except (AuditFailure, OSError, RuntimeError, ValueError, UnicodeError) as exc:
        report["blockers"].append({"code": _failure(exc)})
    upstream_total = report.get("upstream_python_files", 0)
    installed_total = report["installed_python_files"]
    report["git_source_coverage"] = {"matched": report["matched_source_files"], "total": upstream_total,
                                      "fraction": report["matched_source_files"] / upstream_total if upstream_total else 0.0}
    report["installed_python_coverage"] = {"git_matched": report["matched_source_files"],
                                           "generated_record_checked": len(report["generated_files"]), "total": installed_total,
                                           "fraction": (report["matched_source_files"] + len(report["generated_files"])) / installed_total
                                           if installed_total else 0.0}
    passed = (not report["blockers"] and report["matched_source_files"] > 0
              and report["matched_source_files"] + len(report["generated_files"]) == report["installed_python_files"])
    report.update(passed=passed, status="installed_python_matches" if passed else "blocked",
                  installed_python_source_matches_reference=passed,
                  all_upstream_python_files_installed=passed and not report["omitted_upstream_paths"],
                  bytes_read=budget["bytes_read"], elapsed_s=time.monotonic() - started)
    return report


def audit_installed_environment(manifest_path, lock_path, engine_inventory_path, *, timeout_s=600):
    """Combine independent local RECORD and pinned Python-source observations.

    The shared timeout bounds this process's work, but cannot interrupt a
    stalled filesystem syscall. Call this with the installed environment's
    interpreter; no interpreter switch, engine import or network request occurs.
    Input fingerprints bind the two reports, not their independent provenance.
    """
    deadline = _timeout(timeout_s)
    started = time.monotonic()
    prefix = Path(sys.prefix).resolve()
    report = _base_report("audit_installed_environment", prefix)
    report.update(record_consistency_verified=False, installed_python_source_matches_reference=False,
                  record_audit=None, engine_source_audit=None)
    try:
        profile = _profile(manifest_path)
        lock_raw = _read_bounded(lock_path)
        lock_binding = validate_resolved_lock(profile, lock_raw.decode("utf-8"))
        inventory = load_inventory(engine_inventory_path, profile, "engine")
        report.update(profile_id=profile["profile_id"], manifest_sha256=manifest_sha256(profile),
                      lock_sha256=hashlib.sha256(lock_raw).hexdigest(), inventory_sha256=inventory_sha256(inventory))
        if not lock_binding["exact_profile_versions_match"]:
            report["profile_version_mismatches"] = lock_binding["profile_version_mismatches"]
            raise AuditFailure("lock_profile_version_mismatch")
        _deadline(deadline)
        records = audit_installed_records(lock_path, timeout_s=deadline - time.monotonic())
        report["record_audit"] = records
        _deadline(deadline)
        source = audit_installed_engine_sources(manifest_path, engine_inventory_path,
                                                 timeout_s=deadline - time.monotonic())
        report["engine_source_audit"] = source
        for label, result in (("record_audit", records), ("engine_source_audit", source)):
            if not result["passed"]:
                report["blockers"].append({"code": label + "_failed"})
            if result["prefix"] != report["prefix"] or result["interpreter"] != report["interpreter"]:
                report["blockers"].append({"code": "interpreter_changed_during_audit"})
        if (records.get("lock_sha256") != report["lock_sha256"]
                or source.get("manifest_sha256") != report["manifest_sha256"]
                or source.get("inventory_sha256") != report["inventory_sha256"]):
            raise AuditFailure("audit_input_changed")
        # Re-read the bounded inputs so an input replacement after one child
        # report cannot silently bind that observation to a different file.
        if (hashlib.sha256(_read_bounded(lock_path)).hexdigest() != report["lock_sha256"]
                or manifest_sha256(_profile(manifest_path)) != report["manifest_sha256"]
                or inventory_sha256(load_inventory(engine_inventory_path, profile, "engine")) != report["inventory_sha256"]):
            raise AuditFailure("audit_input_changed")
        _deadline(deadline)
        report["record_consistency_verified"] = records["record_consistency_verified"]
        report["installed_python_source_matches_reference"] = source["installed_python_source_matches_reference"]
    except (AuditFailure, OSError, RuntimeError, ValueError, UnicodeError) as exc:
        report["blockers"].append({"code": _failure(exc)})
    passed = (not report["blockers"] and report["record_consistency_verified"]
              and report["installed_python_source_matches_reference"])
    report.update(passed=passed, status="installed_files_verified" if passed else "blocked",
                  elapsed_s=time.monotonic() - started)
    return report
