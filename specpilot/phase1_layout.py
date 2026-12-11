"""One version-bound layout correction for an observed upstream wheel collision.

The two original build_backend.py files have different contents. Keep both
payloads and both installed RECORDs unchanged in separate site directories;
never make a mismatching RECORD agree by rewriting its expected digest.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from email.parser import BytesParser
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import stat
import sys
import tempfile
import threading
import time

from .phase1_dependencies import _read_bounded, parse_hashed_requirements
from .phase1_wheels import (
    AuditFailure, MAX_FILES, _canonical, _deadline, _failure, _load_distribution,
    _parse_record, _recheck, _stream, _timeout,
)


POLICY = {
    "flashinfer-python": {
        "version": "0.7.2", "dist_info": "flashinfer_python-0.7.2.dist-info",
        "wheel_sha256": "770550a0aa92b2f10e6c9a1f048dd43713f0f3bb6a12710186fcf8e4e9c99bd8",
        "backend_sha256": "54a69428da79de604d4b7d21d96cfa7574ca37c48191bcd391669af5cb28b20d",
        "backend_bytes": 48458,
        "metadata_sha256": "2082d202efd8d6aeb41ff019e7dbdd3e7cb027954b52793a97c52cf984fcacd1",
    },
    "torch-c-dlpack-ext": {
        "version": "0.1.5", "dist_info": "torch_c_dlpack_ext-0.1.5.dist-info",
        "wheel_sha256": "e6f9da4bb9af70e27facc777458be62e10dbbbddda7672d16138db0553c5a524",
        "backend_sha256": "59480145c7bb8be2bb86d4dda092763953d22d550056ff03bfe704b5af204f89",
        "backend_bytes": 3802,
        "metadata_sha256": "7b320b8b0f9a541a2a6b20aa73088a0ec667515399a3b2725e26c4ca1eacb18d",
    },
}
# Canonical path/algorithm/hex-digest/size list for all 20 hashed members of
# the locked CPython 3.12 Linux wheel, independently checked from its archive.
PAYLOAD_MANIFEST_SHA256 = "7417fd3fbc239092c1ebe5b86ca48e82e0247af3d29f9955380750834a0795ab"
PAYLOAD_FILES = 20
PAYLOAD_BYTES = 2208242
SIDE_NAME = "specpilot-torch-c-dlpack-site"
PTH_NAME = "specpilot_torch_c_dlpack.pth"
_PACKAGE = "torch_c_dlpack_ext"
_GENERATED_METADATA = frozenset({"INSTALLER", "REQUESTED", "direct_url.json", "uv_cache.json"})
_MAX_CACHE_DIRECTORIES = 4096


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _plain_directory(path, root):
    if not path.is_relative_to(root) or path.resolve() != path or not path.is_dir() or path.is_symlink():
        raise AuditFailure("layout_directory_not_plain_or_within_root")


def _regular(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise AuditFailure("layout_non_regular_or_linked_file")


def _read(path, root, deadline, observations, budget):
    _regular(path)
    return _stream(path, root, deadline, collect=True, observations=observations, budget=budget)


def _target_supported():
    return (sys.platform.startswith("linux") and sys.version_info[:2] == (3, 12)
            and platform.machine().lower() in {"x86_64", "amd64"} and sys.prefix != sys.base_prefix)


def _metadata_graph(roots, expected, prefix, deadline, observations, budget):
    values = []
    locations = {}
    for dist in importlib.metadata.distributions(path=[str(root) for root in roots]):
        _deadline(deadline)
        directory = getattr(dist, "_path", None)
        if not isinstance(directory, Path) or directory.parent not in roots or not directory.name.endswith(".dist-info"):
            raise AuditFailure("layout_unsupported_distribution_metadata")
        _plain_directory(directory, prefix)
        observed, data = _read(directory / "METADATA", prefix, deadline, observations, budget)
        meta = BytesParser().parsebytes(data, headersonly=True)
        if len(meta.get_all("Name", [])) != 1 or len(meta.get_all("Version", [])) != 1:
            raise AuditFailure("layout_invalid_distribution_identity")
        name, version = _canonical(meta["Name"]), meta["Version"]
        if name in locations or len(locations) >= 4096:
            raise AuditFailure("layout_duplicate_or_excessive_distributions")
        if expected.get(name) != version:
            raise AuditFailure("layout_distribution_set_differs_from_lock")
        locations[name] = directory
        values.append({"name": name, "version": version, "metadata_sha256": observed["digest"],
                       "requires_dist": sorted(meta.get_all("Requires-Dist", []))})
    if set(locations) != set(expected):
        raise AuditFailure("layout_distribution_set_differs_from_lock")
    values.sort(key=lambda item: item["name"])
    return {"sha256": _digest(values), "distributions": values}, locations


def _conflict_owners(locations, main, prefix, deadline, observations, budget):
    owners = []
    count = 0
    for name, directory in sorted(locations.items()):
        _, data = _read(directory / "RECORD", prefix, deadline, observations, budget)
        entries = _parse_record(data, directory.parent, directory / "RECORD", prefix, deadline)
        count += len(entries)
        if count > MAX_FILES:
            raise AuditFailure("layout_record_count_limit")
        for entry in entries:
            if entry["path"] == main / "build_backend.py":
                owners.append({"name": name, "algorithm": entry["algorithm"],
                               "digest": entry["digest"], "bytes": entry["size"]})
    expected = [{"name": name, "algorithm": "sha256", "digest": item["backend_sha256"],
                 "bytes": item["backend_bytes"]} for name, item in sorted(POLICY.items())]
    if owners != expected:
        raise AuditFailure("layout_unreviewed_path_ownership")
    return owners


def _small_payload(installed):
    core = []
    extras = []
    own_metadata = installed["metadata_path"]
    for entry in installed["entries"]:
        path = entry["path"]
        if path == Path(own_metadata) / "RECORD":
            continue
        if path.parent == Path(own_metadata) and path.name in _GENERATED_METADATA:
            if entry["algorithm"] is None:
                raise AuditFailure("layout_unhashed_installer_metadata")
            extras.append(entry["record_path"])
            continue
        core.append({"path": entry["record_path"], "algorithm": entry["algorithm"],
                     "digest": entry["digest"], "size": entry["size"]})
    core.sort(key=lambda item: item["path"])
    if (_digest(core) != PAYLOAD_MANIFEST_SHA256 or len(core) != PAYLOAD_FILES
            or sum(item["size"] or 0 for item in core) != PAYLOAD_BYTES):
        raise AuditFailure("layout_original_wheel_payload_manifest_differs")
    return {"sha256": _digest(core), "files": len(core), "bytes": sum(item["size"] for item in core),
            "installer_generated_metadata": sorted(extras)}


def _verify_small_tree(base, entries, prefix, deadline, observations, budget, *, skip_backend=False):
    declared = {entry["record_path"] for entry in entries}
    directories = {_PACKAGE, POLICY["torch-c-dlpack-ext"]["dist_info"]}
    for name in declared:
        directories.update(parent.as_posix() for parent in Path(name).parents if parent.as_posix() != ".")
    seen = set()
    count = 0
    for root_name in (_PACKAGE, POLICY["torch-c-dlpack-ext"]["dist_info"]):
        root = base / root_name
        _plain_directory(root, prefix)
        for parent, child_dirs, child_files in os.walk(root, followlinks=False):
            _deadline(deadline)
            count += len(child_dirs) + len(child_files)
            if count > 1000:
                raise AuditFailure("layout_small_tree_count_limit")
            for name in child_dirs:
                path = Path(parent) / name
                if path.relative_to(base).as_posix() not in directories or path.is_symlink():
                    raise AuditFailure("layout_unknown_or_linked_directory")
            for name in child_files:
                path = Path(parent) / name
                _regular(path)
                relative = path.relative_to(base).as_posix()
                if relative not in declared:
                    raise AuditFailure("layout_unrecorded_payload_file")
                seen.add(relative)
    expected_tree = declared - {"build_backend.py"}
    if seen != expected_tree:
        raise AuditFailure("layout_missing_payload_file")
    for entry in entries:
        _deadline(deadline)
        if entry["record_path"] == "build_backend.py" and skip_backend:
            continue
        target = base / entry["record_path"]
        _regular(target)
        _stream(target, prefix, deadline, algorithm=entry["algorithm"] or "sha256",
                expected_digest=entry["digest"], expected_size=entry["size"], observations=observations, budget=budget)


def _cache_donor(cache, name, deadline, observations, budget):
    archive = cache / "archive-v0"
    _plain_directory(archive, cache)
    policy = POLICY[name]
    candidates = []
    for index, child in enumerate(sorted(archive.iterdir())):
        _deadline(deadline)
        if index >= _MAX_CACHE_DIRECTORIES:
            raise AuditFailure("layout_cache_count_limit")
        if child.is_symlink() or not child.is_dir():
            raise AuditFailure("layout_unexpected_cache_archive_entry")
        path = child / "build_backend.py"
        if not path.exists():
            continue
        _regular(path)
        if path.stat().st_size != policy["backend_bytes"]:
            continue
        result, data = _read(path, cache, deadline, observations, budget)
        if result["digest"] != policy["backend_sha256"]:
            continue
        metadata = child / policy["dist_info"] / "METADATA"
        meta, _ = _read(metadata, cache, deadline, observations, budget)
        if meta["digest"] != policy["metadata_sha256"]:
            raise AuditFailure("layout_cache_donor_metadata_differs")
        candidates.append(({"distribution": name, "path": str(path), "sha256": result["digest"],
                            "bytes": result["bytes"], "metadata_sha256": meta["digest"]}, data))
    if len(candidates) != 1:
        raise AuditFailure("layout_cache_donor_missing_or_ambiguous")
    return candidates[0]


def _atomic_new_file(path, data):
    """Write a new inode, then publish it atomically; never edit a cache hardlink."""
    descriptor, temporary = tempfile.mkstemp(prefix=".specpilot-layout-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists() or path.is_symlink():
            raise AuditFailure("layout_destination_appeared")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def _signals():
    state = {"signal": None, "defer": False}
    previous = {}
    def interrupt(signum, _frame):
        if state["signal"] is None:
            state["signal"] = signum
            if not state["defer"]:
                raise KeyboardInterrupt
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, interrupt)
    try:
        yield state
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


@contextmanager
def _mutation(interrupts):
    """Delay handled termination only until the filesystem journal is current."""
    previous = interrupts["defer"]
    interrupts["defer"] = True
    try:
        yield
    finally:
        interrupts["defer"] = previous
    if interrupts["signal"] is not None and not previous:
        raise KeyboardInterrupt


def isolate_known_package_conflict(lock_path, cache_root, *, timeout_s=120):
    """Preserve both pinned wheel payloads in a fresh, explicit site layout.

    Call in the installed target interpreter after the flat hash-locked install
    and dependency check. Only this known collision is accepted. The caller must
    then run a dependency checker that sees the approved extra site directory,
    the full RECORD audit, and runtime probes in new target-interpreter processes.
    """
    if type(timeout_s) not in (int, float) or not 0 < timeout_s <= 600:
        raise ValueError("timeout_s must be positive and at most 600 seconds")
    deadline = _timeout(timeout_s)
    started = time.monotonic()
    prefix = Path(sys.prefix).resolve()
    report = {"schema_version": 1, "operation": "phase1_known_package_layout", "passed": False,
              "status": "blocked", "blockers": [], "prefix": str(prefix),
              "interpreter": str(Path(sys.executable).absolute()), "extra_site_packages": [],
              "moves": [], "copies": [], "cache_donors": [], "rollback": None,
              "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "deployment_ready": False, "gpu_execution_verified": False,
              "model_execution_verified": False, "performance_claims_allowed": False,
              "source_independently_attested": False, "full_wheel_archive_verified": False,
              "network_used": False, "record_rewritten": False,
              "limits": {"timeout_s": timeout_s, "cache_directories": _MAX_CACHE_DIRECTORIES,
                         "original_payload_files": PAYLOAD_FILES, "original_payload_bytes": PAYLOAD_BYTES},
              "scope": "version-bound physical layout correction; original wheel payload and installed RECORD bytes retained"}
    observations, cache_observations = {}, {}
    budget = {"bytes_read": 0}
    moved = []
    stage = side = main = pth = None
    published = pth_written = restored_main = False
    winner = None
    with _signals() as interrupts:
        try:
            if not _target_supported():
                raise AuditFailure("layout_target_not_supported")
            lock_raw = _read_bounded(lock_path)
            locked = parse_hashed_requirements(lock_raw.decode("utf-8"))
            packages = {item["name"]: item for item in locked}
            report["lock_sha256"] = hashlib.sha256(lock_raw).hexdigest()
            for name, policy in POLICY.items():
                if (name not in packages or packages[name]["version"] != policy["version"]
                        or policy["wheel_sha256"] not in packages[name]["distribution_sha256"]):
                    raise AuditFailure("layout_lock_not_supported")
            expected = {name: item["version"] for name, item in packages.items()}
            main = prefix / "lib/python3.12/site-packages"
            _plain_directory(main, prefix)
            side = main.parent / SIDE_NAME
            pth = main / PTH_NAME
            if any(c in str(side) for c in "\r\n\0"):
                raise AuditFailure("layout_unsafe_pth_path")
            if side.exists() or side.is_symlink() or pth.exists() or pth.is_symlink():
                raise AuditFailure("layout_destination_already_exists")
            cache = Path(cache_root).absolute()
            if cache != prefix.parent / "cache":
                raise AuditFailure("layout_cache_not_private_sibling")
            _plain_directory(cache, prefix.parent)
            if cache.stat().st_uid != os.geteuid():
                raise AuditFailure("layout_cache_owner_differs")
            before, locations = _metadata_graph([main], expected, prefix, deadline, observations, budget)
            report.update(main_site_packages=str(main), layout_path=str(side), metadata_graph_before=before)
            report["original_conflict_owners"] = _conflict_owners(locations, main, prefix, deadline, observations, budget)
            for name, policy in POLICY.items():
                if locations[name].name != policy["dist_info"]:
                    raise AuditFailure("layout_metadata_directory_differs")
                row = next(item for item in before["distributions"] if item["name"] == name)
                if row["metadata_sha256"] != policy["metadata_sha256"]:
                    raise AuditFailure("layout_metadata_bytes_differ")
            small = _load_distribution(locations["torch-c-dlpack-ext"], "torch-c-dlpack-ext",
                                       prefix, deadline, observations, budget)
            report["original_payload_manifest"] = _small_payload(small)
            original_record = locations["torch-c-dlpack-ext"] / "RECORD"
            report["record_sha256_before"] = small["record_sha256"]
            report["record_path_before"] = str(original_record)
            backend = main / "build_backend.py"
            backend_result, _ = _read(backend, prefix, deadline, observations, budget)
            winner = next((name for name, policy in POLICY.items()
                           if backend_result["digest"] == policy["backend_sha256"]
                           and backend_result["bytes"] == policy["backend_bytes"]), None)
            if winner is None:
                raise AuditFailure("layout_unknown_conflicting_bytes")
            report["observed_flat_winner"] = winner
            _verify_small_tree(main, small["entries"], prefix, deadline, observations, budget, skip_backend=True)
            donor_name = "flashinfer-python" if winner == "torch-c-dlpack-ext" else "torch-c-dlpack-ext"
            donor, donor_bytes = _cache_donor(cache, donor_name, deadline, cache_observations, budget)
            report["cache_donors"].append(donor)
            _recheck(observations, prefix, deadline)
            _recheck(cache_observations, cache, deadline)
            if hashlib.sha256(_read_bounded(lock_path)).hexdigest() != report["lock_sha256"]:
                raise AuditFailure("layout_lock_changed")
            with _mutation(interrupts):
                stage = Path(tempfile.mkdtemp(prefix=".specpilot-dlpack-stage-", dir=main.parent))
            for name in (_PACKAGE, POLICY["torch-c-dlpack-ext"]["dist_info"]):
                source, target = main / name, stage / name
                _deadline(deadline)
                with _mutation(interrupts):
                    os.rename(source, target)
                    moved.append(name)
                report["moves"].append({"source": str(source), "destination": str(side / name)})
            if winner == "torch-c-dlpack-ext":
                with _mutation(interrupts):
                    os.rename(backend, stage / "build_backend.py")
                    moved.append("build_backend.py")
                report["moves"].append({"source": str(backend), "destination": str(side / "build_backend.py")})
                with _mutation(interrupts):
                    _atomic_new_file(backend, donor_bytes)
                    restored_main = True
                report["copies"].append({"source": donor["path"], "destination": str(backend),
                                         "sha256": donor["sha256"], "bytes": donor["bytes"]})
            else:
                with _mutation(interrupts):
                    _atomic_new_file(stage / "build_backend.py", donor_bytes)
                report["copies"].append({"source": donor["path"], "destination": str(side / "build_backend.py"),
                                         "sha256": donor["sha256"], "bytes": donor["bytes"]})
            staged_observations = {}
            _verify_small_tree(stage, small["entries"], prefix, deadline, staged_observations, budget)
            _recheck(staged_observations, prefix, deadline)
            restored, _ = _stream(backend, prefix, deadline, expected_digest=POLICY["flashinfer-python"]["backend_sha256"],
                                  expected_size=POLICY["flashinfer-python"]["backend_bytes"], budget=budget)
            report["main_backend_after"] = {"sha256": restored["digest"], "bytes": restored["bytes"]}
            if side.exists() or side.is_symlink() or pth.exists() or pth.is_symlink():
                raise AuditFailure("layout_destination_appeared")
            with _mutation(interrupts):
                os.rename(stage, side)
                published = True
            pth_bytes = (str(side) + "\n").encode("utf-8")
            with _mutation(interrupts):
                _atomic_new_file(pth, pth_bytes)
                pth_written = True
            final_observations = {}
            final_record = side / POLICY["torch-c-dlpack-ext"]["dist_info"] / "RECORD"
            record_after, _ = _read(final_record, prefix, deadline, final_observations, budget)
            if record_after["digest"] != report["record_sha256_before"]:
                raise AuditFailure("layout_record_changed")
            _verify_small_tree(side, small["entries"], prefix, deadline, final_observations, budget)
            after, _ = _metadata_graph([main, side], expected, prefix, deadline, final_observations, budget)
            if after != before:
                raise AuditFailure("layout_metadata_graph_changed")
            checked_pth, content = _read(pth, prefix, deadline, final_observations, budget)
            if content != pth_bytes:
                raise AuditFailure("layout_pth_changed")
            _regular(backend)
            _stream(backend, prefix, deadline, expected_digest=POLICY["flashinfer-python"]["backend_sha256"],
                    expected_size=POLICY["flashinfer-python"]["backend_bytes"],
                    observations=final_observations, budget=budget)
            _recheck(final_observations, prefix, deadline)
            _recheck(cache_observations, cache, deadline)
            if hashlib.sha256(_read_bounded(lock_path)).hexdigest() != report["lock_sha256"]:
                raise AuditFailure("layout_lock_changed")
            report.update(metadata_graph_after=after, metadata_graph_unchanged=True,
                          record_sha256_after=record_after["digest"], record_path_after=str(final_record),
                          record_bytes_preserved=True, extra_site_packages=[str(side)],
                          pth={"path": str(pth), "sha256": checked_pth["digest"], "bytes": checked_pth["bytes"]},
                          passed=True, status="isolated")
        except (AuditFailure, OSError, RuntimeError, ValueError, UnicodeError, KeyboardInterrupt) as exc:
            report.update(passed=False, status="blocked", extra_site_packages=[])
            report["blockers"].append({"code": "layout_interrupted" if isinstance(exc, KeyboardInterrupt) else _failure(exc)})
            interrupts["defer"] = True
            if stage is not None:
                rollback_errors = []
                active = side if published else stage
                rollback_deadline = time.monotonic() + 10
                try:
                    if pth_written:
                        _regular(pth)
                        expected_pth = (str(side) + "\n").encode()
                        _stream(pth, prefix, rollback_deadline, expected_size=len(expected_pth),
                                expected_digest=hashlib.sha256(expected_pth).hexdigest())
                        pth.unlink()
                    if restored_main:
                        main_backend = main / "build_backend.py"
                        _regular(main_backend)
                        _stream(main_backend, prefix, rollback_deadline,
                                expected_size=POLICY["flashinfer-python"]["backend_bytes"],
                                expected_digest=POLICY["flashinfer-python"]["backend_sha256"])
                        main_backend.unlink()
                    for name in reversed(moved):
                        destination = main / name
                        if destination.exists() or destination.is_symlink():
                            raise AuditFailure("layout_rollback_destination_occupied")
                        os.rename(active / name, destination)
                    if winner == "flashinfer-python" and (active / "build_backend.py").exists():
                        (active / "build_backend.py").unlink()
                    active.rmdir()
                except (OSError, AuditFailure) as rollback_exc:
                    rollback_errors.append(_failure(rollback_exc))
                report["rollback"] = {"attempted": True, "completed": not rollback_errors, "errors": rollback_errors}
                if rollback_errors:
                    report["status"] = "rollback_incomplete"
            if interrupts["signal"] is not None:
                report["interrupted_signal"] = interrupts["signal"]
        finally:
            report["bytes_read"] = budget["bytes_read"]
            report["elapsed_s"] = time.monotonic() - started
            report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    return report
