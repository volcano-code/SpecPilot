"""Install a frozen wheel lock in a new, bounded and retained environment.

The evidence is an observed installer execution, dependency-metadata check and
version comparison. It is not independent attestation, native-library loading,
source-integrity verification, or model/GPU execution evidence.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time

from .compatibility import load_compatibility_manifest, manifest_sha256
from .io import write_json
from .phase1_dependencies import (
    DEFAULT_INDEX, TARGET_PLATFORM, _read_bounded, _sanitize_log,
)
from .phase1_process import process_support, start_owned_process, stop_owned_process
from .rounds import strict_json_loads


GIB = 1024 ** 3
DEFAULT_MIN_FREE_BYTES = 2 * GIB
DEFAULT_MIN_START_FREE_BYTES = 10 * GIB
DEFAULT_MAX_STORAGE_BYTES = 16 * GIB
MAX_SINGLE_FILE_BYTES = 4 * GIB
MAX_LOG_BYTES = 2 * 1024 * 1024
MAX_DIRECTORY_ENTRIES = 1_000_000
CHECKER_PIP_VERSION = "26.2.2"
LAYOUT_TIMEOUT_S = 120.0
_LAYOUT_SITE_NAME = "specpilot-torch-c-dlpack-site"
_ROOT = Path(__file__).resolve().parents[1]
_EXEC_LIMITED = (
    "import os,resource,sys; "
    "limit=int(sys.argv[1]); old=resource.getrlimit(resource.RLIMIT_FSIZE)[1]; "
    "limit=limit if old==resource.RLIM_INFINITY else min(limit,old); "
    "resource.setrlimit(resource.RLIMIT_FSIZE,(limit,limit)); "
    "os.execv(sys.argv[2],sys.argv[2:])"
)
# -I removes ambient import paths. Only this checkout is added to load our
# stdlib-only inspector; the engine and its native dependencies are not imported.
_INSPECT = """
import importlib.metadata,json,site,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from specpilot.phase1_dependencies import inspect_locked_environment
from specpilot.phase1_install import _approved_layout_sites
from specpilot.io import write_json
main_sites=list(dict.fromkeys(site.getsitepackages()))
extra_sites=[]
if len(sys.argv)>6:
    extra_sites=_approved_layout_sites(sys.argv[6],Path(sys.prefix).resolve(),main_sites,
                                       sys.argv[2],sys.argv[7],sys.path)
search_paths=main_sites+extra_sites
result=inspect_locked_environment(sys.argv[2],sys.argv[3],sys.argv[4])
result['runtime']={
    'executable':sys.executable,'prefix':sys.prefix,'base_prefix':sys.base_prefix,
    'user_site_enabled':site.ENABLE_USER_SITE,
    'site_packages':main_sites,'approved_extra_site_packages':extra_sites,
    'metadata_search_paths':search_paths,
    'layout_receipt_sha256':sys.argv[7] if len(sys.argv)>6 else None,
    'distributions':[{'name':d.metadata.get('Name'),'version':d.version}
                     for d in importlib.metadata.distributions(path=search_paths)],
}
if len(sys.argv)>6:
    _approved_layout_sites(sys.argv[6],Path(sys.prefix).resolve(),main_sites,
                           sys.argv[2],sys.argv[7],sys.path)
write_json(sys.argv[5],result)
print(json.dumps({'operation':result['operation'],
                  'lock_consistency_verified':result['lock_consistency_verified'],
                  'installed_environment_verified':result['installed_environment_verified']}))
"""
_LAYOUT = """
import json,sys
sys.path.insert(0,sys.argv[1])
from specpilot.phase1_layout import isolate_known_package_conflict
from specpilot.io import write_json
result=isolate_known_package_conflict(sys.argv[2],sys.argv[3],timeout_s=float(sys.argv[5]))
write_json(sys.argv[4],result)
print(json.dumps({'operation':result.get('operation'),'passed':result.get('passed'),
                  'status':result.get('status'),'blockers':result.get('blockers')}))
raise SystemExit(0 if result.get('passed') is True else 1)
"""


def _approved_layout_sites(layout_path: str, prefix: Path, main_sites: list[str],
                           lock_path: str, expected_sha256: str,
                           runtime_paths: list[str] | None = None) -> list[str]:
    """Validate the one reviewed additional site against its immutable receipt.

    A path-only .pth extends sys.path, not site.getsitepackages(). Only this
    receipt's fixed in-prefix sibling is added to metadata discovery; the
    repository checkout, user site and arbitrary sys.path entries are excluded.
    """
    raw = _read_bounded(layout_path)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Layout receipt changed after its supervised operation")
    receipt = strict_json_loads(raw.decode("utf-8"))
    if (not isinstance(receipt, dict) or type(receipt.get("schema_version")) is not int
            or receipt["schema_version"] != 1
            or receipt.get("operation") != "phase1_known_package_layout"
            or receipt.get("passed") is not True
            or receipt.get("blockers") != []
            or receipt.get("prefix") != str(prefix)
            or receipt.get("lock_sha256") != hashlib.sha256(_read_bounded(lock_path)).hexdigest()):
        raise ValueError("Layout receipt does not bind this environment and lock")
    mains = {Path(value).absolute() for value in main_sites}
    declared_main = receipt.get("main_site_packages")
    if not isinstance(declared_main, str) or not Path(declared_main).is_absolute():
        raise ValueError("Layout receipt does not declare its main site directory")
    main = Path(declared_main)
    if (main not in mains or main.name != "site-packages" or not main.is_relative_to(prefix)
            or main.is_symlink() or not main.is_dir() or main.resolve() != main):
        raise ValueError("Layout main site is outside the selected environment")
    extras = receipt.get("extra_site_packages")
    side = main.parent / _LAYOUT_SITE_NAME
    if (extras != [str(side)] or side.is_symlink() or not side.is_dir()
            or side.resolve() != side or not side.is_relative_to(prefix)):
        raise ValueError("Layout extra site is not the approved in-prefix sibling")
    pth = receipt.get("pth")
    if not isinstance(pth, dict) or not isinstance(pth.get("path"), str):
        raise ValueError("Layout receipt has no path-only .pth evidence")
    pth_path = Path(pth["path"])
    if (not pth_path.is_absolute() or pth_path.parent != main or pth_path.suffix != ".pth"
            or pth_path.is_symlink() or pth_path.resolve() != pth_path):
        raise ValueError("Layout .pth must be a regular file in the main site directory")
    pth_bytes = _read_bounded(pth_path)
    if (pth_bytes != (str(side) + "\n").encode("utf-8")
            or type(pth.get("bytes")) is not int or pth["bytes"] != len(pth_bytes)
            or pth.get("sha256") != hashlib.sha256(pth_bytes).hexdigest()):
        raise ValueError("Layout .pth differs from its declared path-only content")
    if runtime_paths is not None and str(side) not in runtime_paths:
        raise ValueError("Approved layout site is absent from the target runtime path")
    return [str(side)]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _artifact(path: Path, root: Path) -> dict:
    data = _read_bounded(path)
    return {"path": path.relative_to(root).as_posix(), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def installer_environment(root: Path) -> dict:
    """Create private uv state; never inherit indexes, credentials or HOME."""
    environment = {key: value for key, value in os.environ.items()
                   if key in {"PATH", "LANG", "LC_ALL", "SYSTEMROOT", "WINDIR"}}
    for name in ("cache", "tmp", "credentials"):
        (root / name).mkdir(mode=0o700)
    descriptor = os.open(root / "empty.netrc", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    environment.update({
        "UV_CACHE_DIR": str(root / "cache"), "TMPDIR": str(root / "tmp"),
        "UV_CREDENTIALS_DIR": str(root / "credentials"),
        "NETRC": str(root / "empty.netrc"), "UV_PYTHON_DOWNLOADS": "never",
        "UV_KEYRING_PROVIDER": "disabled", "UV_HTTP_RETRIES": "0",
        "UV_HTTP_TIMEOUT": "30", "UV_CONCURRENT_DOWNLOADS": "4",
        "UV_CONCURRENT_INSTALLS": "2", "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
    })
    return environment


def storage_snapshot(root: Path, max_storage_bytes: int) -> dict:
    """Count allocated blocks once per inode, without following symlinks.

    uv's cache and the venv share hardlinks. Counting their logical sizes twice
    would reject an installation that actually fits. The independent filesystem
    free-space floor also detects writes by other tasks on the same filesystem.
    """
    root_device = root.stat().st_dev
    seen = set()
    pending = [root]
    allocated = 0
    entries = 0
    complete = True
    while pending:
        path = pending.pop()
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        entries += 1
        if entries > MAX_DIRECTORY_ENTRIES or info.st_dev != root_device:
            complete = False
            break
        identity = (info.st_dev, info.st_ino)
        if identity in seen:
            continue
        seen.add(identity)
        allocated += info.st_blocks * 512
        if allocated > max_storage_bytes:
            complete = False
            break
        if stat.S_ISDIR(info.st_mode):
            try:
                with os.scandir(path) as children:
                    pending.extend(Path(child.path) for child in children)
            except FileNotFoundError:
                continue
    usage = shutil.disk_usage(root)
    return {"filesystem_device": root_device, "free_bytes": usage.free,
            "filesystem_total_bytes": usage.total, "allocated_bytes": allocated,
            "unique_inodes": len(seen), "entries_observed": entries,
            "complete": complete, "method": "lstat_allocated_blocks_unique_device_inode"}


class _InstallInterrupted(KeyboardInterrupt):
    def __init__(self, signum):
        self.signum = signum


@contextmanager
def _installer_signals():
    state = {"defer": False, "signal": None}
    previous = {}

    def handler(signum, _frame):
        if state["signal"] is None:
            state["signal"] = signum
            if not state["defer"]:
                raise _InstallInterrupted(signum)

    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, handler)
    try:
        yield state
    finally:
        for signum, original in previous.items():
            signal.signal(signum, original)


def _budget_reason(snapshot: dict, min_free_bytes: int, max_storage_bytes: int) -> str | None:
    if snapshot["free_bytes"] < min_free_bytes:
        return "install_free_space_floor_reached"
    if snapshot["allocated_bytes"] > max_storage_bytes:
        return "install_storage_budget_exceeded"
    if not snapshot["complete"]:
        return "install_storage_scan_incomplete"
    return None


def _execute(command: list[str], environment: dict, root: Path, deadline: float,
             min_free_bytes: int, max_storage_bytes: int, interrupts: dict,
             log_path: Path, checkpoint) -> dict:
    """Supervise an owned process, including workers whose leader exits early."""
    process = None
    shutdown = None
    reason = None
    payload = bytearray()
    observed = 0
    storage = None
    minimum_free = None
    peak_allocated = 0
    started = time.monotonic()

    def save_log():
        text = _sanitize_log(payload.decode("utf-8", errors="replace"))
        text = text.encode("utf-8")[:MAX_LOG_BYTES].decode("utf-8", errors="ignore")
        log_path.write_text(text, encoding="utf-8")

    try:
        interrupts["defer"] = True
        try:
            process = start_owned_process(
                [sys.executable, "-I", "-B", "-c", _EXEC_LIMITED,
                 str(MAX_SINGLE_FILE_BYTES), *command],
                cwd=root, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                close_fds=True, bufsize=0)
        finally:
            interrupts["defer"] = False
        if interrupts["signal"] is not None:
            raise _InstallInterrupted(interrupts["signal"])
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            next_check = 0.0
            while selector.get_map() or process.poll() is None:
                now = time.monotonic()
                if now >= deadline:
                    reason = "install_timeout"
                    break
                if now >= next_check:
                    storage = storage_snapshot(root, max_storage_bytes)
                    minimum_free = storage["free_bytes"] if minimum_free is None else min(minimum_free, storage["free_bytes"])
                    peak_allocated = max(peak_allocated, storage["allocated_bytes"])
                    reason = _budget_reason(storage, min_free_bytes, max_storage_bytes)
                    save_log()
                    checkpoint(storage, observed)
                    if reason:
                        break
                    next_check = now + 1.0
                events = selector.select(min(0.1, max(0.0, deadline - time.monotonic())))
                for key, _ in events:
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    observed += len(chunk)
                    available = max(0, MAX_LOG_BYTES - len(payload))
                    payload.extend(chunk[:available])
                    if len(chunk) > available:
                        reason = "install_log_budget_exceeded"
                        break
                if reason:
                    break
    except KeyboardInterrupt:
        reason = "interrupted"
    except (OSError, ValueError, RuntimeError) as exc:
        reason = "install_launch_or_io_error:" + type(exc).__name__
    finally:
        interrupts["defer"] = True
        try:
            if process is not None:
                try:
                    shutdown = stop_owned_process(process, 0.2)
                except (OSError, ValueError, RuntimeError) as exc:
                    reason = "install_cleanup_error:" + type(exc).__name__
                finally:
                    if process.stdout is not None:
                        process.stdout.close()
            storage = storage_snapshot(root, max_storage_bytes)
            minimum_free = storage["free_bytes"] if minimum_free is None else min(minimum_free, storage["free_bytes"])
            peak_allocated = max(peak_allocated, storage["allocated_bytes"])
            reason = reason or _budget_reason(storage, min_free_bytes, max_storage_bytes)
            save_log()
            if interrupts["signal"] is not None:
                reason = "interrupted"
        finally:
            interrupts["defer"] = False
    return {"exit_code": process.returncode if process is not None else None,
            "reason": reason, "shutdown": shutdown, "signal": interrupts["signal"],
            "elapsed_s": time.monotonic() - started, "output_bytes_observed": observed,
            "minimum_free_bytes_observed": minimum_free,
            "peak_allocated_bytes_observed": peak_allocated, "storage_after": storage}


def build_install_command(uv: str, lock: str, python: str, python_version: str) -> list[str]:
    return [uv, "--no-config", "pip", "sync", lock, "--python", python,
            "--python-version", python_version, "--python-platform", TARGET_PLATFORM,
            "--require-hashes", "--only-binary", ":all:", "--no-sources",
            "--default-index", DEFAULT_INDEX, "--index-strategy", "first-index",
            "--keyring-provider", "disabled", "--link-mode", "hardlink", "--strict",
            "--no-managed-python", "--no-python-downloads", "--color", "never", "--no-progress"]


def _host_ready(inspection: dict) -> bool:
    checks = {item["name"]: item.get("passed") for item in inspection.get("checks", [])}
    return (inspection.get("lock_consistency_verified") is True
            and all(checks.get(name) is True for name in
                    ("current_python", "current_platform", "current_glibc")))


def _environment_ready(inspection: dict, env_path: Path, packages: list[dict]) -> bool:
    runtime = inspection.get("runtime", {})
    if (Path(runtime.get("prefix", "")).resolve() != env_path
            or runtime.get("prefix") == runtime.get("base_prefix")
            or runtime.get("user_site_enabled") is not False):
        return False
    installed = {}
    for item in runtime.get("distributions", []):
        name = item.get("name")
        if not isinstance(name, str) or not name:
            return False
        name = re.sub(r"[-_.]+", "-", name).lower()
        if name in installed:
            return False
        installed[name] = item.get("version")
    expected = {item["name"]: item["version"] for item in packages}
    return installed == expected


def install_locked_environment(manifest_path: str, lock_path: str, resolution_path: str,
                               output_dir: str, *, uv_executable: str = "uv",
                               python_executable: str = sys.executable,
                               checker_python_executable: str = sys.executable,
                               timeout_s: float = 1800,
                               min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
                               max_storage_bytes: int = DEFAULT_MAX_STORAGE_BYTES,
                               min_start_free_bytes: int = DEFAULT_MIN_START_FREE_BYTES) -> dict:
    """Install only into ``output_dir/env``; an existing output is never reused.

    ``min_start_free_bytes`` is an initial headroom gate, ``min_free_bytes`` a
    continuously observed filesystem reserve, and ``max_storage_bytes`` a
    separate budget for allocated blocks in this owned output. These checks are
    polling bounds, not an OS disk quota. The environment and failure evidence
    are retained for later audits. Engine wheels are downloaded, but no engine
    module is imported and no model weights are downloaded.
    """
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or not 0 < timeout_s <= 3600:
        raise ValueError("timeout_s must be finite, positive and at most 3600 seconds")
    for name, value in (("min_free_bytes", min_free_bytes), ("min_start_free_bytes", min_start_free_bytes),
                        ("max_storage_bytes", max_storage_bytes)):
        if type(value) is not int or value < (1 if name == "max_storage_bytes" else 0):
            raise ValueError(name + " must be an integer within its nonnegative byte budget")
    if min_start_free_bytes < min_free_bytes:
        raise ValueError("min_start_free_bytes must be at least min_free_bytes")
    target = Path(output_dir).expanduser().resolve()
    inputs = {"manifest": Path(manifest_path).expanduser().resolve(),
              "lock": Path(lock_path).expanduser().resolve(),
              "resolution": Path(resolution_path).expanduser().resolve()}
    if any(path.is_relative_to(target) for path in inputs.values()):
        raise ValueError("Output directory must not overlap an input file")
    target.mkdir(parents=True, exist_ok=False, mode=0o700)
    report_path = target / "install.json"
    env_path = target / "env"
    report = {
        "schema_version": 1, "operation": "phase1_locked_environment_installation",
        "status": "running", "passed": False, "ready": False,
        "started_at_utc": _now(), "finished_at_utc": None,
        "environment_path": str(env_path), "python_executable": str(env_path / "bin/python"),
        "scope": "observed wheel-only hash-locked installation, dependency metadata and exact versions",
        "limits": {"timeout_s": timeout_s, "min_free_bytes": min_free_bytes,
                   "min_start_free_bytes": min_start_free_bytes,
                   "max_storage_bytes": max_storage_bytes,
                   "individual_file_bytes": MAX_SINGLE_FILE_BYTES, "log_bytes_per_stage": MAX_LOG_BYTES},
        "lock_consistency_verified": False, "host_compatible": False,
        "environment_created": False, "installation_completed": False,
        "installed_environment_verified": False, "dependency_consistency_verified": False,
        "flat_dependency_consistency_verified": False, "layout_verified": False,
        "checker_version_verified": False,
        "exact_environment_verified": False, "packages_installed": False,
        "source_integrity_verified": False, "native_execution_verified": False,
        "model_execution_verified": False, "gpu_execution_verified": False,
        "performance_claims_allowed": False, "model_weights_downloaded": False,
        "installer_independently_attested": False, "resolver_evidence_authenticated": False,
        "stages": [], "blockers": [], "artifacts": {},
    }
    write_json(report_path, report)
    deadline = time.monotonic() + timeout_s
    with _installer_signals() as interrupts:
        try:
            initial = storage_snapshot(target, max_storage_bytes)
            report["storage_before"] = initial
            if initial["free_bytes"] < min_start_free_bytes:
                report["blockers"].append({"code": "install_initial_free_space_insufficient"})
                report["status"] = "blocked"
                return report
            reason = _budget_reason(initial, min_free_bytes, max_storage_bytes)
            if reason:
                report["blockers"].append({"code": reason})
                report["status"] = "blocked"
                return report
            if not process_support()["supported"]:
                report["blockers"].append({"code": "owned_process_supervision_unavailable"})
                report["status"] = "blocked"
                return report
            saved = target / "inputs"
            saved.mkdir(mode=0o700)
            names = {"manifest": "manifest.json", "lock": "requirements.lock", "resolution": "resolution.json"}
            for key, path in inputs.items():
                copied = saved / names[key]
                with copied.open("xb") as handle:
                    handle.write(_read_bounded(path))
                report["artifacts"][key] = _artifact(copied, target)
            profile = load_compatibility_manifest(str(saved / names["manifest"]))
            report["manifest_sha256"] = manifest_sha256(profile)
            report["profile_id"] = profile["profile_id"]
            resolution = strict_json_loads(_read_bounded(saved / names["resolution"]).decode("utf-8"))
            if not isinstance(resolution, dict):
                raise ValueError("Resolution evidence must be an object")
            environment = installer_environment(target)
            (target / "logs").mkdir(mode=0o700)
            resolved = {}
            for name, requested in (("uv", uv_executable), ("python", python_executable),
                                    ("checker_python", checker_python_executable)):
                found = shutil.which(os.path.expanduser(requested)) if isinstance(requested, str) else None
                if not found:
                    report["blockers"].append({"code": name + "_not_available"})
                    report["status"] = "blocked"
                    return report
                # Do not resolve the interpreter symlink: that would discard
                # a caller-selected virtual environment's Python identity.
                resolved[name] = str(Path(found).absolute())
            report["installer"] = {"name": "uv", "executable": resolved["uv"]}
            report["selected_python"] = resolved["python"]
            report["dependency_checker"] = {"name": "pip", "required_version": CHECKER_PIP_VERSION,
                                            "python_executable": resolved["checker_python"]}

            def stage(name, command, *, stage_timeout_s=None):
                entry = {"name": name, "status": "running", "command": command,
                         "started_at_utc": _now()}
                stage_deadline = deadline
                if stage_timeout_s is not None:
                    stage_deadline = min(deadline, time.monotonic() + stage_timeout_s)
                    entry["timeout_s"] = stage_timeout_s
                report["stages"].append(entry)
                write_json(report_path, report)
                log_path = target / "logs" / (name + ".log")

                def checkpoint(storage, output_bytes):
                    entry["storage_checkpoint"] = storage
                    entry["output_bytes_observed"] = output_bytes
                    write_json(report_path, report)

                if time.monotonic() >= deadline:
                    execution = {"reason": "install_timeout", "exit_code": None, "shutdown": None}
                    log_path.write_text("", encoding="utf-8")
                else:
                    execution = _execute(command, environment, target, stage_deadline, min_free_bytes,
                                         max_storage_bytes, interrupts, log_path, checkpoint)
                entry.update(execution)
                entry["finished_at_utc"] = _now()
                report["artifacts"][name + "_log"] = _artifact(log_path, target)
                shutdown = execution.get("shutdown") or {}
                ok = (not execution["reason"] and execution["exit_code"] == 0
                      and shutdown.get("clean") is True and shutdown.get("forced") is False)
                entry["status"] = "passed" if ok else "blocked"
                if not ok:
                    code = execution["reason"] or "install_stage_unsuccessful_exit"
                    report["blockers"].append({"code": code, "stage": name, "exit_code": execution["exit_code"]})
                    report["status"] = "interrupted" if code == "interrupted" else "blocked"
                write_json(report_path, report)
                return ok

            def inspect(name, python, *, layout=None, layout_sha256=None):
                output = target / (name + ".json")
                command = [python, "-I", "-B", "-c", _INSPECT, str(_ROOT),
                           str(saved / names["lock"]), str(saved / names["resolution"]),
                           str(saved / names["manifest"]), str(output)]
                if layout is not None:
                    command.extend([str(layout), layout_sha256])
                if not stage(name, command):
                    return None
                result = strict_json_loads(_read_bounded(output).decode("utf-8"))
                if not isinstance(result, dict):
                    raise ValueError("Inspection output must be an object")
                report["artifacts"][name] = _artifact(output, target)
                return result

            host = inspect("host-inspection", resolved["python"])
            if host is None:
                return report
            report["lock_consistency_verified"] = host.get("lock_consistency_verified") is True
            report["host_compatible"] = _host_ready(host)
            if not report["host_compatible"]:
                report["blockers"].append({"code": "lock_or_host_preflight_failed"})
                report["status"] = "blocked"
                return report
            report["target"] = resolution["target"]
            checker_prefix = [resolved["checker_python"], "-I", "-B", "-m", "pip", "--isolated"]
            if not stage("checker-version", checker_prefix + ["--version"]):
                return report
            checker_text = (target / "logs/checker-version.log").read_text().strip()
            checker_match = re.fullmatch(r"pip ([0-9]+\.[0-9]+\.[0-9]+) from ([^\r\n]+) \(python [0-9]+\.[0-9]+\)", checker_text)
            report["dependency_checker"]["version_output"] = checker_text
            if checker_match is None or checker_match.group(1) != CHECKER_PIP_VERSION:
                report["blockers"].append({"code": "checker_pip_version_mismatch"})
                report["status"] = "blocked"
                return report
            report["checker_version_verified"] = True
            if not stage("uv-version", [resolved["uv"], "--version"]):
                return report
            version_text = (target / "logs/uv-version.log").read_text().strip()
            if not re.fullmatch(r"uv [0-9]+\.[0-9]+\.[0-9]+(?:[^\r\n]*)", version_text):
                report["blockers"].append({"code": "uv_version_identity_invalid"})
                report["status"] = "blocked"
                return report
            report["installer"]["version_output"] = version_text
            # No --seed, --allow-existing, --clear, --system-site-packages or
            # --system: the only installation destination is this fresh path.
            if env_path.exists() or env_path.is_symlink():
                raise ValueError("Owned environment destination appeared before creation")
            if not stage("create-environment", [resolved["uv"], "--no-config", "venv", str(env_path),
                         "--python", resolved["python"], "--no-project", "--no-managed-python",
                         "--no-python-downloads", "--color", "never", "--no-progress"]):
                return report
            if env_path.is_symlink() or not env_path.is_dir() or not (env_path / "pyvenv.cfg").is_file():
                raise ValueError("Installer did not create an isolated environment")
            configuration = (env_path / "pyvenv.cfg").read_text(encoding="utf-8")
            if not re.search(r"(?im)^include-system-site-packages\s*=\s*false\s*$", configuration):
                raise ValueError("Environment must not inherit system site packages")
            if env_path.stat().st_dev != (target / "cache").stat().st_dev:
                raise ValueError("Environment and private cache must share a filesystem")
            report["environment_created"] = True
            python = str(env_path / "bin/python")
            command = build_install_command(resolved["uv"], str(saved / names["lock"]), python,
                                            resolution["target"]["python_version"])
            if not stage("install-locked-wheels", command):
                return report
            report["installation_completed"] = report["packages_installed"] = True
            if not stage("flat-dependency-check", [resolved["uv"], "--no-config", "pip", "check",
                         "--python", python, "--color", "never", "--no-progress"]):
                return report
            report["flat_dependency_consistency_verified"] = True
            layout_path = target / "layout.json"
            remaining = max(0.001, min(LAYOUT_TIMEOUT_S, deadline - time.monotonic()))
            layout_ok = stage("isolate-package-layout", [python, "-I", "-B", "-c", _LAYOUT, str(_ROOT),
                             str(saved / names["lock"]), str(target / "cache"), str(layout_path), str(remaining)],
                             stage_timeout_s=remaining)
            if layout_path.is_file() and not layout_path.is_symlink():
                report["artifacts"]["layout"] = _artifact(layout_path, target)
            if not layout_ok:
                return report
            layout_sha256 = report["artifacts"]["layout"]["sha256"]
            expected_main = env_path / "lib" / ("python" + ".".join(resolution["target"]["python_version"].split(".")[:2])) / "site-packages"
            extras = _approved_layout_sites(str(layout_path), env_path, [str(expected_main)],
                                            str(saved / names["lock"]), layout_sha256)
            report["layout_verified"] = True
            report["approved_extra_site_packages"] = extras
            # uv 0.13.9 does not discover path-only .pth directories. The pinned
            # external pip checks the final target interpreter without seeding
            # pip into its locked distribution set. A later full uv sync would
            # undo this layout and must not run against the retained environment.
            if not stage("final-dependency-check", checker_prefix + ["--python", python,
                         "--disable-pip-version-check", "check"]):
                return report
            report["dependency_consistency_verified"] = True
            installed = inspect("installed-inspection", python, layout=layout_path, layout_sha256=layout_sha256)
            if installed is None:
                return report
            report["installed_environment_verified"] = installed.get("installed_environment_verified") is True
            report["exact_environment_verified"] = _environment_ready(installed, env_path, resolution["lock"]["packages"])
            if (_artifact(layout_path, target)["sha256"] != layout_sha256
                    or installed.get("runtime", {}).get("approved_extra_site_packages") != extras
                    or installed.get("runtime", {}).get("layout_receipt_sha256") != layout_sha256):
                report["exact_environment_verified"] = False
            if not report["installed_environment_verified"] or not report["exact_environment_verified"]:
                report["blockers"].append({"code": "installed_lock_or_isolation_check_failed"})
                report["status"] = "blocked"
                return report
            report.update(status="installed", passed=True, ready=True)
        except KeyboardInterrupt:
            report["status"] = "interrupted"
            report["blockers"].append({"code": "interrupted"})
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, UnicodeError) as exc:
            report["status"] = "failed"
            report["blockers"].append({"code": "install_or_evidence_validation_failed", "error_type": type(exc).__name__})
        finally:
            interrupts["defer"] = True
            if interrupts["signal"] is not None:
                report.update(status="interrupted", passed=False, ready=False,
                              signal=interrupts["signal"], exit_code=128 + interrupts["signal"])
                if not any(item["code"] == "interrupted" for item in report["blockers"]):
                    report["blockers"].append({"code": "interrupted"})
            report["finished_at_utc"] = _now()
            report["environment_retained"] = env_path.is_dir() and not env_path.is_symlink()
            try:
                report["storage_after"] = storage_snapshot(target, max_storage_bytes)
                final_reason = _budget_reason(report["storage_after"], min_free_bytes, max_storage_bytes)
                if final_reason and not any(item["code"] == final_reason for item in report["blockers"]):
                    report["blockers"].append({"code": final_reason})
                    report.update(passed=False, ready=False)
                    if report["status"] != "interrupted":
                        report["status"] = "blocked"
            except OSError as exc:
                report["blockers"].append({"code": "final_storage_inspection_failed", "error_type": type(exc).__name__})
                report.update(passed=False, ready=False)
                if report["status"] != "interrupted":
                    report["status"] = "failed"
            if report["passed"] and time.monotonic() >= deadline:
                report["blockers"].append({"code": "install_timeout"})
                report.update(status="blocked", passed=False, ready=False)
            write_json(report_path, report)
    return report
