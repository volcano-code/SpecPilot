"""Resolve hashed, target-specific wheel requirements without installing them.

The candidate package subset is input to a real uv resolver, never represented
as a complete lock by itself. Successful resolution is not installed-source,
model, CUDA or execution evidence. Indexed distributions may be downloaded by uv
when a registry lacks separate metadata; the helper never installs packages.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import selectors
import signal
import stat
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit, urlunsplit

from .compatibility import load_compatibility_manifest, manifest_sha256, validate_compatibility_manifest
from .io import write_json
from .phase1_process import start_owned_process, stop_owned_process
from .rounds import strict_json_loads


DEFAULT_INDEX = "https://pypi.org/simple"
TARGET_PLATFORM = "x86_64-manylinux_2_34"
TARGET_GLIBC_MIN = (2, 34)
MAX_LOCK_BYTES = 8 * 1024 * 1024
MAX_LOG_BYTES = 2 * 1024 * 1024
MAX_CACHE_BYTES = 1024 * 1024 * 1024
MAX_SINGLE_FILE_BYTES = 512 * 1024 * 1024
_VERSION = re.compile(r"(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?(?:\+[a-z0-9]+(?:[._-][a-z0-9]+)*)?\Z")
_PIN = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s]+)(.*)\Z")
_HASH = re.compile(r"--hash=sha256:([0-9a-f]{64})\Z")
# Apply a per-file bound before replacing this process with uv. No shell or
# build backend is involved; the supervised PID/session is unchanged by exec.
_EXEC_LIMITED = (
    "import os,resource,sys; "
    "limit=int(sys.argv[1]); resource.setrlimit(resource.RLIMIT_FSIZE,(limit,limit)); "
    "os.execv(sys.argv[2],sys.argv[2:])"
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_requirements(profile: dict) -> str:
    """Pin every declared distribution; SGLang wheel metadata adds transitives."""
    profile = validate_compatibility_manifest(profile)
    return "".join(f"{name}=={version}\n" for name, version in sorted(profile["packages"].items()))


def parse_hashed_requirements(content: str) -> list[dict]:
    """Parse uv's stripped, hash-pinned requirements output for one target.

    Direct references, includes, options, extras and remaining environment
    markers are deliberately unsupported. An unexpected output format fails
    closed instead of silently dropping part of the dependency graph.
    """
    if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_LOCK_BYTES:
        raise ValueError("requirements lock exceeds the bounded text limit")
    logical = []
    pending = ""
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "#" in line:
            raise ValueError("Inline lock comments are unsupported")
        continued = line.endswith("\\")
        pending += " " + (line[:-1].strip() if continued else line)
        if not continued:
            logical.append(pending.strip())
            pending = ""
    if pending:
        raise ValueError("Incomplete lock continuation")
    records = []
    seen = set()
    for line in logical:
        match = _PIN.fullmatch(line)
        if match is None or not _VERSION.fullmatch(match[2]):
            raise ValueError("Lock entries must have one exact version and SHA-256 hashes")
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        if name in seen:
            raise ValueError("Duplicate or conflicting locked distribution")
        seen.add(name)
        hashes = []
        for field in match[3].split():
            item = _HASH.fullmatch(field)
            if item is None:
                raise ValueError("Unsupported lock token; only SHA-256 distribution hashes are accepted")
            hashes.append(item[1])
        if not hashes:
            raise ValueError("Every locked distribution requires a SHA-256 hash")
        records.append({"name": name, "version": match[2],
                        "distribution_sha256": sorted(set(hashes))})
    if not records:
        raise ValueError("Resolved requirements lock is empty")
    return sorted(records, key=lambda item: item["name"])


def validate_resolved_lock(profile: dict, content: str) -> dict:
    """Check output structure and exact profile versions, without claiming origin."""
    profile = validate_compatibility_manifest(profile)
    packages = parse_hashed_requirements(content)
    resolved = {item["name"]: item["version"] for item in packages}
    mismatches = [{"name": name, "expected": version, "observed": resolved.get(name)}
                  for name, version in sorted(profile["packages"].items()) if resolved.get(name) != version]
    return {"format_valid": True, "package_count": len(packages), "packages": packages,
            "exact_profile_versions_match": not mismatches, "profile_version_mismatches": mismatches,
            "lock_sha256": _sha256(content.encode("utf-8")),
            "lock_bytes": len(content.encode("utf-8")),
            "resolver_execution_verified": False, "dependency_lock_verified": False,
            "scope": "lock syntax and profile pins only; this function does not run a resolver"}


def build_resolver_command(uv_executable: str, input_path: str, lock_path: str,
                           python_version: str) -> list[str]:
    return [uv_executable, "--no-config", "pip", "compile", input_path,
            "--format", "requirements.txt", "--output-file", lock_path,
            "--generate-hashes", "--no-header", "--no-annotate", "--no-sources",
            "--only-binary", ":all:", "--default-index", DEFAULT_INDEX,
            "--index-strategy", "first-index", "--keyring-provider", "disabled",
            "--python", sys.executable, "--python-version", python_version,
            "--python-platform", TARGET_PLATFORM, "--no-managed-python",
            "--no-python-downloads", "--color", "never", "--no-progress"]


def resolver_environment(work_dir: Path) -> dict:
    """Use a small allowlist, fresh cache and credentials directory; never HOME overrides."""
    environment = {key: value for key, value in os.environ.items()
                   if key in {"PATH", "LANG", "LC_ALL", "SYSTEMROOT", "WINDIR"}}
    environment.update({"UV_CACHE_DIR": str(work_dir / "cache"),
                        "UV_CREDENTIALS_DIR": str(work_dir / "credentials"),
                        "UV_PYTHON_DOWNLOADS": "never", "UV_HTTP_RETRIES": "0",
                        "UV_HTTP_TIMEOUT": "30", "UV_KEYRING_PROVIDER": "disabled",
                        "TMPDIR": str(work_dir / "temporary"),
                        "NETRC": str(work_dir / "empty.netrc"),
                        "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1"})
    for name in ("cache", "credentials", "temporary"):
        (work_dir / name).mkdir(mode=0o700)
    # uv always consults netrc, independently of --no-config and keyring.
    # An explicit empty private file prevents fallback to the user home file.
    descriptor = os.open(work_dir / "empty.netrc", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    return environment


def _sanitize_log(value: str) -> str:
    def redact(match):
        raw = match[0]
        try:
            parsed = urlsplit(raw)
            hostname = parsed.hostname or "redacted-host"
            if parsed.port is not None:
                hostname += ":" + str(parsed.port)
            return urlunsplit((parsed.scheme, hostname, parsed.path, "", ""))
        except ValueError:
            return "[redacted URL]"
    value = re.sub(r"https?://[^\s<>\"']+", redact, value)
    value = re.sub(r"(?im)(authorization|proxy-authorization)\s*[:=]\s*[^\r\n]+",
                   r"\1=[redacted]", value)
    value = re.sub(r"(?i)(password|token|api[_-]?key)\s*[:=]\s*[^\s,;]+",
                   r"\1=[redacted]", value)
    # Remove terminal escape sequences and controls from external diagnostics.
    value = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", value)
    return "".join(c for c in value if c in "\n\t" or ord(c) >= 32)


def _workspace_bytes(root: Path) -> int:
    total = 0
    for index, path in enumerate(root.rglob("*")):
        if index > 100_000:
            return MAX_CACHE_BYTES + 1
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            continue
        if total > MAX_CACHE_BYTES:
            break
    return total


class _ResolverInterrupted(KeyboardInterrupt):
    def __init__(self, signum):
        self.signum = signum


@contextmanager
def _resolver_signals():
    state = {"defer": False, "signal": None}
    previous = {}

    def handler(signum, _frame):
        if state["signal"] is None:
            state["signal"] = signum
            if not state["defer"]:
                raise _ResolverInterrupted(signum)

    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, handler)
    try:
        yield state
    finally:
        for signum, original in previous.items():
            signal.signal(signum, original)


def _execute(command: list[str], environment: dict, work_dir: Path, timeout_s: float) -> dict:
    """Run an owned resolver with bounded time, captured output and scratch usage."""
    deadline = time.monotonic() + timeout_s
    payload = bytearray()
    process = None
    reason = None
    shutdown = None
    with _resolver_signals() as interrupts:
        try:
            interrupts["defer"] = True
            try:
                process = start_owned_process(
                    [sys.executable, "-I", "-c", _EXEC_LIMITED, str(MAX_SINGLE_FILE_BYTES), *command],
                    cwd=work_dir, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    close_fds=True, bufsize=0)
            finally:
                interrupts["defer"] = False
            if interrupts["signal"] is not None:
                raise _ResolverInterrupted(interrupts["signal"])
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                next_budget_check = 0.0
                while selector.get_map():
                    now = time.monotonic()
                    if now >= deadline:
                        reason = "resolver_timeout"
                        break
                    if now >= next_budget_check:
                        if _workspace_bytes(work_dir) > MAX_CACHE_BYTES:
                            reason = "resolver_scratch_budget_exceeded"
                            break
                        next_budget_check = now + 0.2
                    for key, _ in selector.select(min(0.1, deadline - now)):
                        chunk = os.read(key.fd, 8192)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        available = max(0, MAX_LOG_BYTES - len(payload))
                        payload.extend(chunk[:available])
                        if len(chunk) > available:
                            reason = "resolver_log_budget_exceeded"
                            break
                    if reason:
                        break
                if reason is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        reason = "resolver_timeout"
                    else:
                        try:
                            process.wait(timeout=remaining)
                        except subprocess.TimeoutExpired:
                            reason = "resolver_timeout"
        except KeyboardInterrupt:
            reason = "interrupted"
        except (OSError, ValueError, RuntimeError) as exc:
            reason = "resolver_launch_or_io_error:" + type(exc).__name__
        finally:
            interrupts["defer"] = True
            if process is not None:
                try:
                    shutdown = stop_owned_process(process, 0.2)
                except (OSError, ValueError, RuntimeError) as exc:
                    reason = "resolver_cleanup_error:" + type(exc).__name__
                finally:
                    if process.stdout is not None:
                        process.stdout.close()
            if interrupts["signal"] is not None:
                reason = "interrupted"
    log = _sanitize_log(payload.decode("utf-8", errors="replace"))
    log = log.encode("utf-8")[:MAX_LOG_BYTES].decode("utf-8", errors="ignore")
    return {"exit_code": process.returncode if process is not None else None,
            "reason": reason, "shutdown": shutdown, "signal": interrupts["signal"],
            "log": log, "output_bytes_observed": len(payload)}


def resolve_dependencies(manifest_path: str, output_dir: str, *, uv_executable: str = "uv",
                         python_version: str = "3.12", timeout_s: float = 600) -> dict:
    """Resolve a real target-specific hashed dependency closure; never install it.

    Only a successful subprocess plus a valid lock can establish resolution.
    Exact-string local-version differences block readiness and are retained for
    review; the candidate manifest is never rewritten or relaxed.
    """
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or not 0 < timeout_s <= 1800:
        raise ValueError("timeout_s must be finite, positive and at most 1800 seconds")
    if not isinstance(python_version, str) or not re.fullmatch(r"3\.(?:11|12)(?:\.[0-9]+)?", python_version):
        raise ValueError("python_version must be an explicit supported 3.11 or 3.12 version")
    profile = load_compatibility_manifest(manifest_path)
    version_pair = tuple(map(int, python_version.split(".")[:2]))
    if not tuple(profile["python"]["min"]) <= version_pair < tuple(profile["python"]["max_exclusive"]):
        raise ValueError("Requested Python is outside the profile range")
    target = Path(output_dir).expanduser().resolve()
    manifest = Path(manifest_path).expanduser().resolve()
    if manifest.is_relative_to(target):
        raise ValueError("Output directory must not overlap the input manifest")
    target.mkdir(parents=True, exist_ok=False, mode=0o700)
    report = {
        "schema_version": 1, "operation": "phase1_dependency_resolution",
        "status": "running", "passed": False, "ready": False,
        "profile_id": profile["profile_id"], "manifest_sha256": manifest_sha256(profile),
        "engine_source_revision_declared": profile["engine"]["revision"],
        "target": {"python_version": python_version, "platform": TARGET_PLATFORM,
                   "glibc_min": list(TARGET_GLIBC_MIN), "index": DEFAULT_INDEX},
        "resolver_host": {"python_version": list(sys.version_info[:3]), "system": sys.platform,
                          "machine": platform.machine(), "libc": list(platform.libc_ver())},
        "started_at_utc": _now(), "finished_at_utc": None,
        "resolution_verified": False, "exact_profile_versions_match": False,
        "dependency_lock_verified": False, "installed_environment_verified": False,
        "source_integrity_verified": False, "model_execution_verified": False,
        "gpu_execution_verified": False, "performance_claims_allowed": False,
        "packages_installed": False, "model_weights_downloaded": False,
        "resolver_independently_attested": False,
        "scope": "PyPI wheel dependency resolution for one Python/Linux target; no installation",
        "limits": {"timeout_s": timeout_s, "log_bytes": MAX_LOG_BYTES,
                   "scratch_bytes": MAX_CACHE_BYTES, "individual_file_bytes": MAX_SINGLE_FILE_BYTES},
        "blockers": [], "artifacts": {},
    }
    report_path = target / "resolution.json"
    write_json(report_path, report)
    work = target / "resolver-work"
    work.mkdir(mode=0o700)
    input_path = target / "requirements.in"
    candidate = target / "requirements.candidate.txt"
    log_path = target / "resolver.log"
    try:
        content = build_requirements(profile)
        input_path.write_text(content, encoding="utf-8")
        write_json(target / "profile.json", profile)
        report["artifacts"]["input"] = {"path": input_path.name, "sha256": _sha256(content.encode())}
        resolved_executable = shutil.which(os.path.expanduser(uv_executable)) if isinstance(uv_executable, str) else None
        if not resolved_executable:
            report["blockers"].append({"code": "uv_not_available"})
            report["status"] = "blocked"
            return report
        resolved_executable = str(Path(resolved_executable).absolute())
        environment = resolver_environment(work)
        started = time.monotonic()
        probe = _execute([resolved_executable, "--version"], environment, work, min(10, timeout_s))
        version_text = probe["log"].strip()
        if (probe["reason"] or probe["exit_code"] != 0
                or not (probe["shutdown"] or {}).get("clean")
                or (probe["shutdown"] or {}).get("forced") is not False
                or not re.fullmatch(r"uv [0-9]+\.[0-9]+\.[0-9]+(?:[^\r\n]*)", version_text)):
            report["blockers"].append({"code": "uv_version_probe_failed", "reason": probe["reason"]})
            log_path.write_text(probe["log"], encoding="utf-8")
            report["status"] = "interrupted" if probe["reason"] == "interrupted" else "blocked"
            if probe["signal"] is not None:
                report["exit_code"] = 128 + probe["signal"]
            return report
        report["resolver"] = {"name": "uv", "version_output": version_text,
                              "executable": resolved_executable}
        command = build_resolver_command(resolved_executable, str(input_path), str(candidate), python_version)
        report["command"] = command
        write_json(report_path, report)
        remaining = timeout_s - (time.monotonic() - started)
        if remaining <= 0:
            report["blockers"].append({"code": "resolver_timeout"})
            report["status"] = "blocked"
            return report
        execution = _execute(command, environment, work, remaining)
        report["resolver_exit_code"] = execution["exit_code"]
        report["resolver_shutdown"] = execution["shutdown"]
        log_path.write_text(execution["log"], encoding="utf-8")
        shutdown_ok = ((execution["shutdown"] or {}).get("clean") is True
                       and (execution["shutdown"] or {}).get("forced") is False)
        if execution["reason"] or execution["exit_code"] != 0 or not shutdown_ok:
            code = execution["reason"] or "resolver_unsuccessful_exit"
            report["blockers"].append({"code": code, "exit_code": execution["exit_code"]})
            report["status"] = "interrupted" if code == "interrupted" else "blocked"
            if execution["signal"] is not None:
                report["exit_code"] = 128 + execution["signal"]
            return report
        if not candidate.is_file() or candidate.is_symlink() or candidate.stat().st_size > MAX_LOCK_BYTES:
            raise ValueError("Resolver did not produce a bounded regular lock file")
        lock = candidate.read_text(encoding="utf-8")
        validation = validate_resolved_lock(profile, lock)
        report["resolution_verified"] = True
        report["exact_profile_versions_match"] = validation["exact_profile_versions_match"]
        report["lock"] = validation
        if not validation["exact_profile_versions_match"]:
            report["blockers"].append({"code": "resolved_versions_differ_from_profile", "mismatches": validation["profile_version_mismatches"]})
            report["status"] = "blocked"
            return report
        final_lock = target / "requirements.lock"
        candidate.rename(final_lock)
        report["artifacts"]["lock"] = {"path": final_lock.name, "sha256": validation["lock_sha256"], "bytes": validation["lock_bytes"]}
        report.update(status="resolved", passed=True, ready=True, dependency_lock_verified=True)
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["blockers"].append({"code": "interrupted"})
    except (OSError, ValueError, RuntimeError) as exc:
        report["status"] = "failed"
        report["blockers"].append({"code": "resolution_or_lock_validation_failed", "error_type": type(exc).__name__})
    finally:
        if candidate.exists() and candidate.is_file() and not candidate.is_symlink():
            report["artifacts"]["unverified_candidate"] = {"path": candidate.name, "bytes": candidate.stat().st_size}
        if log_path.is_file():
            data = log_path.read_bytes()
            report["artifacts"]["resolver_log"] = {"path": log_path.name, "bytes": len(data), "sha256": _sha256(data)}
        # This is freshly created resolver scratch, not a user/global cache.
        shutil.rmtree(work, ignore_errors=True)
        report["finished_at_utc"] = _now()
        write_json(report_path, report)
    return report


def _read_bounded(path: str | Path) -> bytes:
    # O_NONBLOCK prevents a FIFO from hanging before fstat can reject it. fstat
    # checks the same open descriptor that supplies bytes, closing the path race.
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Lock and resolution evidence must be regular files")
        if before.st_size > MAX_LOCK_BYTES:
            raise ValueError("Lock or resolution evidence exceeds the bounded file limit")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            data = stream.read(MAX_LOCK_BYTES + 1)
        after = os.fstat(descriptor)
        identity = lambda item: (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns)
        if identity(before) != identity(after) or len(data) != before.st_size:
            raise ValueError("Evidence file changed while being read")
    finally:
        os.close(descriptor)
    if len(data) > MAX_LOCK_BYTES:
        raise ValueError("Lock or resolution evidence exceeds the bounded file limit")
    return data


def inspect_locked_environment(lock_path: str, resolution_path: str, manifest_path: str) -> dict:
    """Check saved lock consistency and ALL installed distribution versions.

    This offline inspection does not re-run the resolver or authenticate a
    caller-supplied resolution report. It reports that limitation explicitly;
    the trusted CI artifact/commit remains the source of execution provenance.
    No installed package is imported, installed or modified.
    """
    profile = load_compatibility_manifest(manifest_path)
    result = {
        "schema_version": 1, "operation": "phase1_locked_environment_inspection",
        "status": "blocked", "ready": False, "passed": False,
        "manifest_sha256": manifest_sha256(profile), "checks": [], "packages": [],
        "lock_consistency_verified": False, "installed_environment_verified": False,
        "resolver_evidence_authenticated": False, "resolution_verified": False,
        "dependency_lock_verified": False, "source_integrity_verified": False,
        "model_execution_verified": False, "gpu_execution_verified": False,
        "performance_claims_allowed": False, "observed_at_utc": _now(),
        "scope": "saved resolver-record consistency and current installed versions only",
    }

    def check(name, passed, observed=None, expected=None):
        result["checks"].append({"name": name, "passed": bool(passed),
                                 "observed": observed, "expected": expected})

    try:
        lock_bytes = _read_bounded(lock_path)
        lock = lock_bytes.decode("utf-8")
        evidence = strict_json_loads(_read_bounded(resolution_path).decode("utf-8"))
        if not isinstance(evidence, dict):
            raise ValueError("Resolution evidence must be a JSON object")
        json.dumps(evidence, allow_nan=False)
        validation = validate_resolved_lock(profile, lock)
        check("exact_profile_pins", validation["exact_profile_versions_match"], validation["profile_version_mismatches"], [])
        required_status = {"schema_version": 1, "operation": "phase1_dependency_resolution",
                           "status": "resolved", "passed": True, "ready": True,
                           "resolution_verified": True, "exact_profile_versions_match": True,
                           "dependency_lock_verified": True, "resolver_exit_code": 0}
        check("successful_resolver_record", all(type(evidence.get(key)) is type(value) and evidence.get(key) == value
                                                for key, value in required_status.items()))
        check("manifest_binding", evidence.get("manifest_sha256") == result["manifest_sha256"])
        check("engine_revision_binding", evidence.get("engine_source_revision_declared") == profile["engine"]["revision"])
        artifact = evidence.get("artifacts", {}).get("lock", {})
        check("lock_artifact_binding", artifact == {"path": "requirements.lock", "sha256": _sha256(lock_bytes), "bytes": len(lock_bytes)})
        check("lock_content_binding", evidence.get("lock") == validation)
        expected_input = {"path": "requirements.in", "sha256": _sha256(build_requirements(profile).encode())}
        check("requirements_input_binding", evidence.get("artifacts", {}).get("input") == expected_input)
        target = evidence.get("target", {})
        version = target.get("python_version")
        valid_target = (isinstance(version, str) and re.fullmatch(r"3\.(?:11|12)(?:\.[0-9]+)?", version)
                        and target == {"python_version": version, "platform": TARGET_PLATFORM,
                                       "glibc_min": list(TARGET_GLIBC_MIN), "index": DEFAULT_INDEX})
        check("resolution_target", valid_target)
        command = evidence.get("command")
        command_ok = False
        if valid_target and isinstance(command, list) and len(command) > 8 and all(isinstance(arg, str) and arg and "\0" not in arg for arg in command):
            try:
                expected = build_resolver_command(command[0], command[4], command[8], version)
                # Paths recorded on a hosted runner need not equal paths on the
                # later GPU machine. Policy, operation and versions must agree.
                interpreter_index = expected.index("--python") + 1
                expected[interpreter_index] = command[interpreter_index]
                command_ok = (command == expected and Path(command[4]).name == "requirements.in"
                              and Path(command[8]).name == "requirements.candidate.txt"
                              and Path(command[0]).is_absolute() and Path(command[interpreter_index]).is_absolute())
            except (ValueError, IndexError):
                command_ok = False
        check("resolver_command_policy", command_ok)
        resolver = evidence.get("resolver", {})
        resolver_ok = (isinstance(resolver, dict) and resolver.get("name") == "uv"
                       and isinstance(resolver.get("version_output"), str)
                       and re.fullmatch(r"uv [0-9]+\.[0-9]+\.[0-9]+(?:[^\r\n]*)", resolver["version_output"])
                       and isinstance(command, list) and command and resolver.get("executable") == command[0])
        check("resolver_identity_record", resolver_ok)
        shutdown = evidence.get("resolver_shutdown", {})
        check("resolver_clean_exit", isinstance(shutdown, dict) and shutdown.get("clean") is True
              and shutdown.get("forced") is False and type(shutdown.get("exit_code")) is int and shutdown["exit_code"] == 0)
        result["lock_consistency_verified"] = all(item["passed"] for item in result["checks"])
        if not result["lock_consistency_verified"]:
            return result
        expected_python = tuple(map(int, version.split(".")))
        check("current_python", tuple(sys.version_info[:len(expected_python)]) == expected_python,
              list(sys.version_info[:3]), list(expected_python))
        libc_name, libc_version = platform.libc_ver()
        host = {"system": sys.platform, "machine": platform.machine(),
                "libc": libc_name, "libc_version": libc_version}
        check("current_platform", sys.platform.startswith("linux") and platform.machine().lower() in {"x86_64", "amd64"}
              and libc_name == "glibc", host, TARGET_PLATFORM)
        # The target triple is a minimum glibc wheel tag, not evidence that the
        # later GPU host satisfies it. Parse numeric versions rather than using
        # lexicographic comparison, and fail closed on an unknown libc version.
        match = re.fullmatch(r"([0-9]+)\.([0-9]+)(?:\.[0-9]+)*", libc_version)
        current_glibc = tuple(map(int, match.group(1, 2))) if match else None
        check("current_glibc", libc_name == "glibc" and current_glibc is not None
              and current_glibc >= TARGET_GLIBC_MIN,
              {"name": libc_name, "version": libc_version},
              {"name": "glibc", "minimum": list(TARGET_GLIBC_MIN)})
        for item in validation["packages"]:
            try:
                version_installed = importlib.metadata.version(item["name"])
            except importlib.metadata.PackageNotFoundError:
                version_installed = None
            matches = version_installed == item["version"]
            result["packages"].append({"name": item["name"], "expected": item["version"],
                                       "observed": version_installed, "passed": matches})
        check("all_locked_versions", all(item["passed"] for item in result["packages"]),
              len(result["packages"]), validation["package_count"])
        result["installed_environment_verified"] = all(item["passed"] for item in result["checks"])
        result["ready"] = result["passed"] = result["installed_environment_verified"]
        result["status"] = "versions_match" if result["ready"] else "blocked"
    except (OSError, ValueError, TypeError, AttributeError, UnicodeError, RecursionError) as exc:
        result["error_type"] = type(exc).__name__
        check("evidence_read_and_validation", False)
    return result
