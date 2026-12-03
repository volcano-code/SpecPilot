"""Bounded CPU native probes and explicitly separate driver diagnostics.

These probes never load model weights or execute a CUDA kernel. A CPU result is
not deployment readiness. Python audit hooks guard Python-level network and
build operations; they are not a sandbox for native C code. A caller can add a
network namespace and compare the recorded namespace identity independently.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import threading
import time

from .io import write_json
from .phase1_dependencies import _sanitize_log
from .phase1_process import process_support, start_owned_process, stop_owned_process
from .rounds import strict_json_loads


MAX_LOG_BYTES = 256 * 1024
MAX_RESULT_BYTES = 64 * 1024
MAX_CACHE_BYTES = 256 * 1024 * 1024
MAX_SINGLE_FILE_BYTES = 128 * 1024 * 1024
_SUITE = "phase1-native-cpu-v1"
_PROBES = (
    ("torch_cpu", "required_cpu", """
import torch
torch.set_num_threads(1)
a = torch.tensor([[1., 2.], [3., 4.]], device='cpu')
b = torch.tensor([[5., 6.], [7., 8.]], device='cpu')
actual = torch.matmul(a, b)
assert actual.device.type == 'cpu'
assert torch.equal(actual, torch.tensor([[19., 22.], [43., 50.]], device='cpu'))
detail = {'module': 'torch', 'module_file': torch.__file__,
          'version': torch.__version__, 'compiled_cuda_version': torch.version.cuda,
          'operation': 'cpu_float32_matrix_multiply', 'result': actual.tolist()}
"""),
    ("tokenizers_cpu", "required_cpu", """
import tokenizers
from tokenizers import Tokenizer, models, pre_tokenizers
tokenizer = Tokenizer(models.WordLevel({'[UNK]': 0, 'hello': 1, 'world': 2}, unk_token='[UNK]'))
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
actual = tokenizer.encode('hello world').ids
assert actual == [1, 2]
detail = {'module': 'tokenizers', 'module_file': tokenizers.__file__,
          'version': tokenizers.__version__, 'operation': 'local_wordlevel_encode',
          'token_ids': actual, 'model_assets_loaded': False}
"""),
    ("safetensors_numpy_cpu", "required_cpu", """
import numpy as np
import safetensors
from safetensors.numpy import save, load
expected = np.arange(6, dtype=np.float32).reshape(2, 3)
encoded = save({'value': expected})
actual = load(encoded)['value']
assert actual.dtype == expected.dtype and np.array_equal(actual, expected)
detail = {'module': 'safetensors', 'module_file': safetensors.__file__,
          'version': safetensors.__version__, 'numpy_version': np.__version__,
          'operation': 'in_memory_numpy_safetensors_roundtrip',
          'shape': list(actual.shape), 'sum': float(actual.sum()), 'encoded_bytes': len(encoded)}
"""),
    ("sglang_import", "required_cpu", """
import importlib.metadata
import sglang
detail = {'module': 'sglang', 'module_file': sglang.__file__,
          'version': importlib.metadata.version('sglang'), 'operation': 'package_import_only',
          'server_launched': False, 'model_assets_loaded': False}
"""),
    ("torchaudio_import", "native_diagnostic", """
import torchaudio
detail = {'module': 'torchaudio', 'module_file': torchaudio.__file__,
          'version': torchaudio.__version__, 'operation': 'package_import_only'}
"""),
    ("torchvision_import", "native_diagnostic", """
import torchvision
detail = {'module': 'torchvision', 'module_file': torchvision.__file__,
          'version': torchvision.__version__, 'operation': 'package_import_only'}
"""),
    ("sgl_kernel_import", "native_diagnostic", """
import importlib.metadata
import sgl_kernel
detail = {'module': 'sgl_kernel', 'module_file': sgl_kernel.__file__,
          'version': importlib.metadata.version('sglang-kernel'), 'operation': 'package_import_only'}
"""),
    ("flashinfer_import", "native_diagnostic", """
import importlib.metadata
import flashinfer
detail = {'module': 'flashinfer', 'module_file': flashinfer.__file__,
          'version': importlib.metadata.version('flashinfer-python'), 'operation': 'package_import_only'}
"""),
)

# The program is supplied only from the fixed internal probe table, never from
# CLI input. A separate inherited pipe carries its structured result so library
# stdout cannot impersonate a successful result line.
_BOOTSTRAP = r'''
import json, os, resource, sys, traceback
result_fd, probe_id, role, program = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
resource.setrlimit(resource.RLIMIT_FSIZE, (int(sys.argv[5]), int(sys.argv[5])))
denied = []
discovery = []
class ProbeOperationBlocked(RuntimeError):
    pass
def read_only_command(executable, argv):
    if not isinstance(argv, (list, tuple)) or not argv or not all(isinstance(x, str) for x in argv):
        return False
    executable = os.fsdecode(executable)
    if executable in ('ldconfig', '/sbin/ldconfig', '/usr/sbin/ldconfig'):
        return len(argv) == 2 and argv[0] in ('ldconfig', '/sbin/ldconfig', '/usr/sbin/ldconfig') and argv[1] == '-p'
    if executable in ('uname', '/bin/uname', '/usr/bin/uname'):
        return argv[0] in ('uname', '/bin/uname', '/usr/bin/uname') and (len(argv) == 1 or (len(argv) == 2 and argv[1] in ('-s', '-m', '-r', '-p', '-a')))
    return False
def audit(event, args):
    if event in ('subprocess.Popen', 'os.posix_spawn'):
        if len(args) >= 2 and read_only_command(args[0], args[1]):
            discovery.append({'operation': event, 'command': list(args[1])})
            return
        denied.append(event)
        raise ProbeOperationBlocked('Python audit hook blocked external process creation')
    if event in ('socket.connect', 'socket.sendto', 'socket.sendmsg', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr',
                 'os.system', 'os.exec', 'os.spawn', 'os.fork', 'os.forkpty', 'pty.spawn'):
        denied.append(event)
        raise ProbeOperationBlocked('Python audit hook blocked ' + event)
sys.addaudithook(audit)
record = {'schema_version': 1, 'probe_id': probe_id, 'role': role, 'status': 'blocked',
          'interpreter': {'executable': sys.executable, 'prefix': sys.prefix,
                          'base_prefix': sys.base_prefix, 'version': list(sys.version_info[:3])},
          'network_namespace': os.readlink('/proc/self/ns/net'),
          'detail': {}, 'error_type': None, 'error_message': None}
try:
    # -S postpones .pth/sitecustomize execution until the Python audit policy is
    # installed. site.main() also restores the actual venv prefix on Python 3.12.
    import site
    site.main()
    record['interpreter'].update(executable=sys.executable, prefix=sys.prefix, base_prefix=sys.base_prefix)
    if denied:
        raise ProbeOperationBlocked('Environment startup attempted a guarded operation')
    namespace = {}
    exec(compile(program, '<specpilot-fixed-native-probe>', 'exec'), namespace)
    if denied:
        raise ProbeOperationBlocked('An imported package attempted a guarded operation')
    detail = namespace.get('detail')
    if not isinstance(detail, dict):
        raise ValueError('Fixed probe did not produce its detail object')
    record.update(status='passed', detail=detail)
except BaseException as exc:
    record.update(error_type=type(exc).__name__, error_message=str(exc)[:8192])
    traceback.print_exc(limit=15)
record['blocked_operations'] = denied[:32]
record['read_only_discovery_processes'] = discovery[:32]
try:
    payload = json.dumps(record, allow_nan=False).encode('utf-8')
except (TypeError, ValueError):
    record.update(status='blocked', detail={}, error_type='ResultEncodingError',
                  error_message='Fixed probe result was not finite JSON')
    payload = json.dumps(record, allow_nan=False).encode('utf-8')
while payload:
    count = os.write(result_fd, payload)
    payload = payload[count:]
os.close(result_fd)
raise SystemExit(0 if record['status'] == 'passed' else 1)
'''


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _NativeInterrupted(KeyboardInterrupt):
    def __init__(self, signum):
        self.signum = signum


@contextmanager
def _native_signals():
    state = {"defer": False, "signal": None}
    previous = {}

    def handler(signum, _frame):
        if state["signal"] is None:
            state["signal"] = signum
            if not state["defer"]:
                raise _NativeInterrupted(signum)

    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, handler)
    try:
        yield state
    finally:
        for signum, original in previous.items():
            signal.signal(signum, original)


def _environment(cache: Path) -> dict:
    """Explicit private caches without inherited credentials, proxies or HOME."""
    cache.mkdir(mode=0o700)
    names = ("hf", "hf/hub", "hf/datasets", "torch", "torch/extensions", "triton", "cuda",
             "flashinfer", "sglang", "xdg", "config", "temporary")
    for name in names:
        (cache / name).mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(cache / "empty.netrc", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    return {
        "PATH": os.defpath + ":/usr/sbin:/sbin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
        "PYTHONUNBUFFERED": "1", "PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "none", "HF_HOME": str(cache / "hf"),
        "HF_HUB_CACHE": str(cache / "hf/hub"), "HF_DATASETS_CACHE": str(cache / "hf/datasets"),
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "TORCH_HOME": str(cache / "torch"), "TORCH_EXTENSIONS_DIR": str(cache / "torch/extensions"),
        "TRITON_CACHE_DIR": str(cache / "triton"), "CUDA_CACHE_PATH": str(cache / "cuda"),
        "FLASHINFER_WORKSPACE_BASE": str(cache / "flashinfer"), "SGLANG_CACHE_DIR": str(cache / "sglang"),
        "XDG_CACHE_HOME": str(cache / "xdg"), "XDG_CONFIG_HOME": str(cache / "config"),
        "TMPDIR": str(cache / "temporary"), "NETRC": str(cache / "empty.netrc"),
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    }


def _cache_bytes(root: Path) -> int:
    size = 0
    for index, path in enumerate(root.rglob("*")):
        if index >= 100_000:
            return MAX_CACHE_BYTES + 1
        try:
            if path.is_file():
                size += path.stat().st_size
        except FileNotFoundError:
            continue
        if size > MAX_CACHE_BYTES:
            break
    return size


def _sanitize_value(value, depth=0):
    if depth > 10:
        raise ValueError("Native result is too deeply nested")
    if isinstance(value, str):
        return _sanitize_log(value)
    if isinstance(value, list):
        return [_sanitize_value(item, depth + 1) for item in value]
    if isinstance(value, dict):
        return {_sanitize_log(key): _sanitize_value(item, depth + 1) for key, item in value.items()}
    return value


def _hardware_blocker(probe_id: str, result: dict) -> str | None:
    """Only exact driver/device absence messages, never arbitrary import errors."""
    if probe_id not in {"torchaudio_import", "torchvision_import", "sgl_kernel_import", "flashinfer_import"}:
        return None
    message, error_type = result.get("error_message"), result.get("error_type")
    if not isinstance(message, str):
        return None
    if error_type in {"ImportError", "OSError"} and re.fullmatch(
        r"(?:[^:\n]*[/\\])?(?:libcuda\.so(?:\.[0-9]+)*|libnvidia-ml\.so(?:\.[0-9]+)*): "
        r"cannot open shared object file: No such file or directory", message
    ):
        return "gpu_driver_shared_library_missing"
    if error_type == "RuntimeError":
        prefix = "Found no NVIDIA driver on your system. Please check that you have an NVIDIA GPU and installed a driver from "
        if message in {prefix + "http://www.nvidia.com/Download/index.aspx",
                       prefix + "https://www.nvidia.com/Download/index.aspx"}:
            return "nvidia_driver_unavailable"
        if message in {"No CUDA GPUs are available", "No CUDA GPUs are available.",
                       "CUDA driver initialization failed, you might not have a CUDA gpu."}:
            return "cuda_device_unavailable"
    return None


def _run_probe(python: str, probe: tuple[str, str, str], cache: Path,
               timeout_s: float, interrupts: dict) -> dict:
    name, role, program = probe
    environment = _environment(cache)
    result_read, result_write = os.pipe()
    process = None
    streams = {}
    payload = {"stdout": bytearray(), "stderr": bytearray(), "result": bytearray()}
    observed = {"stdout": 0, "stderr": 0, "result": 0}
    reason = None
    shutdown = None
    started = time.monotonic()
    deadline = started + timeout_s
    command = [python, "-I", "-S", "-B", "-u", "-c", _BOOTSTRAP, str(result_write), name, role,
               program, str(MAX_SINGLE_FILE_BYTES)]
    try:
        interrupts["defer"] = True
        try:
            process = start_owned_process(command, cwd=cache, env=environment,
                                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, pass_fds=(result_write,),
                                          close_fds=True, bufsize=0)
        finally:
            interrupts["defer"] = False
            os.close(result_write)
            result_write = None
        if interrupts["signal"] is not None:
            raise _NativeInterrupted(interrupts["signal"])
        streams = {process.stdout.fileno(): "stdout", process.stderr.fileno(): "stderr", result_read: "result"}
        with selectors.DefaultSelector() as selector:
            for descriptor, channel in streams.items():
                selector.register(descriptor, selectors.EVENT_READ, channel)
            next_budget_check = 0.0
            while selector.get_map():
                now = time.monotonic()
                if now >= deadline:
                    reason = "probe_timeout"
                    break
                if now >= next_budget_check:
                    if _cache_bytes(cache) > MAX_CACHE_BYTES:
                        reason = "probe_cache_budget_exceeded"
                        break
                    next_budget_check = now + 0.25
                for key, _ in selector.select(min(0.1, max(0.0, deadline - now))):
                    chunk = os.read(key.fd, 8192)
                    if not chunk:
                        selector.unregister(key.fd)
                        continue
                    channel = key.data
                    observed[channel] += len(chunk)
                    remaining = (MAX_RESULT_BYTES - len(payload["result"]) if channel == "result"
                                 else MAX_LOG_BYTES - len(payload["stdout"]) - len(payload["stderr"]))
                    payload[channel].extend(chunk[:max(remaining, 0)])
                    if len(chunk) > remaining:
                        reason = "probe_result_budget_exceeded" if channel == "result" else "probe_log_budget_exceeded"
                        break
                if reason is not None:
                    break
            if reason is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    reason = "probe_timeout"
                else:
                    try:
                        process.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        reason = "probe_timeout"
            if reason is None and _cache_bytes(cache) > MAX_CACHE_BYTES:
                reason = "probe_cache_budget_exceeded"
    except KeyboardInterrupt:
        reason = "interrupted"
    except (OSError, RuntimeError, ValueError) as exc:
        reason = "probe_launch_or_io_error:" + type(exc).__name__
    finally:
        interrupts["defer"] = True
        try:
            if process is not None:
                try:
                    shutdown = stop_owned_process(process, 0.25)
                except (OSError, RuntimeError, ValueError) as exc:
                    reason = "probe_cleanup_error:" + type(exc).__name__
                for stream in (process.stdout, process.stderr):
                    if stream is not None:
                        stream.close()
            if result_write is not None:
                os.close(result_write)
            os.close(result_read)
            if interrupts["signal"] is not None:
                reason = "interrupted"
        finally:
            interrupts["defer"] = False
    clean = bool(shutdown and shutdown.get("clean") and shutdown.get("forced") is False
                 and shutdown.get("term_signalled") == 0 and shutdown.get("kill_signalled") == 0)
    if reason is None and not clean:
        reason = "probe_worker_cleanup_required"
    structured = None
    if reason is None:
        try:
            structured = strict_json_loads(payload["result"].decode("utf-8"))
            required = {"schema_version", "probe_id", "role", "status", "interpreter", "network_namespace",
                        "detail", "error_type", "error_message", "blocked_operations", "read_only_discovery_processes"}
            if (not isinstance(structured, dict) or set(structured) != required
                    or type(structured["schema_version"]) is not int or structured["schema_version"] != 1
                    or structured["probe_id"] != name or structured["role"] != role
                    or structured["status"] not in {"passed", "blocked"}
                    or not isinstance(structured["detail"], dict)
                    or not isinstance(structured["blocked_operations"], list)
                    or not isinstance(structured["read_only_discovery_processes"], list)
                    or not isinstance(structured["interpreter"], dict)
                    or structured["interpreter"].get("executable") != python
                    or not isinstance(structured["network_namespace"], str)):
                raise ValueError("Native child report did not match its contract")
            if (structured["status"] == "passed"
                    and (process.returncode != 0 or structured["error_type"] is not None
                         or structured["error_message"] is not None or structured["blocked_operations"])):
                raise ValueError("Native child success record contradicts its process result")
            if structured["status"] == "blocked" and (process.returncode != 1 or not isinstance(structured["error_type"], str)
                                                       or not isinstance(structured["error_message"], str)):
                raise ValueError("Native child failure record contradicts its process result")
            json.dumps(structured, allow_nan=False)
            structured = _sanitize_value(structured)
        except (UnicodeError, ValueError, TypeError, RecursionError):
            structured = None
            reason = "invalid_native_probe_result"
    status = "blocked"
    hardware = None
    if reason is None and structured is not None:
        if structured["status"] == "passed":
            status = "passed"
        elif structured["error_type"] == "ProbeOperationBlocked" or structured["blocked_operations"]:
            reason = "operation_blocked"
        else:
            hardware = _hardware_blocker(name, structured)
            if hardware:
                status = "hardware_blocked"
                reason = hardware
            else:
                reason = "native_import_or_operation_failed"
    retained = {}
    remaining = MAX_LOG_BYTES
    for channel in ("stdout", "stderr"):
        text = _sanitize_log(payload[channel].decode("utf-8", errors="replace"))
        data = text.encode("utf-8")[:remaining]
        text = data.decode("utf-8", errors="ignore")
        retained[channel] = text
        remaining -= len(text.encode("utf-8"))
    return {"probe_id": name, "role": role, "status": status, "reason": reason,
            "hardware_blocker": hardware, "exit_code": process.returncode if process else None,
            "interrupted_signal": interrupts["signal"], "process_shutdown": shutdown,
            "result": structured, "output_bytes_observed": observed,
            "program_sha256": hashlib.sha256(program.encode()).hexdigest(),
            "elapsed_s": time.monotonic() - started, "stdout": retained["stdout"], "stderr": retained["stderr"]}


def probe_native_environment(output_dir: str | Path, *, python_executable: str = sys.executable,
                             timeout_s: float = 600, per_probe_timeout_s: float = 90) -> dict:
    """Execute fixed CPU probes and strict native-import diagnostics in isolation.

    The selected interpreter is used as supplied, preserving venv symlinks.
    CPU qualification permits only explicitly classified missing-driver/device
    diagnostics. Unexpected import errors, ABI errors, guarded operations,
    timeouts, process leaks and interrupts block the qualification.
    """
    for name, value, limit in (("timeout_s", timeout_s, 3600),
                               ("per_probe_timeout_s", per_probe_timeout_s, 600)):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= limit:
            raise ValueError(f"{name} must be finite, positive and at most {limit} seconds")
    if not isinstance(python_executable, str) or not python_executable or "\x00" in python_executable:
        raise ValueError("python_executable must be a nonempty executable path")
    python = str(Path(python_executable).expanduser().absolute())
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir(mode=0o700)
    cache = output / "cache"
    cache.mkdir(mode=0o700)
    report = {
        "schema_version": 1, "operation": "phase1_native_cpu_qualification", "suite": _SUITE,
        "status": "running", "passed": False, "cpu_checks_passed": False,
        "non_hardware_diagnostics_passed": False, "all_native_imports_passed": False,
        "driver_dependent_checks_pending": False, "deployment_ready": False,
        "source_independently_attested": False, "model_execution_verified": False,
        "model_weights_downloaded": False, "gpu_execution_verified": False,
        "performance_claims_allowed": False, "requested_python_executable": python,
        "started_at_utc": _now(), "finished_at_utc": None, "probes": [], "blockers": [],
        "scope": "fixed CPU native operations and import diagnostics; no model or CUDA-kernel workload requested",
        "network_namespace": os.readlink("/proc/self/ns/net") if Path("/proc/self/ns/net").exists() else None,
        "python_audit_guard": {"python_network_and_build_operations_policy": "block_except_fixed_read_only_discovery",
                               "installed_before_site_initialization": True,
                               "native_c_network_isolation_verified": False,
                               "read_only_discovery_commands": ["ldconfig -p", "uname (fixed query flags)"]},
        "cache_policy": "fresh per-probe cache paths; no inherited credentials, proxies or HOME overrides",
        "filesystem_isolation": "explicit cache variables only; pwd home fallback and arbitrary native writes are not sandboxed",
        "cuda_visibility_disabled": True,
        "limits": {"timeout_s": timeout_s, "per_probe_timeout_s": per_probe_timeout_s,
                   "log_bytes_per_probe": MAX_LOG_BYTES, "result_bytes_per_probe": MAX_RESULT_BYTES,
                   "cache_bytes_per_probe": MAX_CACHE_BYTES, "individual_file_bytes": MAX_SINGLE_FILE_BYTES},
    }
    destination = output / "native.json"
    write_json(destination, report)
    deadline = time.monotonic() + timeout_s
    with _native_signals() as interrupts:
        try:
            if not Path(python).is_file() or not os.access(python, os.X_OK):
                report["blockers"].append({"code": "interpreter_not_available"})
                return report
            if not process_support()["supported"]:
                report["blockers"].append({"code": "owned_process_supervision_unavailable"})
                return report
            for probe in _PROBES:
                if interrupts["signal"] is not None:
                    raise _NativeInterrupted(interrupts["signal"])
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    report["blockers"].append({"code": "native_suite_timeout"})
                    break
                record = _run_probe(python, probe, cache / probe[0], min(per_probe_timeout_s, remaining), interrupts)
                for channel in ("stdout", "stderr"):
                    raw = record.pop(channel).encode("utf-8")
                    path = logs / f"{probe[0]}.{channel}.log"
                    path.write_bytes(raw)
                    record[channel + "_artifact"] = {"path": str(path.relative_to(output)),
                                                       "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                write_json(logs / f"{probe[0]}.result.json", record)
                report["probes"].append(record)
                if record["status"] == "blocked":
                    report["blockers"].append({"probe_id": probe[0], "code": record["reason"]})
                if record["reason"] == "interrupted":
                    raise _NativeInterrupted(interrupts["signal"] or signal.SIGINT)
                write_json(destination, report)
        except KeyboardInterrupt as exc:
            signum = getattr(exc, "signum", None) or interrupts["signal"] or signal.SIGINT
            report["status"] = "interrupted"
            report["exit_code"] = 128 + signum
            report["blockers"].append({"code": "interrupted", "signal": signum})
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            report["blockers"].append({"code": "native_probe_operational_error", "error_type": type(exc).__name__})
        finally:
            interrupts["defer"] = True
            if interrupts["signal"] is not None:
                report.update(status="interrupted", exit_code=128 + interrupts["signal"])
                if not any(item["code"] == "interrupted" for item in report["blockers"]):
                    report["blockers"].append({"code": "interrupted", "signal": interrupts["signal"]})
            complete = len(report["probes"]) == len(_PROBES)
            required = [item for item in report["probes"] if item["role"] == "required_cpu"]
            diagnostic = [item for item in report["probes"] if item["role"] == "native_diagnostic"]
            required_count = sum(item[1] == "required_cpu" for item in _PROBES)
            diagnostic_count = sum(item[1] == "native_diagnostic" for item in _PROBES)
            report["cpu_checks_passed"] = (bool(required_count) and len(required) == required_count
                                            and all(item["status"] == "passed" for item in required))
            report["non_hardware_diagnostics_passed"] = (len(diagnostic) == diagnostic_count
                                                          and all(item["status"] in {"passed", "hardware_blocked"} for item in diagnostic))
            report["all_native_imports_passed"] = complete and bool(report["probes"]) and all(item["status"] == "passed" for item in report["probes"])
            report["driver_dependent_checks_pending"] = any(item["status"] == "hardware_blocked" for item in diagnostic)
            report["passed"] = bool(report["cpu_checks_passed"] and report["non_hardware_diagnostics_passed"] and not report["blockers"])
            if report["status"] != "interrupted":
                report["status"] = ("cpu_passed_hardware_pending" if report["driver_dependent_checks_pending"]
                                    else "cpu_passed") if report["passed"] else "blocked"
            report["summary"] = {"planned": len(_PROBES), "completed": len(report["probes"]),
                                 **{status: sum(item["status"] == status for item in report["probes"])
                                    for status in ("passed", "hardware_blocked", "blocked")}}
            report["finished_at_utc"] = _now()
            write_json(destination, report)
    return report
