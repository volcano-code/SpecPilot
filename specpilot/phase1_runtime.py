"""Owned, bounded Target-only HTTP smoke for the pinned modern SGLang profile.

An HTTP exchange is evidence about a local process and protocol. It does not
attest model weights, engine source bytes, GPU kernels, or performance. The
legacy v0.5.22 bridge remains a separate integration.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.metadata
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

from .cloud_process import assert_listener_owned
from .compatibility import load_compatibility_manifest, manifest_sha256
from .io import write_json
from .observability import RequestJournal
from .phase1_assets import check_local_model
from .phase1_http import ObservationRecordingError, health, request_json, stream_chat
from .phase1_process import process_support, start_owned_process, stop_owned_process


ENGINE_REVISION = "297e54fd105e974cdf401e5b4d20253a22c16f90"
MODEL_REPO = "nvidia/Qwen3.8-27B-NVFP4"
MODEL_REVISION = "482ca0f3832238542f8f5295dde86b5f22711d80"
SERVED_MODEL = "specpilot-target-only"
_REQUIRED_PACKAGES = {"sglang", "torch", "transformers", "tokenizers",
                      "flashinfer-python", "sglang-kernel", "torchaudio"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _target_profile(manifest_path: str) -> dict:
    profile = load_compatibility_manifest(manifest_path)
    if profile["method"]["name"] != "target_only":
        raise ValueError("Phase 1 adapter currently supports target_only only")
    if profile["engine"] != {"repo": "sgl-project/sglang", "version": "0.5.23",
                              "revision": ENGINE_REVISION}:
        raise ValueError("Target adapter requires the pinned SGLang v0.5.23 source contract")
    if profile["model"] != {"repo": MODEL_REPO, "revision": MODEL_REVISION,
                             "quantization": "mixed-nvfp4-fp8"}:
        raise ValueError("Target adapter requires the pinned Qwen3.8 NVFP4 candidate model")
    if not _REQUIRED_PACKAGES.issubset(profile["packages"]):
        raise ValueError("Target adapter profile is missing required package pins")
    if (profile["hardware"]["gpu_name"] != "NVIDIA GeForce RTX 5090 D"
            or profile["hardware"]["compute_capability"] != [12, 0]):
        raise ValueError("Target adapter currently binds the RTX 5090 D SM120 profile")
    execution = profile["execution"]
    required = {"dtype": "bfloat16", "kv_cache_dtype": "fp8_e4m3",
                "attention_backend": "flashinfer", "cuda_graph": True,
                "max_running_requests": 1, "cuda_graph_max_bs_decode": 1,
                "enable_linear_replayssm_spec": False}
    if any(execution[key] != value for key, value in required.items()):
        raise ValueError("Target adapter requires the single-request FP8 KV / FlashInfer decode-graph recipe")
    return profile


def _interpreter(python_executable: str) -> str:
    # Do not resolve symlinks: two venv python symlinks can share a binary while
    # using entirely different installed distributions. Probe and launch the
    # exact same interpreter path; activate another environment before invoking.
    if not isinstance(python_executable, str) or not python_executable.strip():
        raise ValueError("python_executable must identify the current interpreter")
    selected = os.path.abspath(os.path.expanduser(python_executable))
    current = os.path.abspath(sys.executable)
    if selected != current or not Path(selected).is_file():
        raise ValueError("Use the current interpreter; activate the intended engine environment first")
    return selected


def _endpoint(host: str, port: int) -> None:
    if host != "127.0.0.1":
        raise ValueError("Phase 1 smoke requires host=127.0.0.1 for local ownership verification")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port must be an integer in [1, 65535]")


def _build_command(profile: dict, model_path: str, *, host: str, port: int,
                   python_executable: str) -> list[str]:
    _endpoint(host, port)
    executable = _interpreter(python_executable)
    model = Path(model_path).expanduser().resolve()
    if not model.is_dir():
        raise ValueError("Model path must be an existing local directory")
    execution = profile["execution"]
    return [
        executable, "-m", "sglang.launch_server", "--trust-remote-code",
        "--model-path", str(model), "--served-model-name", SERVED_MODEL,
        "--dtype", execution["dtype"],
        "--kv-cache-dtype", execution["kv_cache_dtype"],
        "--mem-fraction-static", str(execution["mem_fraction_static"]),
        "--attention-backend", execution["attention_backend"],
        "--mamba-ssm-dtype", execution["ssm_dtype"],
        "--max-running-requests", str(execution["max_running_requests"]),
        "--cuda-graph-backend-decode", "full",
        "--cuda-graph-backend-prefill", "disabled",
        "--cuda-graph-max-bs-decode", str(execution["cuda_graph_max_bs_decode"]),
        "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder",
        "--context-length", str(execution["context_length"]),
        "--chunked-prefill-size", str(execution["chunked_prefill_size"]),
        "--host", host, "--port", str(port),
    ]


def build_target_command(manifest_path: str, model_path: str, *, host: str = "127.0.0.1",
                         port: int = 30000, python_executable: str = sys.executable) -> list[str]:
    """Build argv without executing, downloading, or claiming asset provenance."""
    return _build_command(_target_profile(manifest_path), model_path, host=host, port=port,
                          python_executable=python_executable)


def _preflight_profile(profile: dict, model_path: str, *, python_executable: str,
                       probe_gpu: bool) -> dict:
    if type(probe_gpu) is not bool:
        raise ValueError("probe_gpu must be a boolean")
    executable = _interpreter(python_executable)
    checks: list[dict] = []

    def add(name: str, passed: bool, observed: object, expected: object) -> None:
        checks.append({"name": name, "passed": bool(passed),
                       "observed": observed, "expected": expected})

    py_ok = (tuple(profile["python"]["min"]) <= sys.version_info[:2]
             < tuple(profile["python"]["max_exclusive"]))
    add("python_version", py_ok, list(sys.version_info[:3]), profile["python"])
    support = process_support()
    add("owned_process_support", support["supported"], support, "Linux procfs and pidfds")
    versions = {}
    for package, expected in profile["packages"].items():
        versions[package] = _distribution_version(package)
        add("package:" + package, versions[package] == expected, versions[package], expected)
    assets = check_local_model(model_path)
    add("local_model_layout", assets["ready"], assets, "complete local model/tokenizer/shard layout")
    cpu_ok = all(item["passed"] for item in checks)
    add("gpu_probe_performed", probe_gpu, probe_gpu, True)
    gpu_report = None
    if probe_gpu:
        from .environment import diagnose
        gpu_report = diagnose(str(Path(model_path).expanduser().resolve()), probe_torch=True)
        torch = gpu_report.get("torch", {})
        devices = torch.get("gpus", []) if isinstance(torch, dict) else []
        first = devices[0] if devices else {}
        add("cuda_single_device", torch.get("cuda_available") is True and len(devices) == 1,
            len(devices), 1)
        add("gpu_name", first.get("name") == profile["hardware"]["gpu_name"],
            first.get("name"), profile["hardware"]["gpu_name"])
        add("compute_capability", first.get("compute_capability") == profile["hardware"]["compute_capability"],
            first.get("compute_capability"), profile["hardware"]["compute_capability"])
        memory = first.get("total_memory_bytes")
        add("gpu_memory", type(memory) is int and memory >= profile["hardware"]["min_memory_bytes"],
            memory, profile["hardware"]["min_memory_bytes"])
    ready = all(item["passed"] for item in checks)
    return {
        "schema_version": 2, "adapter": "phase1-target-only",
        "profile_id": profile["profile_id"], "manifest_sha256": manifest_sha256(profile),
        "observed_at_utc": _now(), "status": "ready_for_smoke" if ready else "blocked",
        "ready": ready, "cpu_checks_passed": cpu_ok, "checks": checks,
        "python_executable": executable, "installed_packages": versions,
        "gpu_probe_performed": probe_gpu, "gpu_diagnostic": gpu_report,
        "asset_layout_verified": assets["asset_layout_verified"],
        "model_revision_verified": False, "model_bytes_verified": False,
        "source_integrity_verified": False, "dependency_lock_verified": False,
        "model_execution_verified": False, "gpu_execution_verified": False,
        "performance_claims_allowed": False,
    }


def preflight_target(manifest_path: str, model_path: str, *,
                     python_executable: str = sys.executable, probe_gpu: bool = True,
                     host: str = "127.0.0.1", port: int = 30000) -> dict:
    """Check prerequisites. Skipping the GPU probe never makes a host ready."""
    _endpoint(host, port)
    return _preflight_profile(_target_profile(manifest_path), model_path,
                              python_executable=python_executable, probe_gpu=probe_gpu)


def _runtime_environment() -> tuple[dict, dict]:
    environment = dict(os.environ)
    removed = sorted(key for key in environment
                     if key == "SPECPILOT_BRIDGE_CONFIG" or key.startswith("SGLANG_"))
    for key in removed:
        environment.pop(key)
    offline = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}
    environment.update(offline)
    return environment, {"removed_variable_names": removed, "enforced": offline,
                         "scope": "Hugging Face offline switches; not a network sandbox"}


def _assert_port_available(host: str, port: int) -> None:
    # Ownership is checked again after startup; this initial bind is not relied
    # on to close the race between releasing the socket and engine binding.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        try:
            listener.bind((host, port))
        except OSError as exc:
            raise RuntimeError("Requested loopback port is already in use or cannot be bound") from exc


def _remaining(deadline: float, cap: float = 3600) -> float:
    remaining = min(cap, deadline - time.monotonic())
    if remaining <= 0:
        raise TimeoutError("Phase 1 operation deadline exceeded")
    return remaining


def _match_fields(observed: dict, expected: dict, label: str) -> dict:
    result = {}
    for key, value in expected.items():
        actual = observed.get(key)
        matches = key in observed and type(actual) is type(value) and actual == value
        if isinstance(value, float):
            matches = (key in observed and type(actual) in (int, float)
                       and math.isfinite(actual) and abs(actual - value) <= 1e-9)
        if not matches:
            raise ValueError(f"{label} field differs from the requested profile: {key}")
        result[key] = actual
    return result


def _server_identity(info: dict, profile: dict, model_path: str) -> dict:
    execution = profile["execution"]
    expected = {"version": profile["engine"]["version"], "model_path": model_path,
                "served_model_name": SERVED_MODEL, "dtype": execution["dtype"],
                "kv_cache_dtype": execution["kv_cache_dtype"],
                "attention_backend": execution["attention_backend"],
                "max_running_requests": execution["max_running_requests"],
                "context_length": execution["context_length"],
                "chunked_prefill_size": execution["chunked_prefill_size"],
                "mem_fraction_static": execution["mem_fraction_static"],
                "mamba_ssm_dtype": execution["ssm_dtype"],
                "speculative_algorithm": None, "enable_linear_replayssm_spec": False}
    selected = _match_fields(info, expected, "server_info")
    graph = info.get("cuda_graph_config")
    if not isinstance(graph, dict) or not all(isinstance(graph.get(k), dict) for k in ("decode", "prefill")):
        raise ValueError("server_info does not contain resolved CUDA graph configuration")
    selected["cuda_graph_config"] = {
        "decode": _match_fields(graph["decode"], {"backend": "full", "max_bs": 1}, "decode_graph"),
        "prefill": _match_fields(graph["prefill"], {"backend": "disabled"}, "prefill_graph"),
    }
    return selected


def _model_identity(info: dict, model_path: str) -> dict:
    return _match_fields(info, {"model_path": model_path, "served_model_name": SERVED_MODEL,
                               "is_generation": True, "reasoning_parser": "qwen3",
                               "tool_call_parser": "qwen3_coder"}, "model_info")


def _wait_ready(base_url: str, process: subprocess.Popen, timeout_s: float,
                profile: dict, model_path: str, port: int) -> dict:
    deadline = time.monotonic() + timeout_s
    last_error = "not_checked"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("SGLang exited before readiness")
        try:
            ownership = assert_listener_owned(process, port)
            health_info = health(base_url, timeout_s=_remaining(deadline, 3))
        except (RuntimeError, OSError, TimeoutError) as exc:
            last_error = type(exc).__name__
            time.sleep(min(0.1, max(0, deadline - time.monotonic())))
            continue
        # Invalid identity or malformed metadata is a failure, not a transient
        # reason to retry for the entire startup timeout.
        assert_listener_owned(process, port)
        _, server = request_json(base_url, "/server_info", timeout_s=_remaining(deadline, 5))
        selected_server = _server_identity(server, profile, model_path)
        assert_listener_owned(process, port)
        _, model = request_json(base_url, "/model_info", timeout_s=_remaining(deadline, 5))
        selected_model = _model_identity(model, model_path)
        assert_listener_owned(process, port)
        _remaining(deadline)
        return {"health": health_info, "server_info": selected_server,
                "model_info": selected_model, "ownership": ownership}
    raise TimeoutError("SGLang startup deadline exceeded; last probe: " + last_error)


class _Interrupted(KeyboardInterrupt):
    def __init__(self, signum: int):
        self.signum = signum


@contextmanager
def _interrupts():
    previous = {}
    state = {"cleaning": False, "signal": None}

    def handler(signum, _frame):
        if state["signal"] is None:
            state["signal"] = signum
            if not state["cleaning"]:
                raise _Interrupted(signum)

    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, handler)
    try:
        yield state
    finally:
        for signum, original in previous.items():
            signal.signal(signum, original)


def run_target_server(manifest_path: str, model_path: str, output_dir: str, *,
                      host: str = "127.0.0.1", port: int = 30000,
                      startup_timeout_s: float = 900, request_timeout_s: float = 60,
                      shutdown_timeout_s: float = 40, probe_gpu: bool = True) -> dict:
    """Run an owned streaming HTTP smoke and retain evidence, including failures.

    Passing qualifies this exchange and its cleanup only. All provenance, model
    execution and performance certification flags remain false until separately
    verified against authoritative engine and model file inventories.
    """
    _endpoint(host, port)
    for name, value in (("startup_timeout_s", startup_timeout_s),
                        ("request_timeout_s", request_timeout_s),
                        ("shutdown_timeout_s", shutdown_timeout_s)):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 3600:
            raise ValueError(f"{name} must be finite, positive and at most 3600 seconds")
    model = Path(model_path).expanduser().resolve()
    target = Path(output_dir).expanduser().resolve()
    manifest = Path(manifest_path).expanduser().resolve()
    if target.is_relative_to(model) or model.is_relative_to(target) or manifest.is_relative_to(target):
        raise ValueError("Output directory must not overlap the model directory or input manifest")
    target.mkdir(parents=True, exist_ok=False, mode=0o700)
    report = {
        "schema_version": 2, "adapter": "phase1-target-only", "scope": "owned_local_http_smoke",
        "run_id": uuid.uuid4().hex,
        "status": "running", "stage": "preflight", "passed": False,
        "started_at_utc": _now(), "finished_at_utc": None,
        "model_path": str(model), "preflight": None, "shutdown": None,
        "endpoint_ownership_verified": False, "http_smoke_verified": False,
        "source_integrity_verified": False, "model_revision_verified": False,
        "model_bytes_verified": False, "model_execution_verified": False,
        "gpu_execution_verified": False, "dependency_lock_verified": False,
        "performance_claims_allowed": False,
        "observations": None, "observation_capture_verified": False,
        "observation_artifacts": {"journal": "observations/journal.json",
                                  "events": "observations/events.jsonl"},
    }
    write_json(target / "run.json", report)
    process = None
    failure = None
    journal = None
    recording_failed = False

    def checkpoint(stage: str) -> None:
        report["stage"] = stage
        write_json(target / "run.json", report)

    with _interrupts() as interrupts:
        try:
            journal = RequestJournal(target / "observations", run_id=report["run_id"],
                                     producer="phase1_smoke")
            profile = _target_profile(str(manifest))
            report.update(profile_id=profile["profile_id"], manifest_sha256=manifest_sha256(profile))
            write_json(target / "profile.json", profile)
            report["preflight"] = _preflight_profile(profile, str(model),
                python_executable=sys.executable, probe_gpu=probe_gpu)
            if not report["preflight"]["ready"]:
                report["status"] = "blocked"
                return report
            command = _build_command(profile, str(model), host=host, port=port,
                                     python_executable=sys.executable)
            report["command"] = command
            environment, report["environment_policy"] = _runtime_environment()
            checkpoint("startup")
            _assert_port_available(host, port)
            base_url = f"http://{host}:{port}"
            with (target / "server.log").open("x", encoding="utf-8") as log:
                # Defer signals across child creation and assignment. Otherwise
                # a successfully created process could escape the finally block
                # before the caller receives its supervision handle.
                interrupts["cleaning"] = True
                try:
                    process = start_owned_process(command, stdout=log, stderr=subprocess.STDOUT,
                                                  close_fds=True, env=environment)
                finally:
                    interrupts["cleaning"] = False
                report["engine_pid"] = process.pid
                if interrupts["signal"] is not None:
                    raise _Interrupted(interrupts["signal"])
                checkpoint("startup")
                ready = _wait_ready(base_url, process, startup_timeout_s, profile, str(model), port)
                report.update(ready)
                report["endpoint_ownership_verified"] = True
                checkpoint("inference")
                assert_listener_owned(process, port)
                request_deadline = time.monotonic() + request_timeout_s
                report["inference"] = stream_chat(base_url, timeout_s=_remaining(request_deadline), journal=journal, payload={
                    "model": SERVED_MODEL, "messages": [{"role": "user", "content": "Reply with the single word OK."}],
                    "temperature": 0, "max_tokens": 8, "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                })
                report["ownership_after_inference"] = assert_listener_owned(process, port)
                _, after = request_json(base_url, "/model_info", timeout_s=_remaining(request_deadline, 5))
                report["model_info_after_inference"] = _model_identity(after, str(model))
                assert_listener_owned(process, port)
                _remaining(request_deadline)
                report["http_smoke_verified"] = True
                checkpoint("shutdown")
        except KeyboardInterrupt as exc:
            failure = "interrupted"
            report.update(status="interrupted", error_type=type(exc).__name__,
                          interrupted_signal=getattr(exc, "signum", signal.SIGINT),
                          exit_code=128 + getattr(exc, "signum", signal.SIGINT))
        except Exception as exc:
            failure = "failed"
            recording_failed = isinstance(exc, ObservationRecordingError)
            report.update(status="failed", error_type=type(exc).__name__)
            if isinstance(exc, (ValueError, RuntimeError, TimeoutError)):
                report["error_message"] = str(exc)[:300]
        finally:
            interrupts["cleaning"] = True
            if process is not None:
                try:
                    report["shutdown"] = stop_owned_process(process, shutdown_timeout_s)
                except BaseException as exc:
                    report["cleanup_error_type"] = type(exc).__name__
                    failure = "failed"
            if journal is not None:
                try:
                    observed = journal.close(completed=not recording_failed)
                    report["observations"] = observed
                    counts = observed.get("counts", {})
                    report["observation_capture_verified"] = (
                        observed.get("passed") is True
                        and observed.get("capture_complete") is True
                        and counts.get("requests_registered") == 1
                        and counts.get("requests_finished") == 1
                        and counts.get("attempts_started") == 1
                        and counts.get("attempts_finished") == 1)
                except BaseException as exc:
                    report["observation_error_type"] = type(exc).__name__
                    failure = "failed"
            if interrupts["signal"] is not None and failure != "failed":
                failure = "interrupted"
                report.update(status="interrupted", interrupted_signal=interrupts["signal"],
                              exit_code=128 + interrupts["signal"])
            report["engine_exit_code"] = process.returncode if process is not None else None
            shutdown = report.get("shutdown") or {}
            report["passed"] = (failure is None and report["http_smoke_verified"] is True
                and report["observation_capture_verified"] is True
                and shutdown.get("clean") is True and shutdown.get("forced") is False
                and report["engine_exit_code"] in (0, -signal.SIGTERM))
            if report["status"] != "blocked":
                report["status"] = "passed" if report["passed"] else failure or "failed"
            report["finished_at_utc"] = _now()
            write_json(target / "run.json", report)
    return report
