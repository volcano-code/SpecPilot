"""Modern SGLang v0.5.23 Target-only adapter.

Separate from the legacy v0.5.22 worker bridge. Requires locally staged model
assets; performs bounded startup/HTTP checks; retains success and failure
evidence. Never installs packages, downloads weights, or applies source patches.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .compatibility import load_compatibility_manifest, manifest_sha256
from .io import write_json


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_target_command(
    manifest_path: str,
    model_path: str,
    *,
    host: str = "127.0.0.1",
    port: int = 30000,
    python_executable: str = sys.executable,
) -> list[str]:
    """Build the pinned one-request NVIDIA NVFP4 Target-only launch argv."""
    profile = load_compatibility_manifest(manifest_path)
    if profile["method"]["name"] != "target_only":
        raise ValueError("Phase 1 adapter currently supports target_only only; MTP is a later gate")
    model = Path(model_path).expanduser().resolve()
    if not model.is_dir():
        raise ValueError("Model path must be an existing local directory; this adapter never downloads weights")
    if not host or any(ord(c) < 33 for c in host) or "/" in host:
        raise ValueError("host must be a hostname or IP address")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port must be an integer in [1, 65535]")
    if not python_executable:
        raise ValueError("python_executable must be nonempty")
    execution = profile["execution"]
    if execution["max_running_requests"] != 1 or execution["cuda_graph_max_bs_decode"] != 1:
        raise ValueError("The validated RTX 5090 recipe is single-request with decode graph batch size 1")
    if execution["kv_cache_dtype"] != "fp8_e4m3" or execution["attention_backend"] != "flashinfer":
        raise ValueError("The pinned RTX 5090 recipe requires fp8_e4m3 KV and FlashInfer")
    # Flags follow the pinned v0.5.23 Qwen3.8 cookbook. Context and chunk
    # bounds are SpecPilot smoke limits, not upstream performance measurements.
    return [
        python_executable, "-m", "sglang.launch_server",
        "--trust-remote-code",
        "--model-path", str(model),
        "--kv-cache-dtype", execution["kv_cache_dtype"],
        "--mem-fraction-static", str(execution["mem_fraction_static"]),
        "--attention-backend", execution["attention_backend"],
        "--max-running-requests", str(execution["max_running_requests"]),
        "--cuda-graph-max-bs-decode", str(execution["cuda_graph_max_bs_decode"]),
        "--reasoning-parser", "qwen3",
        "--tool-call-parser", "qwen3_coder",
        "--context-length", str(execution["context_length"]),
        "--chunked-prefill-size", str(execution["chunked_prefill_size"]),
        "--host", host, "--port", str(port),
    ]


def preflight_target(
    manifest_path: str,
    model_path: str,
    *,
    python_executable: str = sys.executable,
    probe_gpu: bool = True,
) -> dict:
    """Check local assets, exact installed package metadata and optional CUDA identity.

    A ready result is prerequisite evidence only; it never implies model execution.
    """
    profile = load_compatibility_manifest(manifest_path)
    if profile["method"]["name"] != "target_only":
        raise ValueError("Phase 1 adapter currently supports target_only only")
    model = Path(model_path).expanduser().resolve()
    checks: list[dict] = []

    def add(name: str, passed: bool, observed: object, expected: object) -> None:
        checks.append({"name": name, "passed": bool(passed),
                       "observed": observed, "expected": expected})

    py_ok = (sys.version_info >= tuple(profile["python"]["min"])
             and sys.version_info < tuple(profile["python"]["max_exclusive"]))
    add("python_version", py_ok, list(sys.version_info[:3]), profile["python"])
    executable = Path(python_executable).expanduser().resolve()
    add("python_executable", executable.is_file(), str(executable), "existing interpreter file")
    versions = {}
    for package, expected in profile["packages"].items():
        observed = _distribution_version(package)
        versions[package] = observed
        add("package:" + package, observed == expected, observed, expected)
    model_ok = model.is_dir() and any(model.iterdir())
    add("local_model_directory", model_ok, str(model), "nonempty local directory")
    gpu_report = None
    if probe_gpu:
        from .environment import diagnose
        gpu_report = diagnose(str(model), probe_torch=True)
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
        "schema_version": 1, "adapter": "phase1-target-only",
        "profile_id": profile["profile_id"], "manifest_sha256": manifest_sha256(profile),
        "observed_at_utc": _now(), "status": "ready" if ready else "blocked",
        "ready": ready, "checks": checks, "installed_packages": versions,
        "gpu_diagnostic": gpu_report, "model_execution_verified": False,
        "source_integrity_verified": False, "performance_claims_allowed": False,
    }


def _http_json(url: str, *, timeout_s: float, payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method="GET" if data is None else "POST")
    with urlopen(request, timeout=timeout_s) as response:
        raw = response.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError("HTTP response exceeded 4 MiB evidence limit")
        parsed = json.loads(raw.decode("utf-8")) if raw else {}
        if not isinstance(parsed, dict):
            raise ValueError("HTTP JSON response must be an object")
        return response.status, parsed


def _wait_ready(base_url: str, process: subprocess.Popen, timeout_s: float) -> dict:
    deadline = time.monotonic() + timeout_s
    last_error = "not checked"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"SGLang exited before readiness (exit={process.returncode})")
        try:
            status, _ = _http_json(base_url + "/health", timeout_s=3)
            if status == 200:
                info_status, info = _http_json(base_url + "/server_info", timeout_s=5)
                if info_status == 200:
                    return {"health_status": status, "server_info_status": info_status,
                            "server_info": info}
            last_error = f"unexpected HTTP status {status}"
        except (OSError, ValueError, HTTPError, URLError, TimeoutError) as exc:
            last_error = type(exc).__name__
        time.sleep(2)
    raise TimeoutError(f"SGLang readiness deadline exceeded; last probe: {last_error}")


def _stop(process: subprocess.Popen, timeout_s: float) -> dict:
    if process.poll() is not None:
        return {"method": "already_exited", "forced": False, "exit_code": process.returncode}
    process.terminate()
    try:
        code = process.wait(timeout=timeout_s)
        return {"method": "sigterm", "forced": False, "exit_code": code}
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        code = process.wait(timeout=10)
        return {"method": "forced_kill", "forced": True, "exit_code": code}


def run_target_server(
    manifest_path: str,
    model_path: str,
    output_dir: str,
    *,
    host: str = "127.0.0.1",
    port: int = 30000,
    startup_timeout_s: float = 900,
    request_timeout_s: float = 60,
    shutdown_timeout_s: float = 40,
    probe_gpu: bool = True,
) -> dict:
    """Start one local Target-only server, prove one completion, then stop it."""
    for name, value in (("startup_timeout_s", startup_timeout_s),
                        ("request_timeout_s", request_timeout_s),
                        ("shutdown_timeout_s", shutdown_timeout_s)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"{name} must be positive")
    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise ValueError("Output directory must be empty to preserve prior evidence")
    preflight = preflight_target(manifest_path, model_path, probe_gpu=probe_gpu)
    if not preflight["ready"]:
        report = {"schema_version": 1, "status": "blocked", "passed": False,
                  "preflight": preflight, "model_execution_verified": False,
                  "performance_claims_allowed": False, "recorded_at_utc": _now()}
        write_json(target / "run.json", report)
        return report
    profile = load_compatibility_manifest(manifest_path)
    command = build_target_command(manifest_path, model_path, host=host, port=port)
    base_url = f"http://{host}:{port}"
    report = {
        "schema_version": 1, "adapter": "phase1-target-only",
        "profile_id": profile["profile_id"], "manifest_sha256": manifest_sha256(profile),
        "model_path": str(Path(model_path).expanduser().resolve()),
        "command": command, "started_at_utc": _now(), "finished_at_utc": None,
        "preflight": preflight, "health": None, "server_info": None,
        "inference": None, "shutdown": None, "model_execution_verified": False,
        "performance_claims_allowed": False, "status": "running",
    }
    process = None
    try:
        with (target / "server.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=(os.name == "posix"), close_fds=True)
            ready = _wait_ready(base_url, process, startup_timeout_s)
            report["health"] = {"status": ready["health_status"]}
            report["server_info"] = ready["server_info"]
            status, response = _http_json(
                base_url + "/v1/chat/completions", timeout_s=request_timeout_s,
                payload={"model": str(Path(model_path).expanduser().resolve()),
                         "messages": [{"role": "user", "content": "Reply with the single word OK."}],
                         "temperature": 0, "max_tokens": 8, "stream": False},
            )
            choices = response.get("choices")
            if status != 200 or not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise RuntimeError("OpenAI-compatible completion response is incomplete")
            message = choices[0].get("message")
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise RuntimeError("Completion response contains no assistant text")
            report["inference"] = {
                "http_status": status, "finish_reason": choices[0].get("finish_reason"),
                "response_text_sha256": hashlib.sha256(message["content"].encode("utf-8")).hexdigest(),
                "response_text_length": len(message["content"]),
            }
            report["model_execution_verified"] = True
            report["status"] = "passed"
    except BaseException as exc:
        report["error_type"] = type(exc).__name__
        report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
    finally:
        if process is not None:
            try:
                report["shutdown"] = _stop(process, shutdown_timeout_s)
            except BaseException as exc:
                report["cleanup_error_type"] = type(exc).__name__
                report["status"] = "failed"
        report["finished_at_utc"] = _now()
        report["engine_exit_code"] = process.returncode if process is not None else None
        report["passed"] = (
            report["status"] == "passed"
            and report.get("model_execution_verified") is True
            and isinstance(report.get("shutdown"), dict)
            and report["shutdown"].get("forced") is False
            and report.get("engine_exit_code") in (0, -signal.SIGTERM)
        )
        report["performance_claims_allowed"] = False
        write_json(target / "run.json", report)
    return report
