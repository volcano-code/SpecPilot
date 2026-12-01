"""Read-only host diagnostics; no dependency is installed or GPU assumed."""

from __future__ import annotations

import csv
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone


def _ram_info() -> dict:
    result: dict = {"host_total_bytes": None, "host_available_bytes": None,
                    "cgroup_limit_bytes": None}
    try:
        entries = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            entries[key] = int(value.strip().split()[0]) * 1024
        result.update(host_total_bytes=entries.get("MemTotal"),
                      host_available_bytes=entries.get("MemAvailable"))
    except (OSError, ValueError, IndexError):
        try:
            result["host_total_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, ValueError, OSError):
            pass
    for location in ("/sys/fs/cgroup/memory.max",
                     "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(location).read_text().strip()
            if raw != "max":
                limit = int(raw)
                total = result["host_total_bytes"]
                if limit > 0 and (total is None or limit < total):
                    result["cgroup_limit_bytes"] = limit
            break
        except (OSError, ValueError):
            continue
    return result


def _probe_nvidia(timeout_s: float = 10) -> dict:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"status": "not_found", "gpus": [],
                "reason": "nvidia-smi is not available in this execution environment."}
    argv = [executable, "--query-gpu=index,name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits"]
    try:
        completed = subprocess.run(argv, capture_output=True, text=True,
                                   timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "gpus": [], "reason": "nvidia-smi timed out."}
    except OSError as exc:
        return {"status": "error", "gpus": [], "reason": str(exc)}
    if completed.returncode:
        return {"status": "error", "gpus": [],
                "reason": completed.stderr.strip()[:1000] or "nvidia-smi failed."}
    devices = []
    try:
        for row in csv.reader(io.StringIO(completed.stdout)):
            if not row:
                continue
            if len(row) != 5:
                raise ValueError("Unexpected nvidia-smi CSV columns.")
            index, name, total, free, driver = (v.strip() for v in row)
            gpu_index, total_mib, free_mib = int(index), float(total), float(free)
            if (gpu_index < 0 or not all(math.isfinite(v) for v in (total_mib, free_mib))
                    or total_mib <= 0 or not 0 <= free_mib <= total_mib):
                raise ValueError("Invalid nvidia-smi GPU memory or index value.")
            devices.append({"index": gpu_index, "name": name,
                            "memory_total_mib": total_mib,
                            "memory_free_mib": free_mib, "driver_version": driver})
    except ValueError as exc:
        return {"status": "invalid_output", "gpus": [], "reason": str(exc)}
    return {"status": "ok" if devices else "no_devices", "gpus": devices,
            "reason": None if devices else "No NVIDIA GPU was reported."}


_TORCH_PROBE = '''
import json
import torch
available = bool(torch.cuda.is_available())
devices = []
if available:
    for index in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(index)
        devices.append({"index": index, "name": p.name, "total_memory_bytes": p.total_memory,
                        "compute_capability": list(torch.cuda.get_device_capability(index))})
print("SPECPILOT_TORCH=" + json.dumps({"status": "ok", "version": torch.__version__,
    "cuda_runtime": torch.version.cuda, "cuda_available": available, "gpus": devices}))
'''


def _probe_torch(timeout_s: float = 20) -> dict:
    # Importing torch may load CUDA libraries or hang; isolate it from the CLI.
    try:
        installed = importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        installed = False
    if not installed:
        return {"status": "not_installed", "cuda_available": False, "gpus": [],
                "reason": "PyTorch is not installed in this Python environment."}
    try:
        completed = subprocess.run([sys.executable, "-c", _TORCH_PROBE],
                                   capture_output=True, text=True, timeout=timeout_s,
                                   check=False)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "cuda_available": False, "gpus": [],
                "reason": "PyTorch CUDA probe timed out."}
    except OSError as exc:
        return {"status": "error", "cuda_available": False, "gpus": [], "reason": str(exc)}
    if completed.returncode == 0:
        for line in reversed(completed.stdout.splitlines()):
            if line.startswith("SPECPILOT_TORCH="):
                try:
                    result = json.loads(line.split("=", 1)[1])
                    if isinstance(result, dict) and isinstance(result.get("cuda_available"), bool):
                        result["reason"] = (None if result["cuda_available"] else
                                            "PyTorch cannot access a CUDA device.")
                        return result
                except json.JSONDecodeError:
                    pass
    return {"status": "error", "cuda_available": False, "gpus": [],
            "reason": completed.stderr.strip()[:1000] or "PyTorch probe returned invalid output."}


def diagnose(workdir: str | os.PathLike = ".", probe_torch: bool = True) -> dict:
    """Inspect this host, never the user's remote machine by implication.

    ``gpu_ready`` means a device is visible to this Python's CUDA runtime. It
    does not certify an SGLang kernel, model, CUDA graph, or benchmark result.
    Set ``probe_torch=False`` to skip even the isolated optional import.
    """
    if not isinstance(probe_torch, bool):
        raise ValueError("probe_torch must be a boolean")
    root = Path(workdir).expanduser().resolve()
    try:
        disk = shutil.disk_usage(root)
        disk_result = {"path": str(root), "total_bytes": disk.total,
                       "used_bytes": disk.used, "free_bytes": disk.free}
    except OSError as exc:
        disk_result = {"path": str(root), "error": str(exc)}
    nvidia = _probe_nvidia()
    torch = (_probe_torch() if probe_torch else
             {"status": "skipped", "cuda_available": False, "gpus": [],
              "reason": "PyTorch CUDA probe was explicitly skipped."})
    ready = bool(torch.get("status") == "ok" and torch.get("cuda_available")
                 and torch.get("gpus"))
    try:
        sglang_version = importlib.metadata.version("sglang")
    except importlib.metadata.PackageNotFoundError:
        sglang_version = None
    return {
        "schema_version": 1,
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "current_execution_environment",
        "os": {"system": platform.system(), "release": platform.release(),
               "machine": platform.machine()},
        "cpu": {"logical_count": os.cpu_count(), "processor": platform.processor()},
        "ram": _ram_info(), "disk": disk_result,
        "python": {"version": platform.python_version(), "executable": sys.executable,
                   "supported": sys.version_info >= (3, 11)},
        "nvidia_smi": nvidia, "torch": torch, "sglang_version": sglang_version,
        "gpu_ready": ready,
        "reason": ("CUDA device visible to PyTorch; SGLang model execution remains unverified."
                   if ready else (torch.get("reason") or "A usable CUDA device has not been verified.")),
        "sglang_model_execution_verified": False,
    }
