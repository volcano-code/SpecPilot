"""Read-only gates for a cloud job in the engine's actual Python environment."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess

from . import __version__
from .integrations.sglang import load_engine_config
from .launcher import BRIDGE_ENV, prepare_bridge_config
from .rounds import strict_json_loads

PROBE_MARKER = "SPECPILOT_CLOUD_PROBE="
PROBE_TIMEOUT_S = 50

# Pass paths as argv, never interpolate a path into executable Python source.
# An unsupported interpreter still returns a diagnosis without importing code
# whose syntax or standard-library features may require Python 3.11.
_PROBE_CODE = '''
import json
import sys
import importlib.metadata
result = {"python_executable": sys.executable,
          "python_version": list(sys.version_info[:3]),
          "specpilot_version": None, "environment": None, "api_probe": None,
          "tokenizer_versions": {}}
for package in ("transformers", "tokenizers"):
    try:
        result["tokenizer_versions"][package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        result["tokenizer_versions"][package] = None
if sys.version_info >= (3, 11):
    try:
        import specpilot
        from specpilot.environment import diagnose
        from specpilot.integrations.sglang import probe_installed_api
        result["specpilot_version"] = specpilot.__version__
        result["environment"] = diagnose(sys.argv[1], probe_torch=True)
        result["api_probe"] = probe_installed_api()
    except Exception as exc:
        result["probe_error_type"] = type(exc).__name__
print("SPECPILOT_CLOUD_PROBE=" + json.dumps(result, allow_nan=False))
'''


def _object(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def preflight(config_path: str, *, mode: str,
              bridge_config_path: str | None = None, workdir: str = ".") -> dict:
    """Inspect a single-device job without starting, installing or patching it.

    Invalid job inputs raise ``ValueError`` before probing. Interpreter failures
    are retained as blocked results. ``ready`` means these prerequisite checks
    passed, never that a model fits, kernels work, or inference has occurred.
    Environment variables remain inherited for CUDA visibility and ordinary
    package discovery, except that an unrelated bridge is explicitly disabled.
    Their values and raw subprocess output are not added to this report.
    """
    if mode not in {"target", "static", "adaptive"}:
        raise ValueError("Cloud mode must be target, static or adaptive")
    config = load_engine_config(config_path)
    bridge = prepare_bridge_config(config, mode, bridge_config_path)
    directory = Path(workdir).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError("Cloud preflight workdir must be an existing directory")

    report = {
        "schema_version": 1, "specpilot_version": __version__,
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "current_host_engine_interpreter_prerequisites",
        "status": "blocked", "ready": False, "checks": [], "blockers": [],
        "warnings": [], "environment": None, "api_probe": None,
        "requested_python_executable": config["python_executable"],
        "observed_python_executable": None,
        "observed_specpilot_version": None,
        "mode": mode, "bridge_mode": bridge["mode"] if bridge else None,
        "inherited_bridge_environment_cleared": True,
        "model_access_verified": False, "model_memory_fit_verified": False,
        "sglang_kernels_verified": False, "gpu_model_execution_verified": False,
        "dependencies_installed": False, "model_download_started": False,
    }

    def check(name: str, passed: bool, detail: str) -> None:
        report["checks"].append({"name": name, "passed": bool(passed), "detail": detail})
        if not passed:
            report["blockers"].append(f"{name}: {detail}")

    revision_fields = ["model_revision"]
    if mode != "target":
        revision_fields.append("draft_model_revision")
    for field in revision_fields:
        value = config.get(field)
        if not isinstance(value, str) or re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", value) is None:
            report["warnings"].append(
                f"{field} is not an immutable commit SHA; pin the actual model revision before formal comparisons.")
    report["warnings"].append(
        "Model access, downloads, memory fit and SGLang CUDA kernels require an actual model launch and inference; they are not verified by preflight.")

    child_environment = dict(os.environ)
    child_environment.pop(BRIDGE_ENV, None)
    argv = [config["python_executable"], "-c", _PROBE_CODE, str(directory)]
    try:
        completed = subprocess.run(argv, capture_output=True, text=True,
                                   timeout=PROBE_TIMEOUT_S, check=False, env=child_environment)
    except subprocess.TimeoutExpired:
        check("engine_interpreter_probe", False,
              f"The engine Python probe exceeded {PROBE_TIMEOUT_S} seconds.")
        return report
    except OSError as exc:
        check("engine_interpreter_probe", False,
              f"The engine Python could not be executed ({type(exc).__name__}).")
        return report
    if completed.returncode:
        report["probe_exit_code"] = completed.returncode
        check("engine_interpreter_probe", False,
              "The engine Python probe failed; verify Python and SpecPilot in that interpreter.")
        return report
    try:
        lines = [line[len(PROBE_MARKER):] for line in completed.stdout.splitlines()
                 if line.startswith(PROBE_MARKER)]
        if len(lines) != 1:
            raise ValueError("Expected exactly one probe result marker")
        result = strict_json_loads(lines[0])
        if not isinstance(result, dict):
            raise ValueError("Expected a probe result object")
        version = result.get("python_version")
        if (not isinstance(version, list) or len(version) != 3
                or any(type(value) is not int or value < 0 for value in version)
                or not isinstance(result.get("python_executable"), str)
                or not result["python_executable"]):
            raise ValueError("Incomplete interpreter identity")
    except (ValueError, TypeError, AttributeError):
        check("engine_interpreter_probe", False,
              "The engine Python returned an invalid or ambiguous structured probe result.")
        return report

    report["observed_python_executable"] = result["python_executable"]
    report["observed_specpilot_version"] = result.get("specpilot_version")
    report["tokenizer_versions"] = result.get("tokenizer_versions", {})
    check("engine_interpreter_probe", "probe_error_type" not in result,
          "The engine Python returned a structured result."
          if "probe_error_type" not in result else
          "The engine Python could not complete its SpecPilot diagnostics.")
    check("python_version", tuple(version) >= (3, 11),
          f"Python {'.'.join(str(value) for value in version)}; Python 3.11 or newer is required.")
    check("specpilot_version", result.get("specpilot_version") == __version__,
          f"The engine Python must load the same SpecPilot release ({__version__}) as this job runner.")

    environment, api = _object(result.get("environment")), _object(result.get("api_probe"))
    report["environment"] = environment or None
    report["api_probe"] = api or None
    check("linux_host", _object(environment.get("os")).get("system") == "Linux",
          "This cloud runner requires a Linux host.")
    interpreter = _object(environment.get("python"))
    check("environment_interpreter", interpreter.get("executable") == result["python_executable"]
          and interpreter.get("supported") is True,
          "CUDA and package diagnosis must come from this supported engine interpreter.")
    torch = _object(environment.get("torch"))
    devices = torch.get("gpus")
    device_count = len(devices) if isinstance(devices, list) else 0
    cuda_visible = (environment.get("gpu_ready") is True and torch.get("status") == "ok"
                    and torch.get("cuda_available") is True)
    check("cuda_visible", cuda_visible,
          "PyTorch in the engine interpreter must expose a usable CUDA runtime and device.")
    valid_device = False
    if isinstance(devices, list) and len(devices) == 1 and isinstance(devices[0], dict):
        device = devices[0]
        valid_device = (type(device.get("index")) is int and device["index"] == 0
                        and isinstance(device.get("name"), str) and bool(device["name"].strip())
                        and type(device.get("total_memory_bytes")) is int
                        and device["total_memory_bytes"] > 0)
    check("single_cuda_device", cuda_visible and valid_device,
          f"Exactly one PyTorch-visible CUDA device is required; observed {device_count}. "
          "Select one device with CUDA_VISIBLE_DEVICES on the GPU host when needed.")
    expected_version = config["sglang_version"]
    api_matches = (api.get("installed") is True
                   and api.get("version_matches_reference") is True
                   and api.get("version") == expected_version
                   and api.get("reference_version") == expected_version
                   and environment.get("sglang_version") == expected_version)
    check("sglang_version", api_matches,
          f"The engine interpreter must contain the pinned SGLang {expected_version} release.")
    check("sglang_launch_api", api.get("launch_graph_fields_match") is True,
          "Installed SGLang must expose the launch and decode-graph fields used by this profile.")
    if mode == "adaptive":
        check("sglang_adaptive_api", api.get("adaptive_protocol_matches") is True,
              "Adaptive mode requires the pinned controller protocol.")
    if bridge is not None:
        check("bridge_source_patch", _object(api.get("bridge_source_patch")).get("state") == "applied",
              "The explicit bridge requires the exact applied source patch; inspect/apply it before running the job.")
    report["ready"] = not report["blockers"]
    report["status"] = "ready" if report["ready"] else "blocked"
    return report
