"""Version-bound SGLang launch planning, source inspection and HTTP smoke test.

No imports of torch or SGLang are necessary for this module. Launch planning
does not start a process, download checkpoints, or modify an engine install.
``adaptive`` selects SGLang's native policy, not SpecPilot's learned policy.
"""

from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

REFERENCE_VERSION = "0.5.22"
CANDIDATE_STEPS = [1, 3, 5]
POLICY_METHODS = {
    "candidate_steps", "set_cuda_graph_bs", "get_steps_for_batch",
    "on_verify_complete", "cuda_graph_bs_for_step",
}


class ConfigError(ValueError):
    """An engine profile cannot produce the declared experiment safely."""


def _integer(name: str, value, minimum: int = 1, maximum: int | None = None) -> int:
    if (isinstance(value, bool) or not isinstance(value, int) or value < minimum
            or (maximum is not None and value > maximum)):
        raise ConfigError(f"{name} must be an integer in [{minimum}, {maximum or 'unbounded'}]")
    return value


def _finite(name: str, value, minimum: float, maximum: float) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not minimum <= value <= maximum):
        raise ConfigError(f"{name} must be a finite number in [{minimum}, {maximum}]")
    return float(value)


def _string(name: str, value) -> str:
    if (not isinstance(value, str) or not value.strip() or value.startswith("-")
            or any(ord(c) < 32 for c in value)):
        raise ConfigError(f"{name} must be a nonempty string without control characters")
    return value


def _json_object(path: Path) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ConfigError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def bad_constant(value):
        raise ConfigError(f"JSON contains a non-finite value: {value}")

    try:
        parsed = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                            parse_constant=bad_constant)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot read JSON config {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ConfigError(f"Config {path} must be a JSON object")
    return parsed


def _validate_adaptive_config(path: Path, expected_steps: list[int]) -> dict:
    config = _json_object(path)
    knobs = {"ema_alpha", "update_interval", "warmup_batches", "down_hysteresis",
             "up_hysteresis", "ceiling_coeff"}
    slots = []
    for key, value in config.items():
        if key.isdigit():
            batch = _integer("adaptive batch slot", int(key))
            if str(batch) != key:
                raise ConfigError("Adaptive batch slot keys must use canonical decimal spelling")
            if not isinstance(value, dict):
                raise ConfigError("Adaptive batch slot must be a JSON object")
            if set(value) - knobs - {"candidate_steps"}:
                raise ConfigError("Unknown adaptive batch-slot setting")
            steps = value.get("candidate_steps")
            if (not isinstance(steps, list) or steps != expected_steps
                    or any(type(s) is not int for s in steps)):
                raise ConfigError(f"Every adaptive slot must use candidate_steps={expected_steps}")
            slots.append(batch)
            _validate_adaptive_knobs(value)
        elif key not in knobs:
            raise ConfigError(f"Unknown adaptive setting: {key}")
    if not slots or min(slots) != 1:
        raise ConfigError("Adaptive config needs a batch slot '1'")
    _validate_adaptive_knobs(config)
    return config


def _validate_adaptive_knobs(config: dict) -> None:
    for key in ("update_interval", "warmup_batches"):
        if key in config:
            _integer(key, config[key], 1 if key == "update_interval" else 0)
    if "ema_alpha" in config:
        _finite("ema_alpha", config["ema_alpha"], 0.000001, 1)
    for key in ("down_hysteresis", "up_hysteresis", "ceiling_coeff"):
        if key in config:
            _finite(key, config[key], -100 if key != "ceiling_coeff" else 0, 100)


def load_engine_config(path: str | os.PathLike) -> dict:
    """Validate a release-1 profile and resolve its adaptive path absolutely.

    Strict fields prevent misspelled settings from silently changing a
    benchmark. Total input/output limits refer to tokenized requests. The
    scheduler's max_total_tokens is a shared pool cap, not a per-request cap.
    """
    config_path = Path(path).expanduser().resolve()
    config = _json_object(config_path)
    required = {
        "schema_version", "sglang_version", "python_executable", "model_path",
        "draft_model_path", "served_model_name", "dtype", "kv_cache_dtype",
        "context_length", "max_input_tokens", "max_output_tokens",
        "max_running_requests", "max_total_tokens", "mem_fraction_static",
        "chunked_prefill_size", "cuda_graph_backend", "cuda_graph_bs",
        "cuda_graph_max_bs", "candidate_steps", "initial_steps", "eagle_topk",
        "tensor_parallel_size", "adaptive_config", "host", "port",
    }
    optional = {"model_revision", "draft_model_revision", "disable_overlap_schedule"}
    missing = required - config.keys()
    unknown = config.keys() - required - optional
    if missing or unknown:
        raise ConfigError(f"Config fields: missing={sorted(missing)}, unknown={sorted(unknown)}")
    _integer("schema_version", config["schema_version"], 1, 1)
    if config["sglang_version"] != REFERENCE_VERSION:
        raise ConfigError(f"This release targets SGLang {REFERENCE_VERSION}; revalidate before changing it")
    for key in ("python_executable", "model_path", "draft_model_path",
                "served_model_name", "adaptive_config", "host"):
        _string(key, config[key])
    for key in ("model_revision", "draft_model_revision"):
        if config.get(key) is not None:
            _string(key, config[key])
    config.setdefault("disable_overlap_schedule", False)
    if not isinstance(config["disable_overlap_schedule"], bool):
        raise ConfigError("disable_overlap_schedule must be boolean")
    for key in ("dtype", "kv_cache_dtype"):
        if config[key] != "bfloat16":
            raise ConfigError(f"Release-1 comparisons require {key}='bfloat16'")
    for key in ("context_length", "max_input_tokens", "max_output_tokens",
                "max_running_requests", "max_total_tokens", "chunked_prefill_size"):
        _integer(key, config[key])
    _integer("port", config["port"], 1, 65535)
    _integer("tensor_parallel_size", config["tensor_parallel_size"], 1, 1)
    _integer("eagle_topk", config["eagle_topk"], 1, 1)
    _finite("mem_fraction_static", config["mem_fraction_static"], 0.01, 0.95)
    if config["max_input_tokens"] + config["max_output_tokens"] > config["context_length"]:
        raise ConfigError("max_input_tokens + max_output_tokens must not exceed context_length")
    if config["max_total_tokens"] < config["context_length"]:
        raise ConfigError("max_total_tokens must accommodate one full context")
    if config["chunked_prefill_size"] > config["max_total_tokens"]:
        raise ConfigError("chunked_prefill_size must not exceed the token pool cap")
    candidates = config["candidate_steps"]
    if (not isinstance(candidates, list) or candidates != CANDIDATE_STEPS
            or any(type(s) is not int for s in candidates)):
        raise ConfigError("Release-1 candidate_steps must be [1, 3, 5]")
    _integer("initial_steps", config["initial_steps"])
    if config["initial_steps"] not in candidates:
        raise ConfigError("initial_steps must belong to candidate_steps")
    graph_bs = config["cuda_graph_bs"]
    if not isinstance(graph_bs, list):
        raise ConfigError("cuda_graph_bs must be a list")
    for batch in graph_bs:
        _integer("cuda_graph_bs entry", batch)
    _integer("cuda_graph_max_bs", config["cuda_graph_max_bs"], 0)
    if config["cuda_graph_backend"] == "full":
        if not graph_bs or graph_bs != sorted(set(graph_bs)) or graph_bs[0] != 1:
            raise ConfigError("Full decode graphs require sorted, unique cuda_graph_bs starting at 1")
        if graph_bs[-1] != config["cuda_graph_max_bs"]:
            raise ConfigError("cuda_graph_max_bs must equal the largest explicit capture batch")
        if graph_bs[-1] != config["max_running_requests"]:
            raise ConfigError("Capture batches must cover max_running_requests exactly in this profile")
    elif config["cuda_graph_backend"] == "disabled":
        if graph_bs or config["cuda_graph_max_bs"] != 0:
            raise ConfigError("Disabled graphs require cuda_graph_bs=[] and cuda_graph_max_bs=0")
    else:
        raise ConfigError("cuda_graph_backend must be 'full' or 'disabled'")
    adaptive_path = Path(config["adaptive_config"]).expanduser()
    if not adaptive_path.is_absolute():
        adaptive_path = config_path.parent / adaptive_path
    config["adaptive_config"] = str(adaptive_path.resolve())
    _validate_adaptive_config(adaptive_path, candidates)
    return config


def validate_request_budget(config: dict, input_tokens: int, output_tokens: int,
                            batch_size: int = 1) -> None:
    """Validate actual token counts after tokenization, before a controlled run.

    Capacity is checked for a batch intended to be simultaneously resident.
    A server may queue larger offered workloads, but those cannot be described
    as a fixed resident batch under this profile.
    """
    _integer("input_tokens", input_tokens)
    _integer("output_tokens", output_tokens)
    _integer("batch_size", batch_size)
    if input_tokens > config["max_input_tokens"] or output_tokens > config["max_output_tokens"]:
        raise ConfigError("Actual request token counts exceed the experiment profile limits")
    if input_tokens + output_tokens > config["context_length"]:
        raise ConfigError("Input plus output tokens exceed context_length")
    if batch_size > config["max_running_requests"]:
        raise ConfigError("Requested resident batch exceeds max_running_requests")
    if batch_size * (input_tokens + output_tokens) > config["max_total_tokens"]:
        raise ConfigError("Requested resident batch exceeds the configured total token pool cap")


def build_launch_command(config_path: str | os.PathLike, mode: str,
                         step: int | None = None) -> list[str]:
    """Return argv for target-only, fixed EAGLE3, or SGLang native adaptive.

    A custom policy uses these same adaptive runtime states with an explicit
    bridge config supplied through SpecPilot's launcher. This argv alone never
    asserts that a worker bridge is installed or enabled.
    """
    if mode not in {"target", "static", "adaptive"}:
        raise ConfigError("mode must be target, static, or adaptive (native SGLang policy)")
    config = load_engine_config(config_path)
    if step is not None:
        _integer("step", step)
        if mode != "static" or step not in config["candidate_steps"]:
            raise ConfigError("step can only select a static candidate from [1, 3, 5]")
    argv = [config["python_executable"], "-m", "sglang.launch_server"]
    mapping = {
        "model_path": "--model-path", "served_model_name": "--served-model-name",
        "dtype": "--dtype", "kv_cache_dtype": "--kv-cache-dtype",
        "context_length": "--context-length", "max_running_requests": "--max-running-requests",
        "max_total_tokens": "--max-total-tokens", "mem_fraction_static": "--mem-fraction-static",
        "chunked_prefill_size": "--chunked-prefill-size", "host": "--host", "port": "--port",
        "tensor_parallel_size": "--tp-size",
    }
    for key, flag in mapping.items():
        argv.extend([flag, str(config[key])])
    if config["disable_overlap_schedule"]:
        argv.append("--disable-overlap-schedule")
    if config.get("model_revision") is not None:
        argv.extend(["--revision", config["model_revision"]])
    argv.extend(["--cuda-graph-backend-decode", config["cuda_graph_backend"],
                 "--cuda-graph-backend-prefill", "disabled"])
    if config["cuda_graph_backend"] == "full":
        argv.extend(["--cuda-graph-max-bs-decode", str(config["cuda_graph_max_bs"]),
                     "--cuda-graph-bs-decode", *map(str, config["cuda_graph_bs"])])
    if mode != "target":
        steps = step if step is not None else config["initial_steps"]
        argv.extend(["--speculative-algorithm", "EAGLE3",
                     "--speculative-draft-model-path", config["draft_model_path"],
                     "--speculative-eagle-topk", "1", "--speculative-num-steps", str(steps),
                     "--speculative-num-draft-tokens", str(steps + 1)])
        if config.get("draft_model_revision") is not None:
            argv.extend(["--speculative-draft-model-revision", config["draft_model_revision"]])
        if mode == "adaptive":
            argv.extend(["--speculative-adaptive", "--speculative-adaptive-config",
                         config["adaptive_config"]])
    return argv


def _class_methods(source: str, class_name: str) -> set[str]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {child.name for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return set()


def _protocol_signature_issues(source: str) -> list[str]:
    expected = {
        "candidate_steps": ["self"], "set_cuda_graph_bs": ["self", "cuda_graph_bs"],
        "get_steps_for_batch": ["self", "batch_size"],
        "on_verify_complete": ["self", "num_correct_drafts_per_req", "batch_size"],
        "cuda_graph_bs_for_step": ["self", "step"],
    }
    issues = []
    for node in ast.parse(source).body:
        if not isinstance(node, ast.ClassDef) or node.name != "AdaptiveSpecPolicy":
            continue
        methods = {child.name: child for child in node.body
                   if isinstance(child, ast.FunctionDef)}
        for name, names in expected.items():
            method = methods.get(name)
            if method is None:
                issues.append(f"missing method: {name}")
                continue
            actual = [a.arg for a in method.args.posonlyargs + method.args.args]
            if actual != names or method.args.vararg or method.args.kwarg or method.args.kwonlyargs:
                issues.append(f"signature mismatch: {name}")
        return issues
    return ["missing class: AdaptiveSpecPolicy"]


def probe_installed_api() -> dict:
    """Inspect installed Python source without importing SGLang/CUDA modules."""
    result = {"reference_version": REFERENCE_VERSION, "installed": False,
              "version": None, "version_matches_reference": False,
              "adaptive_protocol_matches": False, "missing_methods": sorted(POLICY_METHODS),
              "launch_graph_fields_match": False, "profile_source_compatible": False,
              "custom_policy_runtime_integrated": False,
              "bridge_source_patch": None,
              "gpu_execution_verified": False}
    try:
        version = importlib.metadata.version("sglang")
        spec = importlib.util.find_spec("sglang")
    except (importlib.metadata.PackageNotFoundError, ImportError, ValueError):
        result["reason"] = "SGLang is not installed in this Python environment."
        return result
    result.update(installed=True, version=version,
                  version_matches_reference=version == REFERENCE_VERSION)
    if spec is None or spec.origin is None:
        result["reason"] = "SGLang package source could not be located."
        return result
    root = Path(spec.origin).parent
    from .sglang_patch import inspect_patch
    try:
        result["bridge_source_patch"] = inspect_patch(root)
    except (OSError, ValueError) as exc:
        result["bridge_source_patch"] = {"state": "unavailable", "reason": str(exc)}
    result["custom_policy_runtime_integrated"] = (
        result["version_matches_reference"] and result["bridge_source_patch"].get("state") == "applied")
    path = root / "srt/speculative/adaptive_runtime_state.py"
    try:
        source = path.read_text(encoding="utf-8")
        methods = _class_methods(source, "AdaptiveSpecPolicy")
        signature_issues = _protocol_signature_issues(source)
    except (OSError, SyntaxError) as exc:
        result["reason"] = f"Cannot inspect adaptive protocol: {exc}"
        return result
    missing = sorted(POLICY_METHODS - methods)
    result.update(adaptive_protocol_matches=not missing and not signature_issues,
                  missing_methods=missing, signature_issues=signature_issues,
                  inspected_source=str(path))
    field_path = root / "srt/arg_groups/fields/exec_.py"
    try:
        graph_source = field_path.read_text(encoding="utf-8")
        fields = {node.target.id for node in ast.walk(ast.parse(graph_source))
                  if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)}
        expected = {"cuda_graph_backend_decode", "cuda_graph_max_bs_decode", "cuda_graph_bs_decode"}
        result["launch_graph_fields_match"] = expected <= fields
    except (OSError, SyntaxError):
        result["launch_graph_fields_match"] = False
    result["profile_source_compatible"] = bool(
        result["version_matches_reference"] and result["adaptive_protocol_matches"]
        and result["launch_graph_fields_match"])
    result["reason"] = (
        "Source protocol inspected. bridge_source_patch reports exact hook installation; GPU execution and policy activation require separate evidence."
        if result["adaptive_protocol_matches"] else
        "Installed adaptive protocol differs from the reference; do not install an adapter.")
    return result


_INFO_FIELDS = {
    "model_path", "served_model_name", "dtype", "kv_cache_dtype", "context_length",
    "max_total_tokens", "max_running_requests", "mem_fraction_static", "tp_size",
    "speculative_algorithm", "speculative_draft_model_path", "speculative_num_steps",
    "speculative_num_draft_tokens", "speculative_eagle_topk", "speculative_adaptive",
    "cuda_graph_bs_decode", "cuda_graph_max_bs_decode", "cuda_graph_backend_decode",
    "revision", "speculative_draft_model_revision", "attention_backend",
    "prefill_attention_backend", "decode_attention_backend", "chunked_prefill_size",
    "disable_overlap_schedule", "disable_cuda_graph_padding",
}


def _base_url(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("base_url must be a string")
    parsed = urlsplit(value)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("base_url must be an HTTP(S) URL without credentials, query, or fragment")
    return value.rstrip("/")


def _http_json(url: str, timeout_s: float, payload: dict | None = None) -> dict:
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    # No credentials are returned in the report or embedded in launch commands.
    key = os.environ.get("SPECPILOT_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    req = Request(url, data=body, headers=headers, method="GET" if body is None else "POST")
    with urlopen(req, timeout=timeout_s) as response:
        raw = response.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError("HTTP JSON response exceeds 2 MiB")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("HTTP response must be a JSON object")
    return result


def _select_info(value: dict) -> dict:
    # v0.5.22 and older endpoints may expose flat, server_args, or namespace
    # records. Copy only useful config fields, never the raw server config.
    selected = {}
    def visit(obj):
        for key, child in obj.items():
            if key in _INFO_FIELDS and key not in selected:
                selected[key] = child
            elif isinstance(child, dict):
                visit(child)
    visit(value)
    return selected


def server_info(base_url: str, timeout_s: float = 10) -> dict:
    """Query /server_info, falling back to the deprecated alias on HTTP 404."""
    base = _base_url(base_url)
    _finite("timeout_s", timeout_s, 0.001, 600)
    endpoint = "/server_info"
    try:
        raw = _http_json(base + endpoint, timeout_s)
    except HTTPError as exc:
        if exc.code != 404:
            raise
        endpoint = "/get_server_info"
        raw = _http_json(base + endpoint, timeout_s)
    config = _select_info(raw)
    algorithm = config.get("speculative_algorithm")
    if config.get("speculative_adaptive") is True:
        mode = "adaptive_engine_policy_unattested"
    elif algorithm:
        mode = "static"
    elif "speculative_algorithm" in config:
        mode = "target"
    else:
        mode = "unknown"
    return {"endpoint": endpoint, "version": raw.get("version"),
            "version_matches_reference": raw.get("version") == REFERENCE_VERSION,
            "observed_mode": mode, "configuration": config,
            "custom_cost_policy_verified": False,
            "policy_identity_note": "Native server-info exposes engine flags, not SpecPilot worker policy identity; match the launch and capture manifests."}


def smoke_http(base_url: str, model: str, timeout_s: float = 30) -> dict:
    """Execute one real short completion and capture sanitized engine identity.

    This checks connectivity and basic response structure. It is neither a
    latency benchmark nor a proof of exactness, adapter activation or speedup.
    A connection failure is data in the returned report, not a fabricated pass.
    """
    base = _base_url(base_url)
    _string("model", model)
    _finite("timeout_s", timeout_s, 0.001, 600)
    started = time.perf_counter()
    report = {"schema_version": 1, "ok": False, "base_url": base, "model": model,
              "server_info": None, "runtime_config": None, "completion": None, "errors": [],
              "kind": "http_smoke", "performance_benchmark": False,
              "custom_cost_policy_verified": False}
    try:
        report["server_info"] = server_info(base, timeout_s)
        report["runtime_config"] = report["server_info"]["configuration"]
    except (OSError, URLError, ValueError) as exc:
        report["errors"].append(f"server_info: {type(exc).__name__}: {exc}")
    payload = {"model": model, "prompt": "Complete the sentence: The capital of France is",
               "max_tokens": 16, "temperature": 0, "stream": False}
    try:
        response = _http_json(base + "/v1/completions", timeout_s, payload)
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("Completion response has no choices")
        text = choices[0].get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Completion has no nonempty text")
        if response.get("model") != model:
            raise ValueError("Response model differs from the requested served model name")
        usage = response.get("usage")
        if not isinstance(usage, dict):
            raise ValueError("Completion response has no usage record")
        completion_tokens = usage.get("completion_tokens")
        if (isinstance(completion_tokens, bool) or not isinstance(completion_tokens, int)
                or not 1 <= completion_tokens <= payload["max_tokens"]):
            raise ValueError("completion_tokens is invalid for this request")
        report["completion"] = {"id": response.get("id"), "model": response.get("model"),
                                "text": text, "finish_reason": choices[0].get("finish_reason"),
                                "usage": usage}
    except (OSError, URLError, ValueError) as exc:
        report["errors"].append(f"completion: {type(exc).__name__}: {exc}")
    report["ok"] = not report["errors"]
    report["elapsed_ms"] = (time.perf_counter() - started) * 1000
    report["provenance"] = {
        "source": "live_http_endpoint", "reference_sglang_version": REFERENCE_VERSION,
        "observed_server_version": (report["server_info"]["version"]
                                    if report["server_info"] else None),
        "engine_round_trace_observed": False,
    }
    report["limitations"] = [
        "A successful HTTP smoke does not establish greedy token equality or sampled-distribution correctness.",
        "The reported startup mode does not prove per-round adaptive state transitions.",
        "Custom cost policy and complete-round observations are not installed by this command.",
    ]
    return report
