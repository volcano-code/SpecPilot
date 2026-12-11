"""Portable, fail-closed cost-model environment contracts.

An identity is a comparison of declared/probed software and hardware settings,
not an attestation of their authenticity. Raw round JSONL remains useful for
offline fitting, but only an intact audited capture-merge sidecar can create a
deployable environment binding. Calibration uses synchronized timing; serving
may deliberately remove that timing without changing the execution identity.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .rounds import finite_number, integer, strict_json_loads

BINDING_VERSION = 1
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_REVISION = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
_IDENTITY_TEXT = (
    "target_model", "target_revision", "draft_model", "draft_revision",
    "sglang_version", "bridge_version", "specpilot_version", "torch_version", "cuda_runtime",
    "gpu_name", "prompt_id_scheme", "feature_history_scope", "execution_profile_scope",
)
_ONE_CAPABILITIES = (
    "tp_size", "pp_size", "dp_size", "attn_dp_size", "attn_cp_size", "dcp_size", "nnodes",
    "num_continuous_decode_steps",
)
_CAPABILITIES = set(_ONE_CAPABILITIES) | {
    "disable_overlap_schedule", "speculative_algorithm", "speculative_eagle_topk",
    "speculative_adaptive", "speculative_use_block_verification", "dtype", "kv_cache_dtype",
    "device", "load_format", "draft_load_format", "simulate_accept_length",
}
_PROFILE = {
    "kv_cache_dtype", "context_length", "mem_fraction_static", "max_total_tokens",
    "max_running_requests", "chunked_prefill_size", "attention_backend",
    "prefill_attention_backend", "decode_attention_backend", "cuda_graph_backend_decode",
    "cuda_graph_bs_decode", "cuda_graph_max_bs_decode", "disable_cuda_graph_padding",
    "target_runner_kv_dtype", "target_runner_kv_dtype_str", "draft_runner_kv_dtype",
    "draft_runner_kv_dtype_str", "draft_runner_attention_backend", "speculative_attention_mode",
}
_BINDING_FIELDS = {
    "schema_version", "status", "source", "reason", "identity", "identity_sha256",
    "calibration", "merge_evidence", "source_independently_attested",
}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _object(value: Any, name: str, fields: set[str] | None = None) -> dict:
    if not isinstance(value, dict) or (fields is not None and set(value) != fields):
        raise ValueError(f"environment binding: invalid {name} fields")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
        raise ValueError(f"environment binding requires concrete {name}")
    return value


def _hash(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ValueError(f"environment binding: invalid {name} SHA-256")
    return value


def _dtype(value: Any, name: str) -> str:
    if value not in ("bfloat16", "torch.bfloat16"):
        raise ValueError(f"environment binding requires resolved BF16 {name}")
    return "bfloat16"


def _patch_identity(patch: Any) -> dict:
    patch = _object(patch, "source_patch")
    if patch.get("state") != "applied":
        raise ValueError("environment binding requires an applied source_patch")
    files = patch.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("environment binding requires source_patch file hashes")
    normalized, seen = [], set()
    for item in files:
        item = _object(item, "source_patch file")
        name = _text(item.get("path"), "source_patch path")
        if name.startswith("/") or ".." in Path(name).parts or name in seen:
            raise ValueError("environment binding requires unique relative patch paths")
        seen.add(name)
        if item.get("state") != "applied":
            raise ValueError("environment binding source_patch file is not applied")
        sha = _hash(item.get("sha256"), "source_patch file")
        if sha != _hash(item.get("patched_sha256"), "patched source"):
            raise ValueError("environment binding source_patch hash differs from applied patch")
        normalized.append({"path": name, "sha256": sha})
    return {"patch_id": _text(patch.get("patch_id"), "patch_id"),
            "reference_version": _text(patch.get("reference_version"), "patch reference_version"),
            "files": sorted(normalized, key=lambda value: value["path"])}


def execution_identity(provenance: dict, bridge_config: dict | None = None) -> dict:
    """Normalize concrete startup provenance, omitting run paths and policy knobs.

    Attention overrides inherit the declared base backend; an entirely unknown
    backend is rejected. These are startup settings, not observed kernel dispatch.
    """
    provenance = _object(provenance, "provenance")
    config = _object(bridge_config if bridge_config is not None else provenance.get("config"),
                     "bridge config")
    identity = {name: _text(provenance.get(name), name) for name in _IDENTITY_TEXT}
    for name in ("target_revision", "draft_revision"):
        if not _REVISION.fullmatch(identity[name]):
            raise ValueError(f"environment binding requires immutable 40/64-hex {name}")
    props = provenance.get("gpu_compute_capability")
    if (not isinstance(props, list) or len(props) != 2
            or any(type(value) is not int or value < 0 for value in props)):
        raise ValueError("environment binding requires concrete gpu_compute_capability")
    identity["gpu_compute_capability"] = list(props)
    identity["gpu_total_memory_bytes"] = integer(provenance.get("gpu_total_memory_bytes"),
                                                 "gpu_total_memory_bytes", minimum=1)
    capabilities = deepcopy(_object(provenance.get("capabilities"), "capabilities", _CAPABILITIES))
    for name in _ONE_CAPABILITIES:
        if type(capabilities[name]) is not int or capabilities[name] != 1:
            raise ValueError(f"environment binding requires {name}=1")
    for name, expected in (("disable_overlap_schedule", True), ("speculative_adaptive", True),
                           ("speculative_use_block_verification", False)):
        if capabilities[name] is not expected:
            raise ValueError(f"environment binding requires {name}={expected}")
    if (capabilities["speculative_algorithm"] != "EAGLE3"
            or type(capabilities["speculative_eagle_topk"]) is not int
            or capabilities["speculative_eagle_topk"] != 1):
        raise ValueError("environment binding requires EAGLE3 topk=1")
    for name in ("dtype", "kv_cache_dtype"):
        capabilities[name] = _dtype(capabilities[name], name)
    if not re.fullmatch(r"cuda(?::[0-9]+)?", str(capabilities["device"])):
        raise ValueError("environment binding requires a CUDA device")
    capabilities["device"] = "cuda"  # A process-local ordinal is not GPU identity.
    for name in ("load_format", "draft_load_format"):
        if _text(capabilities[name], name) == "dummy":
            raise ValueError("environment binding rejects dummy weights")
    if finite_number(capabilities["simulate_accept_length"], "simulate_accept_length", minimum=-1) > 0:
        raise ValueError("environment binding rejects simulated acceptance")
    profile = deepcopy(_object(provenance.get("execution_profile"), "execution_profile", _PROFILE))
    for name in ("kv_cache_dtype", "target_runner_kv_dtype", "target_runner_kv_dtype_str",
                 "draft_runner_kv_dtype", "draft_runner_kv_dtype_str"):
        profile[name] = _dtype(profile[name], name)
    for name in ("context_length", "max_total_tokens", "max_running_requests", "chunked_prefill_size"):
        integer(profile[name], name, minimum=1)
    fraction = finite_number(profile["mem_fraction_static"], "mem_fraction_static")
    if not 0 < fraction < 1:
        raise ValueError("environment binding requires mem_fraction_static in (0,1)")
    base = profile["attention_backend"]
    if base is not None:
        _text(base, "attention_backend")
    for name in ("prefill_attention_backend", "decode_attention_backend"):
        profile[name] = _text(base if profile[name] is None else profile[name], name)
        if profile[name].lower() in {"auto", "none", "unknown", "unresolved"}:
            raise ValueError(f"environment binding requires resolved {name}")
    if profile["speculative_attention_mode"] not in {"prefill", "decode"}:
        raise ValueError("environment binding requires concrete speculative_attention_mode")
    # The draft runner can override the process-wide attention backend. None
    # is the upstream's explicit inheritance value, not an unavailable probe.
    draft_backend = profile["draft_runner_attention_backend"]
    if draft_backend is not None:
        _text(draft_backend, "draft_runner_attention_backend")
        if draft_backend.lower() in {"auto", "none", "unknown", "unresolved", "unavailable"}:
            raise ValueError("environment binding requires resolved draft_runner_attention_backend")
    backend = _text(profile["cuda_graph_backend_decode"], "cuda_graph_backend_decode")
    if backend not in {"full", "disabled"}:
        raise ValueError("environment binding only supports full/disabled CUDA graph backends")
    # SGLang leaves omitted CLI bucket/limit aliases null for disabled graphs;
    # our engine config represents that same explicit state as [] / 0. Never
    # infer this equivalence for enabled graphs or for absent profile fields.
    if backend == "disabled":
        if profile["cuda_graph_bs_decode"] is None:
            profile["cuda_graph_bs_decode"] = []
        if profile["cuda_graph_max_bs_decode"] is None:
            profile["cuda_graph_max_bs_decode"] = 0
    buckets = profile["cuda_graph_bs_decode"]
    if not isinstance(buckets, list) or any(type(b) is not int or b < 1 for b in buckets):
        raise ValueError("environment binding requires explicit CUDA graph buckets")
    if buckets != sorted(set(buckets)) or (backend == "full" and not buckets):
        raise ValueError("environment binding requires sorted unique CUDA graph buckets")
    integer(profile["cuda_graph_max_bs_decode"], "cuda_graph_max_bs_decode")
    if backend == "disabled" and (buckets or profile["cuda_graph_max_bs_decode"] != 0):
        raise ValueError("environment binding requires empty buckets and zero limit for disabled graphs")
    if backend == "full" and profile["cuda_graph_max_bs_decode"] < max(buckets):
        raise ValueError("environment binding graph limit is smaller than its buckets")
    if type(profile["disable_cuda_graph_padding"]) is not bool:
        raise ValueError("environment binding requires explicit CUDA graph padding configuration")
    alpha = finite_number(config.get("history_alpha"), "history_alpha")
    if not 0 < alpha <= 1:
        raise ValueError("environment binding requires history_alpha in (0,1]")
    identity.update(capabilities=capabilities, execution_profile=profile,
                    source_patch=_patch_identity(provenance.get("source_patch")), history_alpha=alpha)
    return identity


def _calibration(provenance: dict) -> dict:
    config = _object(provenance.get("config"), "calibration config")
    if config.get("timing") != "cuda_sync" or provenance.get("timing_perturbs_execution") is not True:
        raise ValueError("environment binding requires cuda_sync calibration timing")
    excluded = provenance.get("excluded_from_round_time")
    if not isinstance(excluded, list) or not excluded or len(set(excluded)) != len(excluded):
        raise ValueError("environment binding requires explicit timing exclusions")
    for value in excluded:
        _text(value, "timing exclusion")
    return {"timing": "cuda_sync", "timing_perturbs_execution": True,
            "round_time_scope": _text(provenance.get("round_time_scope"), "round_time_scope"),
            "excluded_from_round_time": sorted(excluded),
            "permitted_runtime_timing": ["none", "cuda_sync"],
            "timing_transition_is_performance_evidence": False}


def _unbound(source: str) -> dict:
    fixture = source != "engine"
    return {"schema_version": BINDING_VERSION, "status": "fixture" if fixture else "unbound",
            "source": source, "reason": ("fixture_data_requires_explicit_opt_in" if fixture else
                                          "no_audited_capture_merge_sidecar_offline_only"),
            "identity": None, "identity_sha256": None, "calibration": None,
            "merge_evidence": None, "source_independently_attested": False}


def binding_from_rounds(path: str | Path, rows: list, *, rows_sha256: str) -> dict:
    """Inherit an audited merge, verifying the exact rows and preserved counts."""
    source_set = {row.source for row in rows}
    source = next(iter(source_set)) if len(source_set) == 1 else "mixed"
    path = Path(path)
    sidecar = path.with_name(path.name + ".captures.json")
    if not sidecar.exists():
        return _unbound(source)
    if sidecar.is_symlink():
        raise ValueError("environment binding rejects a symlink capture merge sidecar")
    payload = sidecar.read_bytes()
    value = _object(strict_json_loads(payload.decode("utf-8")), "capture merge sidecar")
    if (value.get("schema_version") != 1 or type(value.get("schema_version")) is not int
            or value.get("artifact") != "specpilot_capture_merge" or value.get("valid") is not True
            or value.get("source") != source or value.get("rows_sha256") != rows_sha256
            or type(value.get("rows")) is not int or value["rows"] != len(rows)
            or any(not row.complete_round for row in rows)
            or value.get("splits") != dict(Counter(row.split for row in rows))
            or value.get("steps") != dict(Counter(str(row.step) for row in rows))
            or value.get("input_hashes_match_before_and_after_read") is not True):
        raise ValueError("environment binding: capture merge sidecar does not match the exact training rows")
    if value.get("source_independently_attested") is not False:
        raise ValueError("environment binding cannot independently attest capture provenance")
    inputs = value.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("environment binding requires audited capture inputs")
    hashes, count = [], 0
    for item in inputs:
        item = _object(item, "capture input")
        audit = _object(item.get("audit"), "capture input audit")
        included = integer(item.get("included_complete_rows"), "included_complete_rows", minimum=1)
        omitted = integer(item.get("omitted_incomplete_rows"), "omitted_incomplete_rows")
        if (audit.get("valid") is not True or audit.get("source") != source
                or audit.get("complete_rows") != included or audit.get("incomplete_rows") != omitted
                or audit.get("rows") != included + omitted
                or (source == "engine" and audit.get("eligible_for_training") is not True)
                or (source == "fixture" and audit.get("fixture_training_only") is not True)):
            raise ValueError("environment binding requires valid source-consistent input audits")
        file_hashes = _object(item.get("file_sha256"), "capture hashes",
                              {"observer.json", "rounds.jsonl", "events.jsonl"})
        hashes.append({name: _hash(digest, name) for name, digest in file_hashes.items()})
        count += included
    if count != len(rows):
        raise ValueError("environment binding capture input counts differ from merged rows")
    if sidecar.read_bytes() != payload or hashlib.sha256(path.read_bytes()).hexdigest() != rows_sha256:
        raise ValueError("environment binding inputs changed during fitting")
    if source != "engine":
        return _unbound(source)
    if value.get("eligible_for_training") is not True or value.get("fixture_training_only") is not False:
        raise ValueError("environment binding requires engine-eligible merged captures")
    provenance = _object(value.get("matching_provenance"), "matching provenance")
    if provenance.get("source") != "engine":
        raise ValueError("environment binding merge provenance source differs")
    identity = execution_identity(provenance)
    result = {"schema_version": BINDING_VERSION, "status": "bound", "source": "engine", "reason": None,
              "identity": identity, "identity_sha256": _digest(identity),
              "calibration": _calibration(provenance),
              "merge_evidence": {"rows_sha256": rows_sha256,
                                 "merge_manifest_sha256": hashlib.sha256(payload).hexdigest(),
                                 "capture_input_sha256": hashes, "complete_rows": len(rows)},
              "source_independently_attested": False}
    validate_binding(result, source)
    return result


def validate_binding(binding: Any, source: str) -> None:
    binding = _object(binding, "binding", _BINDING_FIELDS)
    if (type(binding["schema_version"]) is not int or binding["schema_version"] != BINDING_VERSION
            or binding["source"] != source or source not in {"engine", "fixture", "mixed"}
            or binding["source_independently_attested"] is not False):
        raise ValueError("environment binding has incompatible schema/source/attestation")
    if binding["status"] != "bound":
        if binding != _unbound(source):
            raise ValueError("environment binding has inconsistent offline/fixture status")
        return
    if source != "engine" or binding["reason"] is not None:
        raise ValueError("environment binding cannot bind fixture or mixed training data")
    identity = _object(binding["identity"], "identity", set(_IDENTITY_TEXT) | {
        "gpu_compute_capability", "gpu_total_memory_bytes", "capabilities", "execution_profile",
        "source_patch", "history_alpha"})
    # Re-run the concrete identity validator using the stored normalized fields.
    patch = _object(identity["source_patch"], "identity source_patch", {"patch_id", "reference_version", "files"})
    patch_files = patch.get("files")
    if not isinstance(patch_files, list):
        raise ValueError("environment binding requires patch files")
    for item in patch_files:
        _object(item, "identity patch file", {"path", "sha256"})
    expanded_patch = {**patch, "state": "applied", "files": [
        {**item, "state": "applied", "patched_sha256": item["sha256"]} for item in patch_files]}
    reconstructed = {**identity, "source_patch": expanded_patch,
                     "config": {"history_alpha": identity["history_alpha"]}}
    if execution_identity(reconstructed) != identity:
        raise ValueError("environment binding identity is not canonical")
    if _hash(binding["identity_sha256"], "identity") != _digest(identity):
        raise ValueError("environment binding identity fingerprint does not match its contents")
    calibration = _object(binding["calibration"], "calibration", {
        "timing", "timing_perturbs_execution", "round_time_scope", "excluded_from_round_time",
        "permitted_runtime_timing", "timing_transition_is_performance_evidence"})
    expected = _calibration({**calibration, "config": {"timing": calibration["timing"]}})
    if calibration != expected:
        raise ValueError("environment binding has unsupported calibration timing semantics")
    evidence = _object(binding["merge_evidence"], "merge evidence", {
        "rows_sha256", "merge_manifest_sha256", "capture_input_sha256", "complete_rows"})
    for name in ("rows_sha256", "merge_manifest_sha256"):
        _hash(evidence[name], name)
    integer(evidence["complete_rows"], "complete_rows", minimum=1)
    if not isinstance(evidence["capture_input_sha256"], list) or not evidence["capture_input_sha256"]:
        raise ValueError("environment binding requires capture input digests")
    for hashes in evidence["capture_input_sha256"]:
        _object(hashes, "capture input digests", {"observer.json", "rounds.jsonl", "events.jsonl"})
        for name, digest in hashes.items():
            _hash(digest, name)


def _deployment_binding(metadata: dict, bridge_config: dict) -> dict | None:
    training = _object(metadata.get("training"), "training metadata")
    if training.get("contains_fixture_data") is True:
        if bridge_config.get("allow_fixture_model") is not True:
            raise ValueError("Fixture-trained model requires explicit allow_fixture_model=true")
        return None
    binding = metadata.get("environment_binding")
    if not isinstance(binding, dict) or binding.get("status") != "bound":
        raise ValueError("Real policy deployment requires a bound environment artifact; fit an audited capture merge (legacy/unbound models are offline-only)")
    validate_binding(binding, training.get("source"))
    return binding


def validate_launch_compatibility(metadata: dict, engine_config: dict, bridge_config: dict) -> dict:
    """Check available intent; worker-side checks remain mandatory."""
    binding = _deployment_binding(metadata, bridge_config)
    if binding is None:
        return {"status": "fixture_opt_in", "source": "fixture", "runtime_check_required": False,
                "source_independently_attested": False}
    identity, differences = binding["identity"], []
    mappings = {"target_model": "model_path", "target_revision": "model_revision",
                "draft_model": "draft_model_path", "draft_revision": "draft_model_revision",
                "sglang_version": "sglang_version"}
    for expected, actual in mappings.items():
        if identity[expected] != engine_config.get(actual):
            differences.append(actual)
    from . import __version__
    if identity["specpilot_version"] != __version__:
        differences.append("specpilot_version")
    profile = identity["execution_profile"]
    for name in ("context_length", "max_total_tokens", "max_running_requests", "mem_fraction_static",
                 "chunked_prefill_size", "kv_cache_dtype"):
        if profile[name] != engine_config.get(name):
            differences.append(name)
    for expected, actual in (("cuda_graph_backend_decode", "cuda_graph_backend"),
                             ("cuda_graph_bs_decode", "cuda_graph_bs"),
                             ("cuda_graph_max_bs_decode", "cuda_graph_max_bs")):
        if profile[expected] != engine_config.get(actual):
            differences.append(actual)
    capabilities = identity["capabilities"]
    for expected, actual in (("tp_size", "tensor_parallel_size"), ("dtype", "dtype"),
                             ("speculative_eagle_topk", "eagle_topk"),
                             ("disable_overlap_schedule", "disable_overlap_schedule")):
        if capabilities[expected] != engine_config.get(actual):
            differences.append(actual)
    if identity["history_alpha"] != bridge_config.get("history_alpha"):
        differences.append("history_alpha")
    if bridge_config.get("timing") not in binding["calibration"]["permitted_runtime_timing"]:
        differences.append("timing")
    if differences:
        raise ValueError("Cost model environment is incompatible with launch configuration: " + ", ".join(differences))
    return {"status": "prelaunch_compatible", "identity_sha256": binding["identity_sha256"],
            "runtime_check_required": True, "source_independently_attested": False}


def validate_runtime_compatibility(metadata: dict, provenance: dict, bridge_config: dict) -> dict:
    """Compare runtime probes before installing a learned policy in the worker."""
    binding = _deployment_binding(metadata, bridge_config)
    if binding is None:
        if provenance.get("source") != "fixture":
            raise ValueError("Fixture-trained policy must retain fixture runtime provenance")
        return {"status": "fixture_opt_in", "source": "fixture", "source_independently_attested": False}
    if provenance.get("source") != "engine":
        raise ValueError("Bound real policy requires engine runtime provenance")
    actual = execution_identity(provenance, bridge_config)
    expected = binding["identity"]
    differences = sorted(name for name in expected if expected[name] != actual[name])
    calibration = binding["calibration"]
    timing = bridge_config.get("timing")
    if timing not in calibration["permitted_runtime_timing"]:
        differences.append("timing")
    if provenance.get("timing_perturbs_execution") is not (timing == "cuda_sync"):
        differences.append("timing_perturbs_execution")
    if (provenance.get("round_time_scope") != calibration["round_time_scope"]
            or sorted(provenance.get("excluded_from_round_time", [])) != calibration["excluded_from_round_time"]):
        differences.append("round_timing_contract")
    if differences:
        raise ValueError("Cost model environment is incompatible with runtime provenance: " + ", ".join(differences))
    return {"status": "runtime_compatible", "identity_sha256": binding["identity_sha256"],
            "calibration_timing": "cuda_sync", "runtime_timing": timing,
            "source_independently_attested": False, "production_speedup_verified": False}
