"""Transparent dense-model memory arithmetic in GiB, never a GPU measurement."""

from __future__ import annotations

import math

GIB = 1024 ** 3


def _integer(name: str, value: int, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(name: str, value: float, minimum: float = 0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    return float(value)


def estimate_kv_gib(batch: int, input_tokens: int, output_tokens: int,
                    layers: int = 32, kv_heads: int = 8, head_dim: int = 128,
                    dtype_bytes: int = 2) -> float:
    """Dense full-attention KV: 2 * B * (input+output) * L * Hkv * D * bytes.

    K and V both count. GQA uses KV heads, not query heads. This excludes
    page rounding, prefix sharing, allocator metadata, and speculative slots.
    """
    values = {"batch": batch, "layers": layers, "kv_heads": kv_heads,
              "head_dim": head_dim, "dtype_bytes": dtype_bytes}
    for name, value in values.items():
        _integer(name, value, 1)
    _integer("input_tokens", input_tokens)
    _integer("output_tokens", output_tokens)
    return (2 * batch * (input_tokens + output_tokens) * layers * kv_heads
            * head_dim * dtype_bytes / GIB)


def estimate_memory(
    batch: int = 1, input_tokens: int = 512, output_tokens: int = 512, *,
    target_parameters: int = 8_030_261_248, draft_parameters: int | None = None,
    weight_dtype_bytes: int = 2, layers: int = 32, kv_heads: int = 8,
    head_dim: int = 128, kv_dtype_bytes: int = 2,
    draft_kv_gib: float | None = None, cuda_graph_gib: float | None = None,
    workspace_gib: float | None = None, device_capacity_gib: float = 32,
    reserve_gib: float = 2,
) -> dict:
    """Return component estimates, retaining unknown components as ``None``.

    Defaults describe Llama-3.1-8B target BF16 weight/KV geometry. Supply the
    actual architecture for another model. In particular Qwen3-4B uses 36
    layers and explicit head_dim=128, not hidden_size/query_heads.

    A complete estimate still cannot guarantee successful allocation. Only
    engine startup and the intended workload can establish that in practice.
    ``draft_parameters=0, draft_kv_gib=0`` models target-only operation.
    """
    _integer("target_parameters", target_parameters)
    _integer("weight_dtype_bytes", weight_dtype_bytes, 1)
    if draft_parameters is not None:
        _integer("draft_parameters", draft_parameters)
    capacity = _number("device_capacity_gib", device_capacity_gib)
    if capacity == 0:
        raise ValueError("device_capacity_gib must be positive")
    reserve = _number("reserve_gib", reserve_gib)
    optional = {"draft_kv": draft_kv_gib, "cuda_graph": cuda_graph_gib,
                "workspace": workspace_gib}
    for key, value in optional.items():
        if value is not None:
            _number(key + "_gib", value)
    components = {
        "target_weights": target_parameters * weight_dtype_bytes / GIB,
        "draft_weights": (None if draft_parameters is None else
                          draft_parameters * weight_dtype_bytes / GIB),
        "target_kv": estimate_kv_gib(batch, input_tokens, output_tokens,
                                      layers, kv_heads, head_dim, kv_dtype_bytes),
        **optional,
        "reserve": reserve,
    }
    unknown = [key for key, value in components.items() if value is None]
    subtotal = sum(v for v in components.values() if v is not None)
    total = None if unknown else subtotal
    status = ("estimated_exceeds_capacity" if subtotal > capacity else
              "unknown" if unknown else "estimated_within_capacity")
    return {
        "schema_version": 1, "measured": False, "unit": "GiB",
        "inputs": {"batch": batch, "input_tokens": input_tokens,
                   "output_tokens": output_tokens, "layers": layers,
                   "kv_heads": kv_heads, "head_dim": head_dim,
                   "kv_dtype_bytes": kv_dtype_bytes,
                   "target_parameters": target_parameters,
                   "draft_parameters": draft_parameters,
                   "weight_dtype_bytes": weight_dtype_bytes},
        "components_gib": components, "unknown_components": unknown,
        "known_estimate_total_gib": subtotal, "total_estimate_gib": total,
        "device_capacity_gib": capacity,
        "remaining_after_known_estimates_gib": capacity - subtotal,
        "capacity_status": status, "allocation_verified": False,
        "limitations": [
            "KV estimate assumes dense full attention, no prefix sharing and no page rounding.",
            "CUDA graphs, kernel workspace, allocator fragmentation and draft memory must be measured separately.",
            "SGLang preallocates a KV pool; per-request live KV is not the same as reserved device memory.",
            "An estimate within device capacity does not guarantee engine startup or OOM-free operation.",
        ],
    }
