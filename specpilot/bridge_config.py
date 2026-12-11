"""Strict configuration for the opt-in, version-bound worker bridge."""

from __future__ import annotations

from pathlib import Path

from .rounds import finite_number, integer, strict_json_loads

MODES = {"noop", "observe", "collect", "table", "ridge"}
STEPS = (1, 3, 5)
DEFAULTS = {
    "schema_version": 1, "sglang_version": "0.5.22", "mode": "collect",
    "timing": "cuda_sync", "split": "train", "fixed_step": 3,
    "model_path": None, "allow_fixture_model": False, "fallback_step": 1,
    "max_queue": 1024, "flush_every": 32, "history_alpha": 0.2,
    "min_support": 3, "max_uncertainty": 0.5, "min_dwell_rounds": 4,
    "switch_penalty_ms": 0.0, "min_relative_gain": 0.03,
    "start_paused": False,
}


def validate_bridge_config(value: dict, *, base_dir: str | Path = ".") -> dict:
    if not isinstance(value, dict):
        raise ValueError("Bridge config must be an object")
    unknown = value.keys() - (DEFAULTS.keys() | {"run_id", "output_dir"})
    if unknown:
        raise ValueError(f"Unknown bridge fields: {sorted(unknown)}")
    result = {**DEFAULTS, **value}
    if integer(result["schema_version"], "schema_version") != 1:
        raise ValueError("Unsupported bridge schema")
    if result["sglang_version"] != "0.5.22":
        raise ValueError("Bridge is bound to SGLang 0.5.22")
    if result["mode"] not in MODES or result["timing"] not in {"none", "cuda_sync"}:
        raise ValueError("Invalid bridge mode or timing")
    if result["split"] not in {"train", "val", "test"}:
        raise ValueError("Bridge split must be train, val or test")
    for name in ("run_id", "output_dir"):
        text = result.get(name)
        if not isinstance(text, str) or not text.strip() or any(ord(c) < 32 for c in text):
            raise ValueError(f"{name} must be nonempty text without control characters")
    for name in ("fixed_step", "fallback_step"):
        if integer(result[name], name, minimum=1) not in STEPS:
            raise ValueError(f"{name} must be 1, 3 or 5")
    for name in ("max_queue", "flush_every", "min_support"):
        integer(result[name], name, minimum=1)
    integer(result["min_dwell_rounds"], "min_dwell_rounds")
    for name in ("history_alpha", "max_uncertainty", "switch_penalty_ms", "min_relative_gain"):
        result[name] = finite_number(result[name], name)
    if not 0 < result["history_alpha"] <= 1 or result["min_relative_gain"] >= 1:
        raise ValueError("history_alpha must be in (0,1], min_relative_gain in [0,1)")
    for name in ("allow_fixture_model", "start_paused"):
        if not isinstance(result[name], bool):
            raise ValueError(f"{name} must be boolean")
    if result["mode"] == "noop" and result["timing"] != "none":
        raise ValueError("noop must use timing=none; it must not synchronize CUDA")
    if result["mode"] == "collect" and result["timing"] != "cuda_sync":
        raise ValueError("collect requires explicit cuda_sync calibration timing")
    learned = result["mode"] in {"table", "ridge"}
    if learned and (not isinstance(result["model_path"], str) or not result["model_path"].strip()):
        raise ValueError("table/ridge mode requires a trained model_path")
    if not learned and result["model_path"] is not None:
        raise ValueError("Only table/ridge mode accepts model_path")
    root = Path(base_dir).expanduser().resolve()
    for name in ("output_dir", "model_path"):
        if result[name] is not None:
            path = Path(result[name]).expanduser()
            result[name] = str((path if path.is_absolute() else root / path).resolve())
    return result


def load_bridge_config(path: str | Path) -> dict:
    source = Path(path).expanduser().resolve()
    return validate_bridge_config(strict_json_loads(source.read_text(encoding="utf-8")),
                                  base_dir=source.parent)

