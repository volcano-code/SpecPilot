"""Request traces with an arrival schedule independent of server completions.

Handwritten examples are smoke fixtures. Import actual benchmark prompts to
produce a research workload; source labels and prompt hashes are retained.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Iterable

from .io import reject_constant

SPLITS = {"train", "validation", "val", "test", "smoke"}


def _number(value: object, field: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    try:
        converted = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be finite") from exc
    if not math.isfinite(converted) or converted < minimum:
        raise ValueError(f"{field} must be finite and >= {minimum}")
    return converted


def validate_request(value: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Each trace record must be an object")
    item = dict(value)
    request_id = item.get("request_id")
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("request_id must be a non-empty string")
    item["arrival_s"] = _number(item.get("arrival_s"), "arrival_s")
    if not isinstance(item.get("prompt"), str) or not item["prompt"].strip():
        raise ValueError("prompt must be non-empty text")
    max_tokens = item.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    item["temperature"] = _number(item.get("temperature", 0.0), "temperature")
    if item["temperature"] > 2.0:
        raise ValueError("temperature must be <= 2.0")
    item.setdefault("split", "test")
    if item["split"] not in SPLITS:
        raise ValueError(f"split must be one of {sorted(SPLITS)}")
    item.setdefault("metadata", {})
    if not isinstance(item["metadata"], dict):
        raise ValueError("metadata must be an object")
    # Round-trip validation rejects unsupported values even inside metadata.
    json.dumps(item, allow_nan=False)
    return item


def validate_trace(records: Iterable[dict]) -> list[dict]:
    result: list[dict] = []
    seen: set[str] = set()
    last_arrival = -1.0
    for index, raw in enumerate(records, start=1):
        try:
            row = validate_request(raw)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Trace row {index}: {exc}") from exc
        if row["request_id"] in seen:
            raise ValueError(f"Duplicate request_id: {row['request_id']}")
        if row["arrival_s"] < last_arrival:
            raise ValueError(f"Trace arrivals must be nondecreasing (row {index})")
        seen.add(row["request_id"])
        last_arrival = row["arrival_s"]
        result.append(row)
    if not result:
        raise ValueError("Trace is empty")
    return result


def load_trace(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line, parse_constant=reject_constant))
            except ValueError as exc:
                raise ValueError(f"Invalid JSON at line {line_number}: {exc}") from exc
    return validate_trace(rows)


def write_trace(path: str | Path, records: Iterable[dict]) -> Path:
    rows = validate_trace(records)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return target


def prompt_id(text: str) -> str:
    """Stable grouping across trajectories and splits, independent of arrival."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_prompts(path: str | Path) -> list[dict]:
    """Read user-provided JSONL with prompt or text and optional source/id."""
    prompts = []
    with Path(path).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line, parse_constant=reject_constant)
            if not isinstance(row, dict):
                raise ValueError(f"Prompt row {index} must be an object")
            text = row.get("prompt", row.get("text"))
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Prompt row {index} needs prompt or text")
            prompts.append({"prompt": text, "source": row.get("source", "user_import"),
                            "original_id": row.get("id"), "prompt_id": prompt_id(text)})
    if not prompts:
        raise ValueError("Prompt file is empty")
    return prompts


def generate_trace(
    kind: str = "steady", count: int = 12, rate: float = 1.0, seed: int = 0,
    split: str = "smoke", *, prompts: list[dict] | None = None,
    max_tokens: int = 128, temperature: float = 0.0,
) -> list[dict]:
    """Generate a deterministic schedule; phase two is 3x nominal request rate.

    Without imported prompts this generates distinct, explicitly labelled smoke
    fixtures. Imported prompts are sampled without replacement.
    """
    if kind not in {"steady", "step", "burst"}:
        raise ValueError("kind must be steady, step, or burst")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    rate = _number(rate, "rate", minimum=0.0)
    if rate == 0:
        raise ValueError("rate must be positive")
    if split not in SPLITS:
        raise ValueError("Unknown split")
    rng = random.Random(seed)
    if prompts is not None:
        if len(prompts) < count:
            raise ValueError("Not enough prompts: repetition is disabled; reduce --count")
        chosen = rng.sample(prompts, count)
    else:
        chosen = []
        for index in range(count):
            a, b = rng.randint(11, 1000), rng.randint(11, 1000)
            text = (f"Explain how to compute {a} + {b}, then provide the result. "
                    f"This is a diagnostic request with case number {index}.")
            chosen.append({"prompt": text, "source": "fixture", "prompt_id": prompt_id(text)})
    rows = []
    arrival = 0.0
    burst_size = 4
    for index, chosen_prompt in enumerate(chosen):
        if index:
            if kind == "steady":
                arrival += 1.0 / rate
            elif kind == "step":
                arrival += 1.0 / (rate * (3 if index >= count // 2 else 1))
            else:
                arrival = (index // burst_size) * burst_size / rate
        rows.append({
            "request_id": f"{split}-{seed}-{index:06d}", "arrival_s": arrival,
            "prompt": chosen_prompt["prompt"], "max_tokens": max_tokens,
            "temperature": temperature, "split": split,
            "metadata": {
                "source": chosen_prompt.get("source", "user_import"),
                "purpose": "smoke" if prompts is None else "benchmark",
                "prompt_id": prompt_id(chosen_prompt["prompt"]),
                "original_id": chosen_prompt.get("original_id"),
                "scenario": kind, "seed": seed, "nominal_rate_rps": rate,
            },
        })
    return validate_trace(rows)


def check_prompt_overlap(paths: list[str | Path]) -> dict:
    """Reject prompt leakage across splits, including independently built traces."""
    owners: dict[str, str] = {}
    duplicates = []
    count = 0
    for path in paths:
        for row in load_trace(path):
            count += 1
            key = prompt_id(row["prompt"])
            split = "validation" if row["split"] == "val" else row["split"]
            if key in owners and owners[key] != split:
                duplicates.append({"prompt_id": key, "splits": [owners[key], split]})
            owners[key] = split
    if duplicates:
        raise ValueError(f"Prompt leakage across splits: {len(duplicates)} collisions")
    return {"records": count, "unique_prompts": len(owners), "cross_split_leakage": False}

