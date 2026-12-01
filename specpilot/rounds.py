"""Validated observations of *executed* speculative decoding rounds.

``recent_accept`` is the mean accepted draft-token count per request from
previous completed rounds.  It is not the current round's label.  Version 1
cannot independently reconstruct that history; the engine recorder must take
the feature snapshot before starting the round.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA_VERSION = 1
SPLITS = frozenset({"train", "val", "test"})
SOURCES = frozenset({"engine", "fixture"})


def finite_number(value: Any, name: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return result


def integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _no_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value} is not permitted")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json_loads(text: str) -> Any:
    """Reject NaN/Infinity and duplicate keys rather than silently repairing them."""
    return json.loads(text, parse_constant=_no_constant, object_pairs_hook=_unique_object)


@dataclass(frozen=True)
class RoundRecord:
    schema_version: int
    run_id: str
    request_group_id: str
    split: str
    prompt_ids: tuple[str, ...]
    batch_size: int
    padded_batch_size: int
    context_mean: float
    context_max: float
    recent_accept: float | None
    step: int
    round_ms: float
    committed_tokens: int
    source: str
    complete_round: bool
    accepted_draft_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["prompt_ids"] = list(self.prompt_ids)
        return result


_REQUIRED = set(RoundRecord.__dataclass_fields__) - {"accepted_draft_tokens"}
_ALLOWED = set(RoundRecord.__dataclass_fields__)


def validate_round(value: Mapping[str, Any] | RoundRecord) -> RoundRecord:
    """Validate a single row, including mandatory explicit provenance and history."""
    if isinstance(value, RoundRecord):
        value = value.to_dict()
    if not isinstance(value, Mapping):
        raise ValueError("round must be a JSON object")
    missing, unknown = _REQUIRED - value.keys(), value.keys() - _ALLOWED
    if missing or unknown:
        raise ValueError(f"invalid round fields: missing={sorted(missing)}, unknown={sorted(unknown)}")
    if integer(value["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported round schema_version")
    batch = integer(value["batch_size"], "batch_size", minimum=1)
    padded = integer(value["padded_batch_size"], "padded_batch_size", minimum=batch)
    mean = finite_number(value["context_mean"], "context_mean")
    maximum = finite_number(value["context_max"], "context_max", minimum=mean)
    recent = value["recent_accept"]
    if recent is not None:
        recent = finite_number(recent, "recent_accept")
    prompts = value["prompt_ids"]
    if not isinstance(prompts, (list, tuple)) or len(prompts) != batch:
        raise ValueError("prompt_ids must contain one ID per active request")
    prompts = tuple(_string(item, "prompt_id") for item in prompts)
    # Independent requests can carry identical prompts. Preserve one hash per
    # request; the file-level split registry still rejects prompt leakage.
    split, source = value["split"], value["source"]
    if not isinstance(split, str) or split not in SPLITS:
        raise ValueError("split must be train, val, or test")
    if not isinstance(source, str) or source not in SOURCES:
        raise ValueError("source must be engine or fixture")
    complete = value["complete_round"]
    if not isinstance(complete, bool):
        raise ValueError("complete_round must be a boolean")
    elapsed = finite_number(value["round_ms"], "round_ms")
    if elapsed <= 0:
        raise ValueError("round_ms must be positive, including for incomplete rounds")
    committed = integer(value["committed_tokens"], "committed_tokens", minimum=int(complete))
    accepted = value.get("accepted_draft_tokens")
    if accepted is not None:
        accepted = integer(accepted, "accepted_draft_tokens")
        if accepted > committed:
            raise ValueError("accepted_draft_tokens cannot exceed committed_tokens")
    return RoundRecord(
        SCHEMA_VERSION, _string(value["run_id"], "run_id"),
        _string(value["request_group_id"], "request_group_id"), split, prompts,
        batch, padded, mean, maximum, recent,
        integer(value["step"], "step", minimum=1), elapsed, committed,
        source, complete, accepted,
    )


def validate_split_leakage(records: Iterable[RoundRecord | Mapping[str, Any]]) -> None:
    """Reject prompt or request-group overlap between train/val/test splits."""
    prompt_splits: dict[str, str] = {}
    group_splits: dict[str, str] = {}
    for value in records:
        row = validate_round(value)
        for identifier, seen, kind in [
            (row.request_group_id, group_splits, "request_group_id"),
            *((prompt, prompt_splits, "prompt_id") for prompt in row.prompt_ids),
        ]:
            previous = seen.setdefault(identifier, row.split)
            if previous != row.split:
                raise ValueError(f"split leakage: {kind} {identifier!r} occurs in {previous} and {row.split}")


def load_rounds(path: str | Path, *, allow_fixture: bool = False) -> list[RoundRecord]:
    records: list[RoundRecord] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = validate_round(strict_json_loads(line))
                if row.source == "fixture" and not allow_fixture:
                    raise ValueError("fixture data requires explicit allow_fixture=True")
                records.append(row)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not records:
        raise ValueError("rounds file contains no records")
    validate_split_leakage(records)
    return records


def write_rounds(path: str | Path, records: Iterable[RoundRecord | Mapping[str, Any]]) -> None:
    """Write validated data.  Source is preserved; this never upgrades fixture evidence."""
    rows = [validate_round(row) for row in records]
    if not rows:
        raise ValueError("cannot write an empty rounds file")
    validate_split_leakage(rows)
    payload = "".join(json.dumps(row.to_dict(), allow_nan=False, sort_keys=True) + "\n" for row in rows)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(payload, encoding="utf-8")
