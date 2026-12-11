"""Greedy text agreement from raw HTTP events, separate from speed measurements."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .io import read_json
from .rounds import strict_json_loads
from .trace import load_trace


def _rows(path: Path) -> list[dict]:
    result = []
    for index, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if line.strip():
            value = strict_json_loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path.name}:{index}: expected a JSON object")
            result.append(value)
    return result


def _outputs(run: Path, expected: set[str], trace_sha256: str) -> tuple[dict, dict, dict]:
    metadata = read_json(run / "metadata.json")
    if not isinstance(metadata, dict):
        raise ValueError("Run metadata must be a JSON object")
    if metadata.get("trace_sha256") != trace_sha256:
        raise ValueError("Run trace SHA256 does not match the supplied greedy trace")
    if metadata.get("offered") != len(expected):
        raise ValueError("Run offered count does not match the supplied trace")
    outcomes = {}
    for row in _rows(run / "requests.jsonl"):
        identifier = row.get("request_id")
        if identifier not in expected or identifier in outcomes:
            raise ValueError("Unknown or duplicated request outcome")
        outcomes[identifier] = row
    events: dict[str, list[dict]] = {identifier: [] for identifier in expected}
    for event in _rows(run / "content_events.jsonl"):
        identifier = event.get("request_id")
        if identifier not in expected:
            raise ValueError("Content event has an unknown request_id")
        index = event.get("event_index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("Content event has an invalid event_index")
        if not isinstance(event.get("text"), str):
            raise ValueError("Content event must preserve text")
        events[identifier].append(event)
    texts, valid = {}, {}
    for identifier in expected:
        ordered = sorted(events[identifier], key=lambda row: row["event_index"])
        indices = [event["event_index"] for event in ordered]
        if indices != list(range(len(ordered))):
            raise ValueError("Duplicate or missing content event index")
        outcome = outcomes.get(identifier, {})
        valid[identifier] = (outcome.get("complete") is True and outcome.get("status") == "complete"
                             and outcome.get("content_event_count") == len(ordered)
                             and all(event.get("content_redacted") is not True for event in ordered))
        texts[identifier] = "".join(event["text"] for event in ordered)
    return metadata, {key: {"text": texts[key], "valid": valid[key]} for key in expected}, outcomes


def check_greedy_text(reference_dir: str, candidate_dir: str, trace_path: str) -> dict:
    """Compare the same temperature-zero request set, ignoring stream chunking.

    A match is a practical greedy smoke check, not proof of token-distribution
    equivalence. It does not examine hidden reasoning, token IDs, RNG streams,
    or whether the server actually applied the intended speculative mode.
    """
    trace = load_trace(trace_path)
    if any(row["temperature"] != 0 for row in trace):
        raise ValueError("Greedy agreement requires temperature=0 for every request")
    expected = {row["request_id"] for row in trace}
    digest = hashlib.sha256(Path(trace_path).read_bytes()).hexdigest()
    ref_meta, reference, ref_outcomes = _outputs(Path(reference_dir), expected, digest)
    cand_meta, candidate, cand_outcomes = _outputs(Path(candidate_dir), expected, digest)
    if ref_meta.get("model") != cand_meta.get("model"):
        raise ValueError("Reference and candidate served-model names differ")
    compared, mismatch, invalid, token_disagreement = [], [], [], []
    for identifier in sorted(expected):
        if not reference[identifier]["valid"] or not candidate[identifier]["valid"]:
            invalid.append(identifier)
            continue
        compared.append(identifier)
        if reference[identifier]["text"] != candidate[identifier]["text"]:
            mismatch.append(identifier)
        left, right = ref_outcomes[identifier].get("completion_tokens"), cand_outcomes[identifier].get("completion_tokens")
        if (isinstance(left, int) and not isinstance(left, bool)
                and isinstance(right, int) and not isinstance(right, bool) and left != right):
            token_disagreement.append(identifier)
    return {
        "schema_version": 1, "scope": "greedy_http_text_agreement", "trace_sha256": digest,
        "passed": not mismatch and not invalid and not token_disagreement,
        "offered": len(expected), "compared": len(compared), "text_matches": len(compared) - len(mismatch),
        "text_mismatch_ids": mismatch, "invalid_or_incomplete_ids": invalid,
        "reported_token_count_mismatch_ids": token_disagreement,
        "fixture_workload": any(row["metadata"].get("source") == "fixture" for row in trace),
        "sampling_equivalence_proven": False, "gpu_execution_verified": False,
        "limitations": [
            "Text equality does not prove token-ID equality or stochastic sampling equivalence.",
            "This check does not verify model revisions, server mode, CUDA execution or numerical determinism.",
            "Streams with missing outcomes/events or redacted content cannot pass.",
        ],
    }

