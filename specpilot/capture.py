"""Audit persisted observer output before treating rows as training input.

This is structural/source/accounting verification. It cannot authenticate a
GPU, prove timer boundaries, or detect edits that preserve all checked fields.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from .rounds import RoundRecord, strict_json_loads, validate_round, validate_split_leakage


def _read_object(path: Path, fail: Callable[[str], None]) -> dict:
    try:
        value = strict_json_loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except (OSError, ValueError, TypeError) as exc:
        fail(f"{path.name}: cannot read a valid object ({type(exc).__name__})")
        return {}


def _jsonl(path: Path, fail: Callable[[str], None]) -> Iterator[tuple[int, dict]]:
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            for index, line in enumerate(stream, 1):
                if not line.endswith("\n"):
                    fail(f"{path.name}: partial final line {index} lacks a newline")
                if not line.strip():
                    fail(f"{path.name}: unexpected blank line {index}")
                    continue
                try:
                    value = strict_json_loads(line)
                    if not isinstance(value, dict):
                        raise ValueError("expected a JSON object")
                    yield index, value
                except (ValueError, TypeError):
                    fail(f"{path.name}: malformed JSON object at line {index}")
    except (OSError, UnicodeError) as exc:
        fail(f"{path.name}: file read failed ({type(exc).__name__})")


def audit_capture(output_dir: str | Path) -> dict:
    """Return an audit result without modifying the capture or raising for bad data.

    Training eligibility permits the complete observed subset of a structurally
    valid, engine-labelled capture; excluded/incomplete rounds remain explicit.
    Fixture captures may be valid protocol evidence but are not engine training
    evidence. The existing --allow-fixture gate is still required for toy fits.

    ``full_round_coverage`` is unknown without a final bridge summary; otherwise
    it applies only to the worker decode rounds reported by that summary.
    """
    directory = Path(output_dir)
    reasons: list[str] = []
    reason_count = 0

    def fail(reason: str) -> None:
        nonlocal reason_count
        reason_count += 1
        if len(reasons) < 100:
            reasons.append(reason)

    def count(value: Any, label: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            fail(f"{label}: expected a nonnegative integer")
            return 0
        return value

    manifest = _read_object(directory / "observer.json", fail)
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        fail("observer.json: unsupported schema_version")
    if manifest.get("recorder") != "bounded_async_round_observer":
        fail("observer.json: unsupported recorder")
    if manifest.get("status") != "closed":
        fail("observer.json: recorder is not closed")
    if manifest.get("complete_capture") is not True:
        fail("observer.json: complete_capture is not true")
    if count(manifest.get("active_producers"), "active_producers") != 0:
        fail("observer.json: producers have not drained")
    if count(manifest.get("queued_records"), "queued_records") != 0:
        fail("observer.json: queue has not drained")
    if manifest.get("error") is not None:
        fail("observer.json: a recorder error is present")
    provenance = manifest.get("provenance")
    if not isinstance(provenance, dict):
        fail("observer.json: provenance must be an object")
        provenance = {}
    declared = provenance.get("source")
    source = declared if isinstance(declared, str) and declared in {"engine", "fixture"} else "unknown"
    if source == "unknown":
        fail("observer.json: explicit engine/fixture provenance source is missing")

    raw_counts = manifest.get("counts")
    if not isinstance(raw_counts, dict):
        fail("observer.json: counts must be an object")
        raw_counts = {}
    counts = {f"{kind}_{name}": count(raw_counts.get(f"{kind}_{name}"), f"counts.{kind}_{name}")
              for kind in ("round", "audit") for name in
              ("attempted", "accepted", "written", "flushed", "dropped", "invalid", "rejected", "abandoned")}
    io_errors = count(raw_counts.get("io_errors"), "counts.io_errors")
    if io_errors:
        fail("observer.json: writer errors occurred")
    for kind in ("round", "audit"):
        if counts[f"{kind}_attempted"] != sum(counts[f"{kind}_{name}"] for name in ("accepted", "dropped", "invalid", "rejected")):
            fail(f"counts: {kind} attempted/accepted/loss accounting differs")
        if counts[f"{kind}_accepted"] != counts[f"{kind}_written"]:
            fail(f"counts: accepted {kind} records were not all written")
        if counts[f"{kind}_written"] != counts[f"{kind}_flushed"]:
            fail(f"counts: written {kind} records were not all flushed")
        for field in ("dropped", "invalid", "rejected", "abandoned"):
            if counts[f"{kind}_{field}"]:
                fail(f"counts: {kind}_{field} is nonzero")
    for field, expected in {
        "submitted": counts["round_accepted"] + counts["audit_accepted"],
        "written": counts["round_written"] + counts["audit_written"],
        "dropped": counts["round_dropped"] + counts["audit_dropped"],
        "errors": io_errors,
    }.items():
        if count(manifest.get(field), field) != expected:
            fail(f"observer.json: aggregate {field} differs from per-kind counts")
    attempted = counts["round_attempted"] + counts["audit_attempted"]
    if count(raw_counts.get("producer_completed"), "counts.producer_completed") != attempted:
        fail("observer.json: not every admitted producer completed")
    if count(raw_counts.get("dequeued"), "counts.dequeued") != manifest.get("submitted"):
        fail("observer.json: dequeue count differs from accepted records")

    rows = complete_rows = incomplete_rows = 0
    splits: Counter[str] = Counter()
    steps: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    prompt_splits: dict[str, str] = {}
    group_splits: dict[str, str] = {}
    for index, value in _jsonl(directory / "rounds.jsonl", fail):
        try:
            row = validate_round(value)
        except (ValueError, TypeError):
            fail(f"rounds.jsonl: invalid round schema at line {index}")
            continue
        rows += 1
        complete_rows += int(row.complete_round)
        incomplete_rows += int(not row.complete_round)
        sources[row.source] += 1
        splits[row.split] += 1
        steps[str(row.step)] += 1
        if row.source != source:
            fail(f"rounds.jsonl: source differs from provenance at line {index}")
        for identifier, registry, label in (
            (row.request_group_id, group_splits, "request_group_id"),
            *((prompt, prompt_splits, "prompt_id") for prompt in row.prompt_ids),
        ):
            previous = registry.setdefault(identifier, row.split)
            if previous != row.split:
                fail(f"rounds.jsonl: cross-split {label} leakage at line {index}")
    if rows != counts["round_written"]:
        fail("rounds.jsonl: validated row count differs from final round_written")
    source_counts = manifest.get("source_counts_accepted")
    if not isinstance(source_counts, dict):
        fail("observer.json: source_counts_accepted must be an object")
    else:
        for name, value in source_counts.items():
            count(value, f"source_counts_accepted.{name}")
        if source_counts != dict(sources):
            fail("rounds.jsonl: source counts differ from the final manifest")

    event_count = 0
    exclusions: Counter[str] = Counter()
    summaries: list[dict] = []
    for index, event in _jsonl(directory / "events.jsonl", fail):
        event_count += 1
        label = event.get("event", event.get("kind"))
        if label in ("round_excluded", "commit_excluded", "round_aborted"):
            exclusions[label] += 1
        if label == "bridge_summary":
            summaries.append(event)
        if "source" in event and event["source"] != source:
            fail(f"events.jsonl: source differs from provenance at line {index}")
    if event_count != counts["audit_written"]:
        fail("events.jsonl: event count differs from final audit_written")
    if len(summaries) > 1:
        fail("events.jsonl: more than one final bridge_summary is present")

    excluded = sum(exclusions.values())
    bridge_counts: dict | None = None
    bridge_disabled = None
    full_coverage: bool | None = False if excluded or incomplete_rows else None
    if summaries:
        bridge_counts = summaries[-1].get("counters")
        bridge_disabled = summaries[-1].get("disabled")
        if not isinstance(bridge_disabled, bool):
            fail("bridge_summary: disabled must be boolean")
        if not isinstance(bridge_counts, dict):
            fail("bridge_summary: counters must be an object")
            bridge_counts = None
        else:
            expected = {"rows_enqueued": rows,
                        "rows_excluded": exclusions["round_excluded"] + exclusions["commit_excluded"],
                        "round_aborts": exclusions["round_aborted"],
                        "observer_errors": 0, "observer_drops": 0}
            for name, value in expected.items():
                if count(bridge_counts.get(name), f"bridge_summary.{name}") != value:
                    fail(f"bridge_summary: {name} differs from persisted records")
            started = count(bridge_counts.get("decode_started"), "bridge_summary.decode_started")
            committed = count(bridge_counts.get("decode_committed"), "bridge_summary.decode_committed")
            if started != committed + exclusions["round_aborted"] + exclusions["commit_excluded"]:
                fail("bridge_summary: started decode rounds are not accounted for")
            if committed != rows + exclusions["round_excluded"]:
                fail("bridge_summary: committed decode rounds differ from rows and exclusions")
            full_coverage = (complete_rows > 0 and started == committed == complete_rows and not excluded
                             and not incomplete_rows and bridge_disabled is False)

    valid = reason_count == 0
    if not valid:
        full_coverage = False
    training_reasons = []
    if not valid:
        training_reasons.append("Capture structure, source or final accounting failed validation")
    if source != "engine":
        training_reasons.append("Engine training eligibility requires explicit engine provenance; fixture fits require explicit opt-in")
    if complete_rows == 0:
        training_reasons.append("No complete observed round is available")
    if bridge_disabled is True:
        training_reasons.append("The runtime bridge was disabled during capture")
    capabilities = provenance.get("capabilities")
    if isinstance(capabilities, dict):
        if capabilities.get("load_format") == "dummy" or capabilities.get("draft_load_format") == "dummy":
            training_reasons.append("Dummy model weights cannot establish engine training evidence")
        simulated = capabilities.get("simulate_accept_length", 0)
        if (isinstance(simulated, bool) or not isinstance(simulated, (int, float))
                or simulated > 0 or (isinstance(simulated, float) and not math.isfinite(simulated))):
            training_reasons.append("Simulated or unknown acceptance cannot establish engine training evidence")
    return {
        "schema_version": 1, "capture_dir": str(directory), "valid": valid,
        "eligible_for_training": not training_reasons,
        "fixture_training_only": valid and source == "fixture" and complete_rows > 0,
        "source": source, "row_sources": dict(sources), "rows": rows,
        "complete_rows": complete_rows, "incomplete_rows": incomplete_rows,
        "splits": dict(sorted(splits.items())), "steps": dict(sorted(steps.items())),
        "audit_events": event_count, "excluded_rounds": excluded,
        "exclusion_event_counts": dict(exclusions), "full_round_coverage": full_coverage,
        "coverage_scope": "Armed worker decode rounds reported by bridge_summary; excludes warmup; unknown without summary",
        "training_scope": "Complete observed rows only; exclusions remain part of the capture audit",
        "bridge_summary_present": bool(summaries), "bridge_disabled": bridge_disabled,
        "reasons": reasons, "reason_count": reason_count, "training_reasons": training_reasons,
        "gpu_validated": False, "timing_boundaries_verified": False,
        "source_independently_attested": False, "content_hashes_verified": False,
        "limitations": [
            "Structural/count checks detect malformed data and additions/deletions inconsistent with the final manifest, not arbitrary coherent edits.",
            "Source labels and bridge counters are declared evidence, not cryptographic or independent GPU attestation.",
            "Training eligibility does not establish sampling correctness, unbiased coverage or a performance gain.",
        ],
    }


_CAPTURE_FILES = ("observer.json", "rounds.jsonl", "events.jsonl")
_RUN_CONFIG_FIELDS = frozenset({"run_id", "output_dir", "split"})
_ENGINE_TEXT_FIELDS = (
    "target_model", "target_revision", "draft_model", "draft_revision",
    "sglang_version", "bridge_version", "torch_version", "cuda_runtime", "gpu_name",
    "round_time_scope", "prompt_id_scheme", "feature_history_scope",
)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def _file_hashes(directory: Path) -> dict[str, str]:
    hashes = {}
    for name in _CAPTURE_FILES:
        digest = hashlib.sha256()
        with (directory / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes[name] = digest.hexdigest()
    return hashes


def _matching_provenance(provenance: dict, source: str) -> tuple[dict, list[str]]:
    """Compare declared settings, with a narrow list of run-specific omissions."""
    # Strict round-trip both snapshots nested values and rejects non-finite data.
    result = strict_json_loads(_json_bytes(provenance).decode("utf-8"))
    config = result.get("config")
    if source == "engine":
        for field in _ENGINE_TEXT_FIELDS:
            if not isinstance(result.get(field), str) or not result[field].strip():
                raise ValueError(f"engine merge requires concrete provenance.{field}")
        if not isinstance(result.get("capabilities"), dict) or not result["capabilities"]:
            raise ValueError("engine merge requires concrete provenance.capabilities")
        if not isinstance(result.get("execution_profile"), dict) or not result["execution_profile"]:
            raise ValueError("engine merge requires concrete provenance.execution_profile")
        if not isinstance(config, dict):
            raise ValueError("engine merge requires provenance.config")
        if not isinstance(config.get("mode"), str) or config["mode"] not in {"observe", "collect", "table", "ridge"}:
            raise ValueError("engine merge requires a measured bridge mode")
        if config.get("timing") != "cuda_sync" or result.get("timing_perturbs_execution") is not True:
            raise ValueError("engine merge requires declared cuda_sync calibration timing")
        excluded = result.get("excluded_from_round_time")
        if (not isinstance(excluded, list) or not excluded
                or not all(isinstance(item, str) and item.strip() for item in excluded)):
            raise ValueError("engine merge requires explicit excluded_from_round_time")
        patch = result.get("source_patch")
        if patch is not None and (not isinstance(patch, dict) or patch.get("state") != "applied"):
            raise ValueError("engine source_patch must report the applied bridge")
    ignored = []
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError("provenance.config must be an object")
        ignored = sorted(_RUN_CONFIG_FIELDS | ({"fixed_step"} if config.get("mode") == "collect" else set()))
        result["config"] = {key: value for key, value in config.items() if key not in ignored}
    # Exact installed source hashes remain comparable across installation paths.
    patch = result.get("source_patch")
    if isinstance(patch, dict):
        patch.pop("sglang_root", None)
    return result, ignored


def _exclusive_pair(output: Path, data: bytes, companion: Path, metadata: bytes) -> None:
    """Exclusive creation with cleanup of only files created by this invocation.

    The pair is not an atomic filesystem transaction and does not promise crash
    durability; a consumer needs both files and the matching rows hash.
    """
    created: list[Path] = []
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("xb") as rows_stream:
            created.append(output)
            with companion.open("xb") as metadata_stream:
                created.append(companion)
                rows_stream.write(data)
                metadata_stream.write(metadata)
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise


def merge_captures(run_dirs: Iterable[str | Path], output_path: str | Path, *,
                   allow_fixture: bool = False) -> dict:
    """Audit and merge complete observed rows into an exclusive new dataset.

    Every input is audited before eligibility is checked. All rows, including
    incomplete rows omitted from the output, participate in cross-input split
    leakage checks. Declared engine provenance must be concrete and identical
    except run identity/output/split and collect-mode fixed step. Source labels
    and numeric measurements are preserved; hashes identify file content only.

    Raises ``ValueError`` for invalid, incompatible or changing inputs and
    ``FileExistsError`` if either output already exists. No destination file is
    written before all input validation and leakage checks have passed.
    """
    if not isinstance(allow_fixture, bool):
        raise ValueError("allow_fixture must be boolean")
    if isinstance(run_dirs, (str, bytes, Path)):
        raise ValueError("run_dirs must be an iterable of capture directories")
    directories = [Path(directory).expanduser().resolve() for directory in run_dirs]
    if not directories:
        raise ValueError("at least one capture directory is required")
    if len(set(directories)) != len(directories):
        raise ValueError("duplicate capture directories are not permitted")

    audited = []
    for directory in directories:
        try:
            before = _file_hashes(directory)
        except OSError:
            before = None
        audited.append((directory, before, audit_capture(directory)))
    for directory, before, audit in audited:
        if not audit["valid"]:
            raise ValueError(f"capture {directory} failed audit: " + "; ".join(audit["reasons"]))
        if before is None:
            raise ValueError(f"capture {directory} could not be read consistently")
        if audit["complete_rows"] == 0:
            raise ValueError(f"capture {directory} contains no complete observed rows")
        if audit["source"] == "fixture":
            if not allow_fixture or not audit["fixture_training_only"]:
                raise ValueError("fixture captures require explicit allow_fixture=True")
        elif not audit["eligible_for_training"]:
            raise ValueError(f"capture {directory} is not eligible for training: "
                             + "; ".join(audit["training_reasons"]))
    sources = {audit["source"] for _, _, audit in audited}
    if len(sources) != 1:
        raise ValueError("engine and fixture captures cannot be merged together")
    source = sources.pop()

    all_rows: list[RoundRecord] = []
    inputs = []
    matching = None
    ignored_fields: list[str] = []
    for directory, before, audit in audited:
        failures: list[str] = []
        manifest = _read_object(directory / "observer.json", failures.append)
        provenance = manifest.get("provenance")
        if failures or not isinstance(provenance, dict) or provenance.get("source") != source:
            raise ValueError(f"capture {directory} source/provenance changed after audit")
        signature, ignored = _matching_provenance(provenance, source)
        if matching is None:
            matching, ignored_fields = signature, ignored
        elif _json_bytes(signature) != _json_bytes(matching):
            differences = sorted(key for key in signature.keys() | matching.keys()
                                 if _json_bytes(signature.get(key)) != _json_bytes(matching.get(key)))
            raise ValueError(f"capture provenance differs for {directory}: {', '.join(differences)}")
        rows = [validate_round(value) for _, value in _jsonl(directory / "rounds.jsonl", failures.append)]
        if failures or len(rows) != audit["rows"] or any(row.source != source for row in rows):
            raise ValueError(f"capture {directory} rounds changed after audit")
        config = provenance.get("config", {})
        if source == "engine":
            for row in rows:
                if row.run_id != config.get("run_id") or row.split != config.get("split"):
                    raise ValueError(f"capture {directory} round run_id/split differs from bridge config")
                if config.get("mode") == "collect" and (
                        type(config.get("fixed_step")) is not int
                        or config["fixed_step"] not in (1, 3, 5) or row.step != config["fixed_step"]):
                    raise ValueError(f"capture {directory} round step differs from fixed-step collection config")
        all_rows.extend(rows)
        inputs.append({"capture_dir": str(directory), "file_sha256": before, "audit": audit,
                       "included_complete_rows": sum(row.complete_round for row in rows),
                       "omitted_incomplete_rows": sum(not row.complete_round for row in rows)})
    validate_split_leakage(all_rows)
    # Recheck every input after the last input has been read, so a mutation of an
    # earlier run while processing a later one also prevents output creation.
    for directory, before, _ in audited:
        try:
            after = _file_hashes(directory)
        except OSError as exc:
            raise ValueError(f"capture {directory} changed or became unreadable during merge") from exc
        if before != after:
            raise ValueError(f"capture {directory} changed during merge")
    complete = [row for row in all_rows if row.complete_round]
    payload = b"".join(_json_bytes(row.to_dict()) for row in complete)
    output = Path(output_path).expanduser().absolute()
    companion = output.with_name(output.name + ".captures.json")
    coverages = [audit["full_round_coverage"] for _, _, audit in audited]
    coverage = False if any(item is False for item in coverages) else (True if all(item is True for item in coverages) else None)
    result = {
        "schema_version": 1, "artifact": "specpilot_capture_merge", "valid": True,
        "source": source, "eligible_for_training": source == "engine",
        "fixture_training_only": source == "fixture", "allow_fixture": allow_fixture,
        "output_path": str(output), "captures_path": str(companion), "rows": len(complete),
        "rows_sha256": hashlib.sha256(payload).hexdigest(), "inputs": inputs,
        "matching_provenance": matching, "ignored_config_fields": ignored_fields,
        "ignored_source_patch_fields": ["sglang_root"],
        "splits": dict(sorted(Counter(row.split for row in complete).items())),
        "steps": dict(sorted(Counter(str(row.step) for row in complete).items())),
        "omitted_incomplete_rows": len(all_rows) - len(complete),
        "excluded_rounds": sum(audit["excluded_rounds"] for _, _, audit in audited),
        "full_round_coverage": coverage,
        "training_scope": "Complete observed rows only; each input audit retains its exclusions",
        "input_hashes_match_before_and_after_read": True,
        "gpu_validated": False, "timing_boundaries_verified": False,
        "source_independently_attested": False,
        "limitations": [
            "SHA-256 identifies the merged rows and input file contents, not their authenticity or execution hardware.",
            "Compatibility compares declared provenance; matching GPU names do not identify a physical GPU.",
            "The two exclusive output files are not an atomic transaction or a crash-durability guarantee.",
        ],
    }
    _exclusive_pair(output, payload, companion, _json_bytes(result))
    return result
