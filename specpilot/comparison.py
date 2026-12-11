"""Run-level comparisons with explicit pairing, coverage and evidence limits.

Requests inside one replay share a server, arrival stream and scheduling state.
They are never used as independent bootstrap samples.  This module resamples
whole matched run pairs and keeps every planned failed/missing run visible.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import random
from statistics import mean

from .io import read_json, write_json
from .reporting import build_report


METRICS = {
    "goodput_rps": {"direction": "higher", "unit": "requests/s"},
    "request_throughput_rps": {"direction": "higher", "unit": "requests/s"},
    "output_tokens_per_s": {"direction": "higher", "unit": "tokens/s"},
    "slo_attainment_offered": {"direction": "higher", "unit": "fraction"},
    "completion_rate": {"direction": "higher", "unit": "fraction"},
    "ttft_p50_s": {"direction": "lower", "unit": "seconds"},
    "ttft_p95_s": {"direction": "lower", "unit": "seconds"},
    "ttft_p99_s": {"direction": "lower", "unit": "seconds"},
    "e2e_p95_s": {"direction": "lower", "unit": "seconds"},
    "max_stream_silence_p95_s": {"direction": "lower", "unit": "seconds"},
}
EXPECTED_KEYS = {"trace_sha256", "model", "slo", "offered", "max_workers", "timeout_s"}
RUN_STATUSES = {"passed", "failed", "blocked", "missing", "interrupted", "skipped", "pending"}


def _finite(value: object, *, nonnegative: bool = False) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and (not nonnegative or value >= 0))


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _percentile(values: list[float], probability: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    weight = position - lower
    # Weighted interpolation avoids overflow when finite endpoints have
    # opposite signs and their direct difference would exceed float range.
    return (1 - weight) * values[lower] + weight * values[upper]


def _relative(delta: float, baseline: float, sign: int) -> float | None:
    if baseline <= 0:
        return None
    effect = sign * delta / baseline * 100
    return effect if math.isfinite(effect) else None


def _bootstrap_options(bootstrap_samples: int, confidence: float, seed: int) -> None:
    if (not isinstance(bootstrap_samples, int) or isinstance(bootstrap_samples, bool)
            or not 100 <= bootstrap_samples <= 100000):
        raise ValueError("bootstrap_samples must be an integer from 100 through 100000")
    if not _finite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be finite and between zero and one")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")


def paired_bootstrap(
    baseline: list[float], candidate: list[float], *, direction: str = "higher",
    bootstrap_samples: int = 2000, confidence: float = 0.95, seed: int = 0,
) -> dict:
    """Estimate a paired mean difference and a ratio-of-means improvement.

    Inputs must already be matched independent run aggregates.  Positive
    ``relative_improvement_pct`` always means improvement.  No relative CI is
    emitted if even one resample has a zero baseline denominator; dropping such
    draws would silently condition the reported interval.
    """
    _bootstrap_options(bootstrap_samples, confidence, seed)
    if direction not in {"higher", "lower"}:
        raise ValueError("direction must be higher or lower")
    if len(baseline) != len(candidate):
        raise ValueError("Paired samples must have equal lengths")
    if any(not _finite(value, nonnegative=True) for value in baseline + candidate):
        raise ValueError("Run metric values must be finite, nonnegative numbers")
    count = len(baseline)
    baseline_mean = mean(baseline) if count else None
    candidate_mean = mean(candidate) if count else None
    sign = 1 if direction == "higher" else -1
    difference = candidate_mean - baseline_mean if count else None
    result = {
        "sampling_unit": "paired_independent_run", "direction": direction,
        "paired_runs": count, "baseline_mean": baseline_mean, "candidate_mean": candidate_mean,
        "mean_difference": difference,
        "favorable_change": sign * difference if difference is not None else None,
        "relative_improvement_pct": _relative(difference, baseline_mean, sign) if count else None,
        "relative_effect_definition": "direction * (candidate run-mean - baseline run-mean) / baseline run-mean * 100",
        "ci_status": "insufficient_replicates", "confidence_interval": None,
        "warnings": [],
    }
    if count < 3:
        result["warnings"].append("At least three independent matched runs are required for a bootstrap interval.")
        return result
    if count < 10:
        result["warnings"].append("Fewer than ten run pairs: this bootstrap interval is exploratory and may have poor coverage.")
    rng = random.Random(seed)
    differences, favorable, relatives = [], [], []
    undefined = 0
    for _ in range(bootstrap_samples):
        indices = [rng.randrange(count) for _ in range(count)]
        b = mean(baseline[index] for index in indices)
        c = mean(candidate[index] for index in indices)
        delta = c - b
        differences.append(delta)
        favorable.append(sign * delta)
        effect = _relative(delta, b, sign)
        if effect is None:
            undefined += 1
        else:
            relatives.append(effect)
    alpha = (1 - confidence) / 2

    def interval(values: list[float]) -> list[float]:
        return [_percentile(values, alpha), _percentile(values, 1 - alpha)]

    result["ci_status"] = "available"
    result["confidence_interval"] = {
        "method": "paired_run_percentile_bootstrap", "confidence": confidence,
        "bootstrap_samples": bootstrap_samples, "seed": seed,
        "mean_difference": interval(differences), "favorable_change": interval(favorable),
        "relative_improvement_pct": interval(relatives) if not undefined else None,
        "undefined_relative_resamples": undefined,
        "multiple_comparison_adjustment": "none",
    }
    if undefined:
        result["warnings"].append("Zero baseline or non-finite relative arithmetic in one or more resamples: relative CI is undefined; the absolute interval remains available.")
    return result


def _expected(value: object) -> dict:
    if not isinstance(value, dict) or set(value) != EXPECTED_KEYS:
        raise ValueError("Each run expected object must contain exactly trace_sha256, model, slo, offered, max_workers and timeout_s")
    trace_hash = value["trace_sha256"]
    if not isinstance(trace_hash, str) or len(trace_hash) != 64 or any(c not in "0123456789abcdef" for c in trace_hash):
        raise ValueError("expected.trace_sha256 must be a lowercase SHA256")
    _text(value["model"], "expected.model")
    slo = value["slo"]
    if (not isinstance(slo, dict) or set(slo) != {"ttft_s", "gap_s"}
            or any(not _finite(item, nonnegative=True) for item in slo.values())):
        raise ValueError("expected.slo must contain finite nonnegative ttft_s and gap_s")
    for name in ("offered", "max_workers"):
        if not isinstance(value[name], int) or isinstance(value[name], bool) or value[name] < 1:
            raise ValueError(f"expected.{name} must be a positive integer")
    if not _finite(value["timeout_s"]) or value["timeout_s"] <= 0:
        raise ValueError("expected.timeout_s must be positive and finite")
    return value


def _manifest(manifest: str | Path | dict, baseline: str | None) -> tuple[dict, Path, str]:
    if isinstance(manifest, (str, Path)):
        source = Path(manifest).resolve()
        data, base = read_json(source), source.parent
    elif isinstance(manifest, dict):
        # Copy and reject non-finite/otherwise non-JSON declared metadata.
        data, base = json.loads(_canonical(manifest)), Path.cwd()
    else:
        raise ValueError("Comparison manifest must be a JSON path or an object")
    if (not isinstance(data, dict) or isinstance(data.get("schema_version"), bool)
            or data.get("schema_version") != 1):
        raise ValueError("Comparison manifest schema_version must be 1")
    reference = _text(baseline if baseline is not None else data.get("baseline"), "baseline")
    if not isinstance(data.get("runs"), list) or not data["runs"]:
        raise ValueError("Comparison manifest needs a nonempty runs array including missing planned jobs")
    return data, base, reference


def _metrics(report: dict) -> tuple[dict, dict]:
    values = {name: report[name] for name in METRICS if name in report}
    excluded = {}
    for metric, field, quantile in (
        ("ttft_p50_s", "ttft_s", "p50"), ("ttft_p95_s", "ttft_s", "p95"),
        ("ttft_p99_s", "ttft_s", "p99"), ("e2e_p95_s", "e2e_s", "p95"),
        ("max_stream_silence_p95_s", "max_stream_silence_s", "p95"),
    ):
        distribution = report["latencies_completed_s"][field]
        # A faster failed run must not appear to have better successful-request
        # latency merely because the slow requests disappeared.
        if report["error"] or distribution["count"] != report["offered"]:
            values[metric] = None
            excluded[metric] = "latency_requires_complete_outcomes_and_timestamp_coverage_for_every_offered_request"
        else:
            values[metric] = distribution[quantile]
    if values["output_tokens_per_s"] is None:
        excluded["output_tokens_per_s"] = "trusted_completion_token_usage_or_positive_duration_unavailable"
    for name in METRICS:
        if not _finite(values.get(name), nonnegative=True):
            values[name] = None
            excluded.setdefault(name, "metric_unavailable")
    return values, excluded


def _read_run(entry: dict, base: Path) -> dict:
    if not isinstance(entry, dict):
        raise ValueError("Every runs entry must be an object")
    label = _text(entry.get("label"), "label")
    condition = _text(entry.get("condition_id"), "condition_id")
    replicate = _text(entry.get("replicate_id"), "replicate_id")
    stage = entry.get("stage")
    if stage == "val":
        stage = "validation"
    if stage not in {"validation", "test"}:
        raise ValueError("Comparison stage must be validation (or val) or test")
    declared = entry.get("status", "passed" if entry.get("run_dir") else "missing")
    if declared not in RUN_STATUSES:
        raise ValueError(f"Unknown planned run status: {declared}")
    environment = entry.get("environment")
    if not isinstance(environment, dict) or not environment:
        raise ValueError("Each run needs a nonempty controlled environment identity object")
    expected = _expected(entry.get("expected"))
    pair_id = entry.get("pair_id")
    if pair_id is not None:
        _text(pair_id, "pair_id")
    result = {
        "label": label, "condition_id": condition, "replicate_id": replicate,
        "stage": stage, "pair_id": pair_id, "declared_status": declared,
        "status": "missing" if declared == "pending" else declared,
        "environment": environment, "expected": expected,
        "environment_sha256": hashlib.sha256(_canonical(environment).encode()).hexdigest(),
        "environment_verification": "orchestrator_supplied_identity; not independent hardware attestation",
        "usable": False, "run_dir": None, "run_id": None, "issues": [],
        "metrics": {name: None for name in METRICS}, "metric_exclusions": {},
        "summary": None, "evidence": {},
    }
    if entry.get("run_dir") is None:
        if declared == "passed":
            result["status"] = "invalid"
        result["issues"].append("planned_run_has_no_benchmark_directory")
        return result
    _text(entry["run_dir"], "run_dir")
    directory = Path(entry["run_dir"])
    if not directory.is_absolute():
        directory = base / directory
    directory = directory.resolve()
    result["run_dir"] = str(directory)
    paths = [directory / "metadata.json", directory / "requests.jsonl"]
    if not all(path.is_file() for path in paths):
        result["issues"].append("benchmark_evidence_files_missing")
        if declared == "passed":
            result["status"] = "invalid"
        return result
    try:
        hashes = {path.name: _digest(path) for path in paths}
        metadata = read_json(paths[0])
        report = build_report(directory)
        if hashes != {path.name: _digest(path) for path in paths}:
            raise ValueError("benchmark_evidence_changed_during_read")
        result["evidence"] = {name: {"sha256": digest} for name, digest in hashes.items()}
        if not isinstance(metadata, dict):
            raise ValueError("metadata_must_be_object")
        run_id = metadata.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("benchmark_run_id_missing")
        result["run_id"] = run_id
        result["summary"] = {key: value for key, value in report.items()
                             if key not in {"per_request", "generated_at", "definitions"}}
        result["metrics"], result["metric_exclusions"] = _metrics(report)
        actual = {name: metadata.get(name) for name in EXPECTED_KEYS}
        _expected(actual)
        mismatches = [name for name in sorted(EXPECTED_KEYS) if actual[name] != expected[name]]
        if mismatches:
            result["issues"].append("expected_metadata_mismatch:" + ",".join(mismatches))
        if metadata.get("status") != "finished":
            result["issues"].append("benchmark_run_not_finished")
        if report["missing_outcomes"]:
            result["issues"].append("benchmark_run_has_missing_outcomes")
        if not _finite(metadata.get("duration_s")) or metadata["duration_s"] <= 0:
            result["issues"].append("benchmark_duration_not_positive_finite")
        if declared != "passed":
            result["issues"].append("orchestrator_did_not_mark_run_passed")
        allowed_splits = (["val"], ["validation"]) if stage == "validation" else (["test"],)
        if metadata.get("splits") not in allowed_splits:
            result["issues"].append("benchmark_split_does_not_match_comparison_stage")
        # If the runner records its controlled identity in the raw metadata,
        # require agreement. Older benchmark logs remain labelled declared only.
        if "comparison_environment" in metadata and metadata["comparison_environment"] != environment:
            result["issues"].append("recorded_environment_identity_mismatch")
        result["usable"] = not result["issues"]
        if not result["usable"] and declared == "passed":
            result["status"] = "invalid"
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        result["issues"].append("invalid_benchmark_evidence:" + str(exc))
        if declared == "passed":
            result["status"] = "invalid"
    return result


def _arm(label: str, records: list[dict]) -> dict:
    usable = [record for record in records if record["usable"]]
    statistics = {}
    for name in METRICS:
        values = [record["metrics"][name] for record in usable if record["metrics"][name] is not None]
        statistics[name] = {
            "count": len(values), "mean": mean(values) if values else None,
            "minimum": min(values) if values else None, "maximum": max(values) if values else None,
            "coverage_planned": len(values) / len(records),
        }
    summaries = [record["summary"] for record in records if record["summary"] is not None]
    return {
        "label": label, "planned_runs": len(records), "usable_runs": len(usable),
        "run_status_counts": dict(sorted(Counter(record["status"] for record in records).items())),
        "observed_request_totals": {
            name: sum(summary[name] for summary in summaries)
            for name in ("offered", "complete", "error", "missing_outcomes")
        },
        "request_totals_scope": "observed evidence only; absent runs are not converted to zero requests",
        "metrics": statistics,
    }


def _controlled(record: dict) -> str:
    # Trace may deliberately vary between replicate blocks, but a pair must
    # use the identical bytes. All other controlled factors stay fixed within
    # a condition; treatment configuration belongs to the label, not this hash.
    return _canonical({"environment": record["environment"],
                       **{key: value for key, value in record["expected"].items() if key != "trace_sha256"}})


def _compare_pair_groups(
    baseline: str, candidate: str, references: list[dict], candidates: list[dict], *,
    bootstrap_samples: int, confidence: float, seed: int, group_key: tuple[str, str],
) -> dict:
    left = {record["replicate_id"]: record for record in references}
    right = {record["replicate_id"]: record for record in candidates}
    expected_ids = sorted(set(left) | set(right))
    pairs, inventory = [], []
    for replicate in expected_ids:
        a, b = left.get(replicate), right.get(replicate)
        problems = []
        if a is None or b is None:
            problems.append("arm_missing_from_planned_replicate")
        else:
            if not a["usable"] or not b["usable"]:
                problems.append("one_or_both_runs_unusable")
            if not a["pair_id"] or not b["pair_id"] or a["pair_id"] != b["pair_id"]:
                problems.append("explicit_pair_id_missing_or_mismatched")
            if a["expected"] != b["expected"]:
                problems.append("trace_or_measurement_protocol_mismatch")
            if a["environment"] != b["environment"]:
                problems.append("controlled_environment_mismatch")
            if a["run_id"] is not None and a["run_id"] == b["run_id"]:
                problems.append("same_run_reused_in_pair")
        inventory.append({"replicate_id": replicate, "pair_id": a["pair_id"] if a else (b["pair_id"] if b else None),
                          "usable": not problems, "issues": problems})
        if not problems:
            pairs.append((a, b))
    context_consistent = len({_controlled(record) for record in references + candidates}) == 1
    results = {}
    for metric, specification in METRICS.items():
        eligible = [(a, b) for a, b in pairs if a["metrics"][metric] is not None and b["metrics"][metric] is not None]
        metric_seed = int(hashlib.sha256(_canonical([seed, *group_key, baseline, candidate, metric]).encode()).hexdigest()[:16], 16)
        # Compute descriptives in every case.  Only complete planned paired
        # coverage permits a CI, so failed jobs cannot be silently selected out.
        a_values = [a["metrics"][metric] for a, _ in eligible]
        b_values = [b["metrics"][metric] for _, b in eligible]
        result = paired_bootstrap(a_values, b_values, direction=specification["direction"],
                                  bootstrap_samples=bootstrap_samples, confidence=confidence, seed=metric_seed)
        result.update({"expected_pairs": len(expected_ids), "eligible_pairs": len(eligible),
                       "coverage_planned": len(eligible) / len(expected_ids) if expected_ids else 0,
                       "pair_ids": [a["pair_id"] for a, _ in eligible],
                       "descriptive_scope": "eligible matched pairs only"})
        if not context_consistent:
            result["ci_status"] = "controlled_context_mismatch"
            result["confidence_interval"] = None
            result["warnings"].append("Controlled environment/model/SLO/client protocol varies within this condition.")
        elif len(eligible) != len(expected_ids):
            result["ci_status"] = "incomplete_pair_coverage"
            result["confidence_interval"] = None
            result["warnings"].append("Missing, failed, mismatched, unpaired or metric-unavailable runs suppress this CI; surviving runs are descriptive only.")
        results[metric] = result
    return {
        "baseline": baseline, "candidate": candidate, "expected_pairs": len(expected_ids),
        "complete_pairs": len(pairs), "coverage": len(pairs) / len(expected_ids) if expected_ids else 0,
        "controlled_context_consistent": context_consistent, "pairs": inventory, "metrics": results,
    }


def compare_runs(
    manifest: str | Path | dict, *, baseline: str | None = None,
    bootstrap_samples: int = 2000, confidence: float = 0.95, seed: int = 0,
) -> dict:
    """Compare a planned run manifest without dropping failed/missing entries.

    A manifest has ``schema_version: 1``, ``baseline`` and ``runs``. Each entry
    declares label, condition_id, replicate_id, stage, pair_id, status, run_dir,
    a common controlled environment identity and an exact ``expected`` protocol.
    Run directories contain the existing HTTP benchmark metadata and outcomes.
    Relative paths in a file manifest resolve relative to that manifest.
    """
    _bootstrap_options(bootstrap_samples, confidence, seed)
    data, base, reference = _manifest(manifest, baseline)
    records = [_read_run(entry, base) for entry in data["runs"]]
    keys, paths, run_ids, explicit_pairs = set(), set(), set(), set()
    for record in records:
        key = (record["stage"], record["condition_id"], record["label"], record["replicate_id"])
        if key in keys:
            raise ValueError("Duplicate planned stage/condition/label/replicate entry")
        keys.add(key)
        path = record["run_dir"]
        if path is not None:
            if path in paths:
                raise ValueError("One benchmark directory cannot be reused as independent runs")
            paths.add(path)
        run_id = record["run_id"]
        if run_id is not None:
            if run_id in run_ids:
                raise ValueError("Duplicate benchmark run_id: copied logs cannot become independent replicates")
            run_ids.add(run_id)
        if record["pair_id"] is not None:
            pair_key = (record["stage"], record["condition_id"], record["label"], record["pair_id"])
            if pair_key in explicit_pairs:
                raise ValueError("One pair_id cannot identify multiple replicates of an arm")
            explicit_pairs.add(pair_key)
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["stage"], record["condition_id"])].append(record)
    groups = []
    for key, group_records in sorted(grouped.items()):
        labels = sorted({record["label"] for record in group_records})
        arms = {label: [record for record in group_records if record["label"] == label] for label in labels}
        group = {
            "stage": key[0], "condition_id": key[1], "baseline_present": reference in arms,
            "arms": [_arm(label, arms[label]) for label in labels],
            "comparisons": [_compare_pair_groups(reference, label, arms.get(reference, []), arms[label],
                                                  bootstrap_samples=bootstrap_samples, confidence=confidence,
                                                  seed=seed, group_key=key)
                            for label in labels if label != reference],
        }
        groups.append(group)
    fixture = any(record["summary"] and record["summary"]["fixture_workload"] for record in records)
    warnings = [
        "Intervals resample whole matched runs, never requests; independence across run replicates remains an experimental-design assumption.",
        "Environment matching checks recorded/declarative identities and does not independently attest GPU execution, device identity or kernel dispatch.",
        "A CI requires every planned pair to be valid for that metric and at least three pairs; absent jobs are not assigned artificial zero performance.",
        "Percentile bootstrap intervals are exploratory at small run counts; no multiple-comparison adjustment or causal attribution is provided.",
        "Validation selection and test evaluation must remain separate; this comparison tool never chooses hyperparameters on test results.",
        "Rates use full finite-trace elapsed time, including queue and drain; they do not measure steady-state capacity.",
    ]
    if fixture:
        warnings.append("Fixture workloads are present: these numbers validate accounting/statistics software and are not project performance evidence.")
    if any(record["summary"] and record["summary"]["error"] for record in records):
        warnings.append("Request failures are retained in goodput and completion accounting. Latency comparisons require complete timestamped outcomes for every offered request.")
    if any(record["summary"] and record["summary"]["complete"] < 1000 for record in records):
        warnings.append("At least one run has fewer than 1000 completed requests; its tail percentiles remain descriptive, and run-level bootstrap does not manufacture tail observations.")
    return {
        "schema_version": 1, "format": "specpilot_run_comparison", "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline": reference, "bootstrap_samples": bootstrap_samples, "confidence": confidence, "seed": seed,
        "planned_runs": len(records), "usable_runs": sum(record["usable"] for record in records),
        "run_status_counts": dict(sorted(Counter(record["status"] for record in records).items())),
        "fixture_workload": fixture, "gpu_execution_independently_verified": False,
        "performance_claims_allowed": False, "performance_claim_review_required": True,
        "metric_definitions": METRICS, "groups": groups, "runs": records, "warnings": warnings,
    }


def _html_report(report: dict) -> str:
    def esc(value: object) -> str:
        return html.escape(str(value), quote=True)

    def number(value: object, suffix: str = "") -> str:
        return "Unavailable" if value is None else f"{float(value):.5g}{suffix}"

    sections = []
    for group in report["groups"]:
        arm_rows = "".join("<tr>" + "".join(f"<td>{esc(value)}</td>" for value in (
            arm["label"], f"{arm['usable_runs']} / {arm['planned_runs']}",
            number(arm["metrics"]["goodput_rps"]["mean"]),
            number(arm["metrics"]["output_tokens_per_s"]["mean"]),
            number(arm["metrics"]["ttft_p95_s"]["mean"]),
            json.dumps(arm["run_status_counts"], ensure_ascii=False),
        )) + "</tr>" for arm in group["arms"])
        metric_rows = []
        for comparison in group["comparisons"]:
            for metric, result in comparison["metrics"].items():
                ci = result["confidence_interval"]
                relative = ci["relative_improvement_pct"] if ci else None
                interval = (f"[{number(relative[0])}, {number(relative[1])}]%" if relative else "Unavailable")
                metric_rows.append("<tr>" + "".join(f"<td>{esc(value)}</td>" for value in (
                    comparison["candidate"], metric, result["direction"],
                    f"{result['eligible_pairs']} / {result['expected_pairs']}",
                    number(result["baseline_mean"]), number(result["candidate_mean"]),
                    number(result["relative_improvement_pct"], "%"), interval, result["ci_status"],
                )) + "</tr>")
        sections.append(f"""<section><h2>{esc(group['stage'])} · {esc(group['condition_id'])}</h2>
<p>Per-arm means below use available eligible runs; comparative means use matched pairs only. Missing runs remain in planned denominators.</p>
<div class="scroll"><table><thead><tr><th>Arm</th><th>Usable / planned</th><th>Mean goodput (req/s)</th><th>Mean output tokens/s</th><th>Mean run P95 TTFT (s)</th><th>Run statuses</th></tr></thead><tbody>{arm_rows}</tbody></table></div>
<h3>Paired comparisons against {esc(report['baseline'])}</h3><p>Positive improvement means better in the metric's declared direction. Confidence intervals resample complete runs; these are not per-request intervals.</p>
<div class="scroll"><table><thead><tr><th>Candidate</th><th>Metric</th><th>Better</th><th>Eligible / planned pairs</th><th>Baseline mean</th><th>Candidate mean</th><th>Relative improvement</th><th>{esc(report['confidence'] * 100)}% relative CI</th><th>CI status</th></tr></thead><tbody>{''.join(metric_rows)}</tbody></table></div></section>""")
    run_rows = "".join("<tr>" + "".join(f"<td>{esc(value)}</td>" for value in (
        run["stage"], run["condition_id"], run["label"], run["replicate_id"], run["status"],
        run["summary"]["error"] if run["summary"] else "Unavailable",
        "; ".join(run["issues"]) or "None", run["run_dir"] or "Missing",
    )) + "</tr>" for run in report["runs"])
    warnings = "".join(f"<li>{esc(warning)}</li>" for warning in report["warnings"])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SpecPilot run comparison</title>
<style>body{{font:15px system-ui,sans-serif;color:#142238;background:#f5f7fb;margin:0}}main{{max-width:1450px;margin:auto;padding:28px}}h1,h2{{line-height:1.25}}p,li{{line-height:1.55}}.notice{{background:#fff2d4;border:1px solid #ebd6a3;border-radius:8px;padding:12px 20px}}section{{margin:30px 0}}.scroll{{overflow:auto;background:white}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border:1px solid #dce3ed;text-align:left;padding:9px;vertical-align:top}}th{{background:#e6edf7;white-space:nowrap}}td{{overflow-wrap:anywhere}}.meta{{color:#52617a}}</style></head><body><main><h1>SpecPilot · replicated run comparisons</h1><p class="meta">Planned runs: {report['planned_runs']} · Usable runs: {report['usable_runs']} · Bootstrap draws: {report['bootstrap_samples']} · Seed: {report['seed']} · GPU execution unverified · Fixture workload: {esc(report['fixture_workload'])}</p><div class="notice"><ul>{warnings}</ul></div>{''.join(sections)}<h2>Every planned run</h2><div class="scroll"><table><thead><tr><th>Stage</th><th>Condition</th><th>Arm</th><th>Replicate</th><th>Status</th><th>Observed request errors</th><th>Issues</th><th>Evidence directory</th></tr></thead><tbody>{run_rows}</tbody></table></div><p class="meta">No prompt text or API credentials are embedded. The JSON report includes source-file hashes, planned protocol identities, exclusions, absolute intervals and pairing inventory. Statistical intervals do not replace correctness checks or hardware validation.</p></main></body></html>"""


def write_comparison(
    manifest: str | Path | dict, output_path: str | Path, *, baseline: str | None = None,
    bootstrap_samples: int = 2000, confidence: float = 0.95, seed: int = 0,
) -> dict:
    """Write JSON (``.json``) or escaped, self-contained HTML and return data."""
    report = compare_runs(manifest, baseline=baseline, bootstrap_samples=bootstrap_samples,
                          confidence=confidence, seed=seed)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".json":
        write_json(target, report)
    else:
        target.write_text(_html_report(report), encoding="utf-8")
    return report
