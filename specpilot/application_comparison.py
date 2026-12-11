"""Paired application-run regression decisions with complete offered accounting.

The coordinator supplies reports freshly rebuilt from retained client journals.
This pure evaluator validates their numerical shape and compares whole planned
run pairs. It does not authenticate those reports, private request bodies,
process independence, hardware, or the coordinator's deployment assertions.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from decimal import Decimal, ROUND_CEILING
from fractions import Fraction
import hashlib
import json
import math
import re
import random
from statistics import mean

from .application_workload import validate_public_plan
from .comparison import paired_bootstrap


DEFAULT_GATE = {
    "family_confidence": .95, "bootstrap_samples": 2000, "min_pairs": 5,
    "max_slo_drop": .05, "max_completion_drop": .05,
    "min_slo_attainment": .5, "min_completion_rate": .5,
}
_RUN_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
_RUNTIME_ID = re.compile(r"[0-9a-f]{32}\Z")
_ARM_NAMES = ("baseline", "candidate")
_FRACTIONS = ("slo_attainment_offered", "completion_rate_offered")
_LATENCIES = {"ttft_p95_s": "ttft_s", "e2e_p95_s": "e2e_s",
              "stream_silence_p95_s": "max_stream_silence_s"}


def _fields(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("invalid_application_comparison_" + name)


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("invalid_application_comparison_" + name)
    return value


def _number(value, low, high, name):
    if type(value) not in (int, float):
        raise ValueError("invalid_application_comparison_" + name)
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise ValueError("invalid_application_comparison_" + name) from None
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError("invalid_application_comparison_" + name)
    return result


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def validate_application_gate(value):
    """Validate the exact frozen gate policy, returning a detached snapshot.

    Margins are absolute fractions, not relative percentages. All groups use
    the same policy. Confidence is a family target for Bonferroni-adjusted
    exploratory percentile intervals, not a finite-sample coverage guarantee.
    """
    _fields(value, DEFAULT_GATE, "gate_fields")
    result = {
        "family_confidence": _number(value["family_confidence"], .8, .999, "family_confidence"),
        "bootstrap_samples": _integer(value["bootstrap_samples"], 100, 20000, "bootstrap_samples"),
        "min_pairs": _integer(value["min_pairs"], 5, 20, "min_pairs"),
    }
    for name in ("max_slo_drop", "max_completion_drop", "min_slo_attainment", "min_completion_rate"):
        result[name] = _number(value[name], 0, 1, name)
    return result


def _plan(value):
    _fields(value, {"schema_version", "schedule", "gate", "seed", "slots"}, "plan_fields")
    _integer(value["schema_version"], 1, 1, "schema_version")
    schedule = validate_public_plan(value["schedule"])
    gate = validate_application_gate(value["gate"])
    seed = _integer(value["seed"], 0, 2**32 - 1, "seed")
    slots = value["slots"]
    if not isinstance(slots, list) or not 10 <= len(slots) <= 40 or len(slots) % 2:
        raise ValueError("invalid_application_comparison_slots")
    for index, slot in enumerate(slots):
        _fields(slot, {"slot_id", "pair_id", "arm", "position"}, "slot_fields")
        if (slot["slot_id"] != f"s{index + 1:03d}"
                or slot["pair_id"] != f"p{index // 2 + 1:03d}"
                or type(slot["position"]) is not int or slot["position"] != index % 2
                or slot["arm"] not in _ARM_NAMES):
            raise ValueError("invalid_application_comparison_slot_identity")
        if index % 2 and slot["arm"] == slots[index - 1]["arm"]:
            raise ValueError("invalid_application_comparison_pair_arms")
    return {"schema_version": 1, "schedule": schedule, "gate": gate,
            "seed": seed, "slots": deepcopy(slots)}


def _groups(schedule):
    rows = schedule["requests"]
    groups = {"overall": rows}
    groups.update({"tenant:" + name: [row for row in rows if row["tenant_id"] == name]
                   for name in sorted({row["tenant_id"] for row in rows})})
    groups.update({"workload:" + name: [row for row in rows if row["workload"] == name]
                   for name in sorted({row["workload"] for row in rows})})
    return groups


def application_guard_resolution(schedule, gate):
    """Report the predeclared family's finite-bootstrap tail resolution.

    Five expected resamples per adjusted tail is a numerical resolution floor,
    not a guarantee of statistical coverage. Decimal arithmetic keeps exact
    boundary choices such as .95 / ten guards / 2,000 draws deterministic.
    """
    schedule = validate_public_plan(schedule)
    gate = validate_application_gate(gate)
    count = 2 * len(_groups(schedule))
    error = Decimal(1) - Decimal(str(gate["family_confidence"]))
    required = int((Decimal(10 * count) / error).to_integral_value(rounding=ROUND_CEILING))
    expected = Decimal(gate["bootstrap_samples"]) * error / Decimal(2 * count)
    return {"guard_count": count,
            "adjusted_confidence": 1 - (1 - gate["family_confidence"]) / count,
            "minimum_bootstrap_samples": required, "expected_tail_draws": float(expected),
            "minimum_expected_tail_draws": 5,
            "adequate": gate["bootstrap_samples"] >= required}


def _summary_metrics(value, offered, duration, accounting):
    if not isinstance(value, dict):
        raise ValueError("invalid_summary")
    if type(value.get("offered")) is not int or value["offered"] != offered:
        raise ValueError("offered_mismatch")
    complete = _integer(value.get("complete"), 0, offered, "complete")
    good = _integer(value.get("good_requests"), 0, complete, "good_requests")
    if type(value.get("error")) is not int or value["error"] != offered - complete:
        raise ValueError("error_count_mismatch")
    missing = _integer(value.get("missing_outcomes"), 0, offered - complete, "missing_outcomes")
    metrics = {"slo_attainment_offered": good / offered,
               "completion_rate_offered": complete / offered,
               "goodput_rps": good / duration if accounting and duration and duration > 0 else None}
    for key, expected in metrics.items():
        actual = value.get(key)
        if expected is None:
            if actual is not None:
                raise ValueError("rate_without_complete_accounting")
        elif type(actual) not in (int, float) or not math.isfinite(actual) or actual != expected:
            raise ValueError("count_metric_mismatch")
    return {"offered": offered, "complete": complete, "good_requests": good,
            "missing_outcomes": missing, **metrics}


def _extract_report(report, schedule, groups, schedule_sha):
    """Select only bounded public fields; never echo arbitrary report metadata."""
    if (not isinstance(report, dict) or type(report.get("schema_version")) is not int
            or report["schema_version"] != 1 or report.get("operation") != "application_report"
            or report.get("measurement_source") != "client_http"):
        raise ValueError("wrong_report_type")
    run_id = report.get("run_id")
    if not isinstance(run_id, str) or _RUN_ID.fullmatch(run_id) is None:
        raise ValueError("invalid_client_run_identity")
    if report.get("schedule_sha256") != schedule_sha:
        raise ValueError("public_schedule_mismatch")
    for name in ("evidence_valid", "accounting_complete", "capture_complete", "delivery_accounting_complete"):
        if type(report.get(name)) is not bool:
            raise ValueError("invalid_report_boolean")
    duration = report.get("duration_s")
    if duration is not None:
        duration = _number(duration, 0, 2**63 / 1e9, "duration_s")
    accounting = report["accounting_complete"]
    if accounting and (not report["capture_complete"] or duration is None or duration <= 0):
        raise ValueError("invalid_complete_accounting")
    expected_tenants = {row["tenant_id"] for row in schedule["requests"]}
    expected_workloads = {row["workload"] for row in schedule["requests"]}
    for key, expected in (("per_tenant", expected_tenants), ("per_workload", expected_workloads)):
        if not isinstance(report.get(key), dict) or set(report[key]) != expected:
            raise ValueError("group_inventory_mismatch")
    values = {}
    for scope, rows in groups.items():
        group = report if scope == "overall" else report[
            "per_tenant" if scope.startswith("tenant:") else "per_workload"][scope.split(":", 1)[1]]
        values[scope] = _summary_metrics(group, len(rows), duration, accounting)
    for prefix in ("tenant:", "workload:"):
        for field in ("offered", "complete", "good_requests", "missing_outcomes"):
            if sum(data[field] for key, data in values.items() if key.startswith(prefix)) != values["overall"][field]:
                raise ValueError("group_totals_mismatch")
    if accounting and values["overall"]["missing_outcomes"]:
        raise ValueError("complete_accounting_has_missing_outcomes")
    latency = {}
    for metric, name in _LATENCIES.items():
        distribution = report.get("latencies_completed_s", {}).get(name)
        if not isinstance(distribution, dict):
            raise ValueError("invalid_latency_distribution")
        count = _integer(distribution.get("count"), 0, values["overall"]["complete"], "latency_count")
        p95 = distribution.get("p95")
        if count == 0:
            if p95 is not None:
                raise ValueError("invalid_empty_latency_distribution")
        else:
            p95 = _number(p95, 0, 2**63 / 1e9, "latency_p95")
        latency[metric] = p95 if count == len(schedule["requests"]) == values["overall"]["complete"] else None
    return {"run_id": run_id, "duration_s": duration,
            "accounting_complete": accounting,
            "evidence_valid": report["evidence_valid"] and report["delivery_accounting_complete"],
            "metrics": values, "latencies": latency}


def _observations(value, slots, schedule, groups, schedule_sha):
    if not isinstance(value, list) or len(value) > len(slots):
        raise ValueError("invalid_application_comparison_observations")
    expected = {slot["slot_id"] for slot in slots}
    observed = {}
    for row in value:
        _fields(row, {"slot_id", "status", "report", "runtime_id", "controls_verified"}, "observation_fields")
        if not isinstance(row["slot_id"], str) or row["slot_id"] not in expected or row["slot_id"] in observed:
            raise ValueError("unknown_or_duplicate_application_comparison_slot")
        if row["status"] not in {"finished", "missing", "failed", "interrupted"}:
            raise ValueError("invalid_application_comparison_status")
        if type(row["controls_verified"]) is not bool:
            raise ValueError("invalid_application_comparison_controls_verified")
        runtime_id = row["runtime_id"]
        if runtime_id is not None and (not isinstance(runtime_id, str) or _RUNTIME_ID.fullmatch(runtime_id) is None):
            raise ValueError("invalid_application_comparison_runtime_id")
        observed[row["slot_id"]] = row
    records = []
    for slot in slots:
        row = observed.get(slot["slot_id"], {"status": "missing", "report": None,
                                         "runtime_id": None, "controls_verified": False})
        record = {**slot, "status": row["status"], "runtime_id": row["runtime_id"],
                  "controls_verified": row["controls_verified"], "run_id": None,
                  "duration_s": None, "accounting_complete": False, "evidence_valid": False,
                  "metrics": {}, "latencies": {}, "observed_usable": False, "usable": False, "issues": []}
        if row["report"] is not None:
            try:
                record.update(_extract_report(row["report"], schedule, groups, schedule_sha))
            except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
                record["issues"].append("invalid_or_mismatched_application_report")
        else:
            record["issues"].append("application_report_missing")
        if row["status"] != "finished":
            record["issues"].append("planned_execution_not_finished")
        if not record["evidence_valid"]:
            record["issues"].append("application_evidence_not_valid")
        if not record["accounting_complete"]:
            record["issues"].append("application_accounting_incomplete")
        if not row["controls_verified"]:
            record["issues"].append("deployment_controls_unverified")
        if row["runtime_id"] is None:
            record["issues"].append("fresh_gateway_runtime_unverified")
        records.append(record)
    for field, reason in (("run_id", "client_run_identity_reused"),
                          ("runtime_id", "gateway_runtime_identity_reused")):
        counts = Counter(row[field] for row in records if row[field] is not None)
        for record in records:
            if record[field] is not None and counts[record[field]] > 1:
                record["issues"].append(reason)
    observational_blockers = {"invalid_or_mismatched_application_report", "application_report_missing",
        "planned_execution_not_finished", "application_evidence_not_valid", "application_accounting_incomplete",
        "client_run_identity_reused"}
    for record in records:
        record["observed_usable"] = not observational_blockers.intersection(record["issues"])
        record["usable"] = not record["issues"]
    return records


def _estimate(records, scope, metric, *, policy, seed, confidence, expected_pairs, latency=False, resolution=True):
    paired, pair_ids = [], []
    for index in range(0, len(records), 2):
        pair = {row["arm"]: row for row in records[index:index + 2]}
        baseline, candidate = pair["baseline"], pair["candidate"]
        if not baseline["observed_usable"] or not candidate["observed_usable"]:
            continue
        if latency:
            a, b = baseline["latencies"][metric], candidate["latencies"][metric]
        else:
            a, b = baseline["metrics"][scope][metric], candidate["metrics"][scope][metric]
        if a is not None and b is not None:
            paired.append((a, b))
            pair_ids.append(baseline["pair_id"])
    derived_seed = int(hashlib.sha256(_canonical([seed, scope, metric])).hexdigest()[:16], 16)
    result = paired_bootstrap([a for a, _ in paired], [b for _, b in paired],
        direction="lower" if latency else "higher", bootstrap_samples=policy["bootstrap_samples"],
        confidence=confidence, seed=derived_seed)
    result.update(expected_pairs=expected_pairs, eligible_pairs=len(paired), pair_ids=pair_ids,
                  coverage_planned=len(paired) / expected_pairs,
                  descriptive_scope="eligible whole matched application runs only",
                  independence_basis="coordinator_checked_distinct_gateway_runtime_ids; not independent attestation")
    if len(paired) != expected_pairs:
        result.update(ci_status="incomplete_pair_coverage", confidence_interval=None)
    elif not all(row["usable"] for row in records):
        result.update(ci_status="deployment_or_runtime_independence_unverified", confidence_interval=None)
    elif expected_pairs < policy["min_pairs"]:
        result.update(ci_status="insufficient_planned_pairs", confidence_interval=None)
    elif not resolution:
        result.update(ci_status="insufficient_bootstrap_resolution", confidence_interval=None)
    return result


def _exact_guard_interval(records, scope, metric, *, policy, seed, guard_count):
    """Use exact offered-count differences for a frozen fraction-margin decision.

    Each group has a fixed offered count in every arm/run. A paired bootstrap
    draw is therefore one integer sum divided by (offered * pairs). Regenerating
    the shared helper's identical random index stream avoids binary subtraction
    moving an exact .95 - 1 result across a declared -.05 boundary. The ordinary
    floating estimates remain separately labelled descriptive statistics.
    """
    differences = []
    offered = None
    field = "good_requests" if metric == "slo_attainment_offered" else "complete"
    for index in range(0, len(records), 2):
        pair = {record["arm"]: record for record in records[index:index + 2]}
        baseline = pair["baseline"]["metrics"][scope]
        candidate = pair["candidate"]["metrics"][scope]
        offered = baseline["offered"]
        differences.append(candidate[field] - baseline[field])
    count = len(differences)
    derived_seed = int(hashlib.sha256(_canonical([seed, scope, metric])).hexdigest()[:16], 16)
    rng = random.Random(derived_seed)
    sums = sorted(sum(differences[rng.randrange(count)] for _ in range(count))
                  for _ in range(policy["bootstrap_samples"]))
    tail = (Fraction(1) - Fraction(str(policy["family_confidence"]))) / (2 * guard_count)

    def quantile(probability):
        position = (len(sums) - 1) * probability
        low = position.numerator // position.denominator
        high = -(-position.numerator // position.denominator)
        weight = position - low
        return (sums[low] * (1 - weight) + sums[high] * weight) / (offered * count)

    lower, upper = quantile(tail), quantile(1 - tail)

    def rational(value):
        return {"numerator": value.numerator, "denominator": value.denominator}

    evidence = {"method": "paired_run_percentile_bootstrap_exact_count_arithmetic",
        "lower": rational(lower), "upper": rational(upper),
        "display_interval": [float(lower), float(upper)],
        "individual_tail_probability": rational(tail),
        "bootstrap_samples": policy["bootstrap_samples"], "seed": derived_seed,
        "paired_runs": count, "offered_per_group_run": offered,
        "mean_difference": rational(Fraction(sum(differences), offered * count))}
    return lower, upper, evidence


def evaluate_application_comparison(plan, observations):
    """Evaluate a frozen two-arm plan against its complete execution inventory.

    Inputs are the coordinator's public schedule, policy and ordered slots plus
    freshly replayed reports. Missing observations remain planned missing runs.
    A distinct runtime identity and matched controls are consistency conditions,
    not evidence of independent random sampling or end-to-end model execution.
    """
    plan = _plan(plan)
    schedule, policy, slots = plan["schedule"], plan["gate"], plan["slots"]
    groups = _groups(schedule)
    schedule_sha = hashlib.sha256(_canonical(schedule)).hexdigest()
    records = _observations(observations, slots, schedule, groups, schedule_sha)
    pairs = len(slots) // 2
    coverage = all(row["usable"] for row in records)
    resolution = application_guard_resolution(schedule, policy)
    guard_count = resolution["guard_count"]
    adjusted = resolution["adjusted_confidence"]
    grouped, guards = {}, []
    baseline_floors, candidate_floors = True, True
    for scope, rows in groups.items():
        metrics = {}
        arm_totals = {}
        for arm in _ARM_NAMES:
            arm_records = [record for record in records if record["arm"] == arm]
            available = [record["metrics"][scope] for record in arm_records if scope in record["metrics"]]
            arm_totals[arm] = {"planned_runs": pairs, "observed_runs": len(available),
                "usable_runs": sum(record["usable"] for record in arm_records),
                "offered_in_observed_runs": sum(data["offered"] for data in available),
                "complete_in_observed_runs": sum(data["complete"] for data in available),
                "good_in_observed_runs": sum(data["good_requests"] for data in available)}
        for metric in (*_FRACTIONS, "goodput_rps"):
            is_guard = metric in _FRACTIONS
            estimate = _estimate(records, scope, metric, policy=policy, seed=plan["seed"],
                confidence=adjusted if is_guard else policy["family_confidence"], expected_pairs=pairs,
                resolution=resolution["adequate"] if is_guard else True)
            if is_guard:
                estimate["multiple_comparison_adjustment"] = "bonferroni_predeclared_guard_family"
                if estimate["confidence_interval"]:
                    estimate["confidence_interval"]["multiple_comparison_adjustment"] = "bonferroni_predeclared_guard_family"
                slo = metric == "slo_attainment_offered"
                margin = policy["max_slo_drop" if slo else "max_completion_drop"]
                floor = policy["min_slo_attainment" if slo else "min_completion_rate"]
                floors = {}
                for arm in _ARM_NAMES:
                    arm_records = [record for record in records if record["arm"] == arm]
                    floor_values = [record["metrics"][scope][metric] for record in arm_records if scope in record["metrics"]]
                    floors[arm] = len(floor_values) == pairs and all(value >= floor for value in floor_values)
                baseline_floors &= floors["baseline"]
                candidate_floors &= floors["candidate"]
                exact = None
                bounds = None
                if estimate["confidence_interval"] is not None:
                    lower, upper, exact = _exact_guard_interval(records, scope, metric,
                        policy=policy, seed=plan["seed"], guard_count=guard_count)
                    bounds = exact["display_interval"]
                if not coverage or exact is None:
                    outcome = "inconclusive"
                elif not floors["candidate"] or upper < -Fraction(str(margin)):
                    outcome = "regression"
                elif lower >= -Fraction(str(margin)):
                    outcome = "nonregression"
                else:
                    outcome = "inconclusive"
                guards.append({"scope": scope, "metric": metric, "max_allowed_drop": margin,
                    "minimum_per_run_fraction": floor, "baseline_floor_passed": floors["baseline"],
                    "candidate_floor_passed": floors["candidate"], "result": outcome,
                    "mean_difference_interval": bounds, "exact_decision_interval": exact,
                    "comparison": estimate})
            else:
                estimate["decision_role"] = "descriptive_only; no promotion or regression threshold"
            metrics[metric] = estimate
        grouped[scope] = {"offered_per_run": len(rows), "arms": arm_totals, "metrics": metrics}
    latency = {metric: _estimate(records, "overall", metric, policy=policy, seed=plan["seed"],
                    confidence=policy["family_confidence"], expected_pairs=pairs, latency=True)
               for metric in _LATENCIES}
    for value in latency.values():
        value["decision_role"] = "descriptive_only; every offered request must complete with timestamps"
    baseline_qualified = (all(record["usable"] for record in records if record["arm"] == "baseline")
                          and baseline_floors and pairs >= policy["min_pairs"])
    reasons = []
    if not coverage:
        decision = "inconclusive"
        reasons.append("incomplete_or_unverified_planned_evidence")
    elif pairs < policy["min_pairs"]:
        decision = "inconclusive"
        reasons.append("insufficient_planned_pairs")
    elif not resolution["adequate"]:
        decision = "inconclusive"
        reasons.append("insufficient_bootstrap_resolution")
    elif any(guard["result"] == "regression" for guard in guards):
        decision = "regression"
        reasons.append("candidate_floor_or_noninferiority_margin_failed")
    elif not baseline_qualified:
        decision = "inconclusive"
        reasons.append("baseline_not_qualified")
    elif all(guard["result"] == "nonregression" for guard in guards):
        decision = "pass"
        reasons.append("every_predeclared_guard_passed")
    else:
        decision = "inconclusive"
        reasons.append("uncertainty_overlaps_noninferiority_margin")
    recommendation = ("candidate_eligible_for_review" if decision == "pass" else
                      "retain_qualified_baseline" if baseline_qualified else
                      "block_promotion_and_qualify_baseline")
    return {
        "schema_version": 1, "operation": "application_comparison",
        "decision": decision, "passed": decision == "pass", "recommendation": recommendation,
        "decision_reasons": reasons, "baseline_qualified": baseline_qualified,
        "baseline_floors_passed": baseline_floors, "candidate_floors_passed": candidate_floors,
        "coverage_complete": coverage, "planned_pairs": pairs, "planned_runs": len(slots),
        "observed_runs": sum(record["run_id"] is not None for record in records),
        "usable_runs": sum(record["usable"] for record in records),
        "status_counts": dict(sorted(Counter(record["status"] for record in records).items())),
        "observationally_usable_runs": sum(record["observed_usable"] for record in records),
        "schedule_sha256": schedule_sha, "gate": policy, "seed": plan["seed"],
        "guard_count": guard_count, "adjusted_confidence": adjusted, "bootstrap_resolution": resolution,
        "multiple_comparison_adjustment": "bonferroni_predeclared_guard_family",
        "groups": grouped, "guards": guards, "latency_comparisons": latency, "runs": records,
        "private_request_bodies_bound": False, "runtime_independence_attested": False,
        "deployment_source_attested": False, "gpu_execution_verified": False,
        "model_quality_evaluated": False, "performance_claims_allowed": False,
        "automatic_deployment_performed": False,
        "definitions": {
            "decision": "Predeclared observed per-run floors and paired run-mean noninferiority margins; pass permits review, never automatic deployment.",
            "fractions": "All offered requests remain in each run/group denominator, including HTTP failures, no-attempt expiry and missing terminals.",
            "missing_runs": "Missing runs stay in planned pair coverage; their performance is unavailable and is never invented as zero.",
            "pairing": "One baseline and candidate per planned block, whole-run resampling; fresh gateway IDs are checked consistency, not proof of statistical independence.",
            "noninferiority": "Candidate minus baseline absolute fraction; CI lower bound >= negative margin passes, upper bound < negative margin regresses, overlap is inconclusive.",
            "decision_arithmetic": "Guard decisions use exact integer offered-count differences and rational percentile interpolation with the same paired bootstrap indices; ordinary floating estimates remain descriptive and can differ by rounding.",
            "floors": "Every observed run and every predeclared tenant/workload/global group must meet the frozen minimum fraction; observed floors are not population guarantees.",
            "latency": "Mean of run-level P95s, available only when every offered request completes with timestamps in every planned pair; survivor latencies never qualify a comparison.",
            "goodput": "Equal-weight mean of finite-run all-offered goodput, including queue/drain; descriptive, not steady-state capacity or a gate metric.",
            "fallback": "Baseline qualification checks this same complete evidence and frozen per-run floors; no rollback action or general rollback safety is attested.",
        },
        "warnings": [
            "Intervals resample whole matched runs, never individual requests; serial runs can remain dependent despite distinct gateway processes.",
            "Bonferroni allocates the family error budget across the frozen SLO/completion guards; percentile bootstrap coverage is approximate and is not a finite-sample guarantee.",
            "Fewer than ten pairs yields exploratory uncertainty; repeated inspection or policy tuning on these outcomes invalidates a predeclared acceptance interpretation.",
            "Goodput and latency intervals are descriptive and unadjusted; only the predeclared SLO/completion guard family controls this decision.",
            "The coordinator checks declared runtime controls; this evaluator does not authenticate source files, runtime identity, private payload equality, hardware or model execution.",
            "The recommendation never changes a running deployment. Synthetic CPU protocol results do not establish model quality, GPU speed or production capacity.",
        ],
    }
