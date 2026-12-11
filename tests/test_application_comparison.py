"""Frozen repeated-run decisions from actual sealed synthetic client journals.

Deterministic fixture timestamps validate numerical contracts only. They do not
claim application/runtime performance or statistically independent production
samples. The separate deployment acceptance exercises actual TLS and restarts.
"""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import uuid

from specpilot.application import _file_record, _write_new, replay_application_run
from specpilot.application_comparison import (
    DEFAULT_GATE, application_guard_resolution, evaluate_application_comparison,
    validate_application_gate,
)
from specpilot.application_workload import public_plan
from specpilot.observability import RequestJournal


def schedule(count=8):
    return public_plan({"schema_version": 1, "model": "private-model-canary", "max_concurrency": count,
        "requests": [{"tenant": "private-tenant-" + str(index % 2),
            "workload": "coding" if index % 2 == 0 else "rag", "arrival_s": 0,
            "messages": [{"role": "user", "content": "private-prompt-canary"}],
            "deadline_s": 3, "max_tokens": 16,
            "slo": {"ttft_s": .5, "gap_s": .5, "e2e_s": 2}}
            for index in range(count)]})


def experiment_plan(pairs=5):
    return {"schema_version": 1, "schedule": schedule(), "seed": 2026,
        "gate": {**DEFAULT_GATE, "family_confidence": .8, "bootstrap_samples": 500},
        "slots": [{"slot_id": f"s{index + 1:03d}", "pair_id": f"p{index // 2 + 1:03d}",
                   "arm": ("baseline", "candidate")[index % 2 if index // 2 % 2 == 0 else 1 - index % 2],
                   "position": index % 2} for index in range(pairs * 2)]}


class ApplicationComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.counter = 0

    def capture(self, planned, *, failures=(), misses=(), incomplete=False, duration=1., slow=()):
        self.counter += 1
        root = self.root / str(self.counter)
        root.mkdir()
        _write_new(root / "plan.json", planned)
        journal = RequestJournal(root / "observations", run_id=str(uuid.UUID(int=self.counter)),
                                 producer="application_client", origin_ns=0)
        deliveries = []
        for row in planned["requests"]:
            journal.emit("request_registered", row["request_id"], observed_ns=0,
                         planned_ns=0, completion_rule="content_finish_usage_done")
        for index, row in enumerate(planned["requests"]):
            if index in misses:
                continue
            request_id = row["request_id"]
            attempt = request_id + "-attempt-1"

            def emit(kind, offset, has_attempt=False, **data):
                journal.emit(kind, request_id, attempt_id=attempt if has_attempt else None,
                             observed_ns=round(offset * 1e9), **data)

            emit("request_queued", 0)
            emit("attempt_started", .01, True, attempt_index=1)
            if index in failures:
                emit("response_headers", .02, True, http_status=429)
                emit("attempt_finished", .03, True, outcome="http_error")
                emit("request_finished", .04, outcome="http_error")
                outcome = "http_error"
            else:
                content = .8 if index in slow else .1
                emit("response_headers", .02, True, http_status=200)
                emit("content_observed", content, True, content_index=1, content_bytes=12)
                emit("finish_observed", content + .01, True, finish_reason="stop")
                emit("usage_observed", content + .02, True, completion_tokens=4)
                emit("done_observed", content + .03, True)
                emit("attempt_finished", content + .04, True, outcome="completed")
                emit("request_finished", content + .05, outcome="completed")
                outcome = "completed"
            deliveries.append({"request_id": request_id, "gateway_request_id": None,
                "attempt_id": attempt, "attempted": True, "outcome": outcome})
        with patch.object(journal, "now_ns", return_value=round(duration * 1e9)):
            observed = journal.close(completed=not incomplete)
        self.assertTrue(observed["valid"], observed["blockers"])
        _write_new(root / "delivery.json", {"schema_version": 1, "requests": deliveries})
        _write_new(root / "run.json", {"schema_version": 1, "operation": "application_run",
            "files": [_file_record(root, name) for name in sorted(("plan.json", "delivery.json",
                "observations/events.jsonl", "observations/journal.json"))]})
        return replay_application_run(root)

    def observations(self, plan, *, baseline_failures=(0, 1, 2, 3), candidate_failures=()):
        rows = []
        for slot in plan["slots"]:
            report = self.capture(plan["schedule"], failures=baseline_failures if slot["arm"] == "baseline" else candidate_failures)
            rows.append({"slot_id": slot["slot_id"], "status": "finished", "report": report,
                         "runtime_id": f"{self.counter:032x}", "controls_verified": True})
        return rows

    def evaluate(self, plan=None, observations=None):
        plan = plan or experiment_plan()
        return evaluate_application_comparison(plan, observations if observations is not None else self.observations(plan))

    def test_five_pairs_use_whole_runs_and_all_frozen_groups(self):
        result = self.evaluate()
        self.assertEqual(result["decision"], "pass")
        self.assertTrue(result["passed"])
        self.assertEqual((result["planned_pairs"], result["planned_runs"], result["usable_runs"]), (5, 10, 10))
        self.assertEqual(result["guard_count"], 10)
        self.assertEqual(result["adjusted_confidence"], .98)
        self.assertTrue(result["bootstrap_resolution"]["adequate"])
        self.assertEqual(result["bootstrap_resolution"]["expected_tail_draws"], 5)
        self.assertEqual(set(result["groups"]), {"overall", "tenant:t001", "tenant:t002", "workload:coding", "workload:rag"})
        metric = result["groups"]["overall"]["metrics"]["slo_attainment_offered"]
        self.assertEqual(metric["sampling_unit"], "paired_independent_run")
        self.assertEqual((metric["baseline_mean"], metric["candidate_mean"]), (.5, 1.))
        self.assertEqual(metric["confidence_interval"]["mean_difference"], [.5, .5])
        self.assertEqual(metric["confidence_interval"]["multiple_comparison_adjustment"], "bonferroni_predeclared_guard_family")
        self.assertEqual(result["groups"]["overall"]["arms"]["baseline"]["offered_in_observed_runs"], 40)
        self.assertEqual(result["groups"]["overall"]["arms"]["baseline"]["good_in_observed_runs"], 20)
        self.assertEqual(result["recommendation"], "candidate_eligible_for_review")

    def test_reverse_observed_arms_identifies_regression_without_reexecuting(self):
        plan = experiment_plan()
        result = self.evaluate(plan, self.observations(plan, baseline_failures=(), candidate_failures=(0, 1, 2, 3)))
        self.assertEqual(result["decision"], "regression")
        self.assertTrue(result["baseline_qualified"])
        self.assertEqual(result["recommendation"], "retain_qualified_baseline")
        self.assertTrue(result["candidate_floors_passed"])
        self.assertTrue(all(guard["result"] == "regression" for guard in result["guards"]))

    def test_missing_planned_run_suppresses_intervals_without_inventing_zero(self):
        plan = experiment_plan()
        rows = self.observations(plan)
        omitted = next(row for slot, row in zip(plan["slots"], rows) if slot["arm"] == "candidate")
        rows.remove(omitted)
        result = self.evaluate(plan, rows)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertEqual((result["planned_runs"], result["observed_runs"], result["usable_runs"]), (10, 9, 9))
        self.assertTrue(result["baseline_qualified"])
        self.assertEqual(result["recommendation"], "retain_qualified_baseline")
        metric = result["guards"][0]["comparison"]
        self.assertEqual((metric["expected_pairs"], metric["eligible_pairs"]), (5, 4))
        self.assertEqual(metric["candidate_mean"], 1)
        self.assertIsNone(metric["confidence_interval"])
        self.assertEqual(result["status_counts"]["missing"], 1)

    def test_partial_capture_retains_offered_counts_and_cannot_qualify(self):
        plan = experiment_plan()
        rows = self.observations(plan)
        rows[-1]["report"] = self.capture(plan["schedule"], misses=(7,), incomplete=True)
        result = self.evaluate(plan, rows)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertEqual(result["groups"]["overall"]["arms"][plan["slots"][-1]["arm"]]["offered_in_observed_runs"], 40)
        self.assertEqual(result["runs"][-1]["metrics"]["overall"]["missing_outcomes"], 1)
        self.assertFalse(result["runs"][-1]["usable"])
        self.assertIsNone(result["guards"][0]["comparison"]["confidence_interval"])

    def test_request_failures_are_valid_observations_and_not_failed_executions(self):
        result = self.evaluate()
        self.assertEqual(result["status_counts"], {"finished": 10})
        self.assertTrue(all(row["usable"] for row in result["runs"]))
        self.assertTrue(result["baseline_qualified"])
        for comparison in result["latency_comparisons"].values():
            self.assertEqual(comparison["eligible_pairs"], 0)
            self.assertIsNone(comparison["confidence_interval"])

    def test_failed_hook_cannot_disappear_behind_successful_request_report(self):
        plan = experiment_plan()
        rows = self.observations(plan)
        rows[-1]["status"] = "failed"
        result = self.evaluate(plan, rows)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertFalse(result["runs"][-1]["usable"])
        self.assertEqual(result["runs"][-1]["metrics"]["overall"]["good_requests"], 8)

    def test_duplicate_client_identity_is_not_independent_replication(self):
        plan = experiment_plan()
        rows = self.observations(plan)
        rows[1]["report"]["run_id"] = rows[0]["report"]["run_id"]
        result = self.evaluate(plan, rows)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertIn("client_run_identity_reused", result["runs"][0]["issues"])
        self.assertFalse(result["runs"][0]["observed_usable"])
        self.assertEqual(result["usable_runs"], 8)

    def test_reused_gateway_runtime_keeps_descriptive_means_but_no_interval(self):
        plan = experiment_plan()
        rows = self.observations(plan)
        for row in rows:
            row["runtime_id"] = "a" * 32
        result = self.evaluate(plan, rows)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertEqual(result["observationally_usable_runs"], 10)
        self.assertEqual(result["usable_runs"], 0)
        metric = result["guards"][0]["comparison"]
        self.assertEqual((metric["baseline_mean"], metric["candidate_mean"]), (.5, 1))
        self.assertEqual(metric["ci_status"], "deployment_or_runtime_independence_unverified")
        self.assertIsNone(metric["confidence_interval"])

    def test_existing_endpoint_without_identity_is_explicitly_descriptive(self):
        plan = experiment_plan()
        rows = self.observations(plan)
        for row in rows:
            row.update(runtime_id=None, controls_verified=False)
        result = self.evaluate(plan, rows)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertEqual(result["groups"]["overall"]["metrics"]["goodput_rps"]["candidate_mean"], 8)
        self.assertFalse(result["baseline_qualified"])
        self.assertFalse(result["coverage_complete"])

    def test_unqualified_baseline_never_promises_a_safe_fallback(self):
        plan = experiment_plan()
        rows = self.observations(plan, baseline_failures=tuple(range(8)))
        result = self.evaluate(plan, rows)
        self.assertFalse(result["baseline_qualified"])
        self.assertEqual(result["decision"], "inconclusive")
        self.assertEqual(result["recommendation"], "block_promotion_and_qualify_baseline")
        self.assertEqual(result["decision_reasons"], ["baseline_not_qualified"])

    def test_candidate_floor_guard_is_per_run_and_per_group(self):
        plan = experiment_plan()
        plan["gate"].update(max_slo_drop=1, max_completion_drop=1)
        rows = self.observations(plan, baseline_failures=(), candidate_failures=(0, 2, 4, 6))
        result = self.evaluate(plan, rows)
        self.assertEqual(result["groups"]["overall"]["metrics"]["slo_attainment_offered"]["candidate_mean"], .5)
        self.assertEqual(result["decision"], "regression")
        overall = next(guard for guard in result["guards"] if guard["scope"] == "overall")
        tenant = next(guard for guard in result["guards"] if guard["scope"] == "tenant:t001")
        self.assertTrue(overall["candidate_floor_passed"])
        self.assertFalse(tenant["candidate_floor_passed"])
        self.assertEqual(tenant["result"], "regression")

    def test_mean_does_not_hide_a_single_run_floor_violation(self):
        plan = experiment_plan()
        plan["gate"].update(max_slo_drop=1, max_completion_drop=1)
        rows = self.observations(plan, baseline_failures=())
        target = next(index for index, slot in enumerate(plan["slots"]) if slot["arm"] == "candidate")
        rows[target]["report"] = self.capture(plan["schedule"], failures=tuple(range(8)))
        result = self.evaluate(plan, rows)
        self.assertEqual(result["guards"][0]["comparison"]["candidate_mean"], .8)
        self.assertEqual(result["decision"], "regression")
        self.assertFalse(result["candidate_floors_passed"])

    def test_uncertainty_overlapping_margin_is_inconclusive_not_no_regression(self):
        plan = experiment_plan()
        plan["gate"].update(min_slo_attainment=0, min_completion_rate=0)
        rows = self.observations(plan)
        candidate_indices = [index for index, slot in enumerate(plan["slots"]) if slot["arm"] == "candidate"]
        for index, candidate in enumerate(candidate_indices):
            rows[candidate]["report"] = self.capture(plan["schedule"], failures=() if index % 2 else tuple(range(8)))
        result = self.evaluate(plan, rows)
        self.assertEqual(result["decision"], "inconclusive")
        guard = result["guards"][0]
        self.assertLess(guard["mean_difference_interval"][0], -.05)
        self.assertGreater(guard["mean_difference_interval"][1], -.05)
        self.assertEqual(result["decision_reasons"], ["uncertainty_overlaps_noninferiority_margin"])

    def test_fraction_margin_boundary_is_inclusive_for_nonregression(self):
        plan = experiment_plan()
        plan["gate"].update(max_slo_drop=.5, max_completion_drop=.5)
        result = self.evaluate(plan, self.observations(plan, baseline_failures=(), candidate_failures=(0, 1, 2, 3)))
        self.assertEqual(result["decision"], "pass")
        self.assertTrue(all(guard["mean_difference_interval"] == [-.5, -.5] for guard in result["guards"]))

    def test_exact_five_percentage_point_boundary_uses_counts_not_float_subtraction(self):
        plan = experiment_plan()
        plan["schedule"] = schedule(40)
        result = self.evaluate(plan, self.observations(plan, baseline_failures=(), candidate_failures=(0, 1)))
        self.assertEqual(result["decision"], "pass")
        for guard in result["guards"]:
            self.assertEqual(guard["mean_difference_interval"], [-.05, -.05])
            exact = guard["exact_decision_interval"]
            self.assertEqual(exact["lower"], {"numerator": -1, "denominator": 20})
            self.assertEqual(exact["upper"], {"numerator": -1, "denominator": 20})
            self.assertEqual(guard["result"], "nonregression")
        # The separate inherited floating report may contain the nearby
        # binary value; it is never the decision arithmetic.
        self.assertLess(result["guards"][0]["comparison"]["mean_difference"], -.05)

    def test_one_more_offered_failure_beyond_exact_margin_is_regression(self):
        plan = experiment_plan()
        plan["schedule"] = schedule(40)
        result = self.evaluate(plan, self.observations(plan, baseline_failures=(), candidate_failures=(0, 1, 2)))
        self.assertEqual(result["decision"], "regression")
        exact = result["guards"][0]["exact_decision_interval"]
        self.assertEqual(exact["upper"], {"numerator": -3, "denominator": 40})
        self.assertEqual(result["guards"][0]["mean_difference_interval"], [-.075, -.075])

    def test_small_margins_do_not_gain_an_arbitrary_epsilon_allowance(self):
        plan = experiment_plan()
        plan["gate"].update(max_slo_drop=1e-18, max_completion_drop=1e-18)
        rows = self.observations(plan, baseline_failures=())
        self.assertEqual(self.evaluate(plan, rows)["decision"], "pass")
        plan["schedule"] = schedule(40)
        rows = self.observations(plan, baseline_failures=(), candidate_failures=(0, 1))
        plan["gate"].update(max_slo_drop=.04999999999999999, max_completion_drop=.04999999999999999)
        self.assertEqual(self.evaluate(plan, rows)["decision"], "regression")
        plan["gate"].update(max_slo_drop=.05000000000000001, max_completion_drop=.05000000000000001)
        self.assertEqual(self.evaluate(plan, rows)["decision"], "pass")

    def test_mixed_resample_bounds_match_exact_integer_draws_and_interpolation(self):
        plan = experiment_plan()
        plan["gate"].update(min_slo_attainment=0, min_completion_rate=0)
        rows = self.observations(plan)
        for index, (slot, row) in enumerate(zip(plan["slots"], rows)):
            if slot["arm"] == "candidate":
                row["report"] = self.capture(plan["schedule"], failures=tuple(range(index // 2)))
        result = self.evaluate(plan, rows)
        exact = result["guards"][0]["exact_decision_interval"]
        # Candidate good counts 8,7,6,5,4 against baseline4 give paired integer
        # differences4,3,2,1,0. The chosen family has .01 probability per tail.
        rng = random.Random(exact["seed"])
        draws = sorted(sum((4, 3, 2, 1, 0)[rng.randrange(5)] for _ in range(5))
                       for _ in range(500))
        left = (Fraction(draws[4], 1) * Fraction(1, 100)
                + Fraction(draws[5], 1) * Fraction(99, 100)) / 40
        right = (Fraction(draws[494], 1) * Fraction(99, 100)
                 + Fraction(draws[495], 1) * Fraction(1, 100)) / 40
        self.assertEqual(Fraction(**exact["lower"]), left)
        self.assertEqual(Fraction(**exact["upper"]), right)
        self.assertEqual(exact["individual_tail_probability"], {"numerator": 1, "denominator": 100})
        self.assertEqual(exact["mean_difference"], {"numerator": 1, "denominator": 4})

    def test_policy_requires_planned_replicates_even_when_bootstrap_can_compute(self):
        plan = experiment_plan()
        plan["gate"]["min_pairs"] = 6
        result = self.evaluate(plan)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertEqual(result["guards"][0]["comparison"]["ci_status"], "insufficient_planned_pairs")
        self.assertIsNone(result["guards"][0]["comparison"]["confidence_interval"])

    def test_adjusted_tails_have_explicit_finite_resampling_resolution(self):
        plan = experiment_plan()
        plan["gate"] = dict(DEFAULT_GATE)
        resolution = application_guard_resolution(plan["schedule"], plan["gate"])
        self.assertEqual(resolution["minimum_bootstrap_samples"], 2000)
        self.assertEqual(resolution["expected_tail_draws"], 5)
        self.assertTrue(resolution["adequate"])
        plan["gate"]["bootstrap_samples"] = 1999
        result = self.evaluate(plan)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertEqual(result["decision_reasons"], ["insufficient_bootstrap_resolution"])
        self.assertEqual(result["guards"][0]["comparison"]["ci_status"], "insufficient_bootstrap_resolution")
        self.assertIsNone(result["guards"][0]["comparison"]["confidence_interval"])

    def test_larger_predeclared_tenant_family_requires_more_draws(self):
        planned = schedule(64)
        for index, row in enumerate(planned["requests"]):
            row["tenant_id"] = f"t{index % 32 + 1:03d}"
        resolution = application_guard_resolution(planned, DEFAULT_GATE)
        self.assertEqual(resolution["guard_count"], 70)
        self.assertEqual(resolution["minimum_bootstrap_samples"], 14000)
        self.assertFalse(resolution["adequate"])
        self.assertTrue(application_guard_resolution(planned, {**DEFAULT_GATE, "bootstrap_samples": 14000})["adequate"])

    def test_full_completion_latency_and_zero_baseline_goodput_have_clear_scope(self):
        plan = experiment_plan()
        rows = self.observations(plan, baseline_failures=())
        result = self.evaluate(plan, rows)
        for metric in result["latency_comparisons"].values():
            self.assertEqual(metric["eligible_pairs"], 5)
            self.assertEqual(metric["ci_status"], "available")
            self.assertIn("descriptive_only", metric["decision_role"])
        plan["gate"].update(min_slo_attainment=0, min_completion_rate=0)
        result = self.evaluate(plan, self.observations(plan, baseline_failures=tuple(range(8))))
        goodput = result["groups"]["overall"]["metrics"]["goodput_rps"]
        self.assertEqual(goodput["baseline_mean"], 0)
        self.assertIsNone(goodput["relative_improvement_pct"])
        self.assertIsNone(goodput["confidence_interval"]["relative_improvement_pct"])
        self.assertEqual(goodput["confidence_interval"]["undefined_relative_resamples"], 500)

    def test_public_policy_change_invalidates_comparability(self):
        plan = experiment_plan()
        rows = self.observations(plan)
        changed = deepcopy(plan["schedule"])
        changed["requests"][0]["slo"]["ttft_s"] = 1
        rows[-1]["report"] = self.capture(changed)
        result = self.evaluate(plan, rows)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertIn("invalid_or_mismatched_application_report", result["runs"][-1]["issues"])
        self.assertEqual(result["observed_runs"], 9)

    def test_report_numerical_tampering_and_group_omission_fail_closed(self):
        plan = experiment_plan()
        original = self.observations(plan)
        for mutation in ("fraction", "group", "count", "duration", "boolean", "missing"):
            rows = deepcopy(original)
            report = rows[-1]["report"]
            if mutation == "fraction":
                report["slo_attainment_offered"] = .99
            elif mutation == "group":
                del report["per_tenant"]["t002"]
            elif mutation == "count":
                report["per_tenant"]["t001"]["offered"] = 3
            elif mutation == "duration":
                report["duration_s"] = float("nan")
            elif mutation == "boolean":
                report["evidence_valid"] = 1
            else:
                report["missing_outcomes"] = 1
            with self.subTest(mutation=mutation):
                result = self.evaluate(plan, rows)
                self.assertEqual(result["decision"], "inconclusive")
                self.assertFalse(result["runs"][-1]["usable"])

    def test_input_metadata_and_errors_do_not_leak_private_content(self):
        plan = experiment_plan()
        rows = self.observations(plan)
        rows[-1]["report"]["private_extra_field"] = "private-response-canary"
        result = self.evaluate(plan, rows)
        data = json.dumps(result, allow_nan=False)
        for value in ("private-model-canary", "private-prompt-canary", "private-response-canary", "private-tenant-"):
            self.assertNotIn(value, data)
        for flag in ("private_request_bodies_bound", "runtime_independence_attested", "deployment_source_attested",
                     "gpu_execution_verified", "model_quality_evaluated", "performance_claims_allowed", "automatic_deployment_performed"):
            self.assertFalse(result[flag])

    def test_repeated_evaluation_is_exact_and_does_not_mutate_inputs(self):
        plan = experiment_plan()
        rows = self.observations(plan)
        before = deepcopy((plan, rows))
        first = self.evaluate(plan, rows)
        self.assertEqual(first, self.evaluate(plan, rows))
        self.assertEqual((plan, rows), before)
        self.assertIsNot(first["gate"], plan["gate"])

    def test_unknown_duplicate_or_malformed_slot_observations_are_rejected(self):
        plan = experiment_plan()
        original = self.observations(plan)
        cases = []
        duplicate = deepcopy(original)
        duplicate[-1]["slot_id"] = duplicate[0]["slot_id"]
        cases.append(duplicate)
        unknown = deepcopy(original)
        unknown[-1]["slot_id"] = "s999"
        cases.append(unknown)
        for field, value in (("runtime_id", "private-runtime"), ("controls_verified", 1),
                             ("status", "passed"), ("token", "private-token")):
            invalid = deepcopy(original)
            invalid[-1][field] = value
            cases.append(invalid)
        for index, value in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                self.evaluate(plan, value)

    def test_gate_exact_schema_and_numeric_bounds_are_rejected_early(self):
        for field, value in (("family_confidence", .79), ("family_confidence", 1),
                             ("family_confidence", float("nan")), ("bootstrap_samples", True),
                             ("bootstrap_samples", 99), ("bootstrap_samples", 20001),
                             ("min_pairs", 4), ("min_pairs", 21), ("max_slo_drop", -1),
                             ("max_completion_drop", 1.01), ("min_slo_attainment", True),
                             ("min_completion_rate", float("inf")), ("private", "content")):
            value_gate = {**DEFAULT_GATE, field: value}
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_application_gate(value_gate)
        incomplete = dict(DEFAULT_GATE)
        incomplete.pop("min_pairs")
        with self.assertRaises(ValueError):
            validate_application_gate(incomplete)

    def test_fixed_pair_inventory_cannot_be_relabelled_or_selectively_shortened(self):
        original = experiment_plan()
        for mutation in ("few", "many", "same_arm", "slot", "pair", "position", "seed", "unknown"):
            plan = deepcopy(original)
            if mutation == "few":
                plan["slots"] = plan["slots"][:8]
            elif mutation == "many":
                plan["slots"] *= 5
            elif mutation == "same_arm":
                plan["slots"][1]["arm"] = plan["slots"][0]["arm"]
            elif mutation == "slot":
                plan["slots"][0]["slot_id"] = "private-name"
            elif mutation == "pair":
                plan["slots"][1]["pair_id"] = "p002"
            elif mutation == "position":
                plan["slots"][0]["position"] = False
            elif mutation == "seed":
                plan["seed"] = 2**32
            else:
                plan["metadata"] = "private"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.evaluate(plan, [])


if __name__ == "__main__":
    unittest.main()
