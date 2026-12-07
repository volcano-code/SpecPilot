"""Independent numeric failure cases for the real soak evidence gate.

These deterministic fixtures validate evidence analysis only. They cannot stand
in for the separately required real Docker/TLS execution and elapsed two hours.
"""
import math
import unittest

from specpilot.service_soak import (BoundedSamples, MAX_SAMPLE_BYTES, MAX_SAMPLES,
                                    absolute_budget_checks, evaluate_soak, profile_limits, resource_limits,
                                    validate_sample)


MIB = 1024 * 1024


def sample(elapsed, epoch=0, *, lifetime_start=0, normal_completed=None):
    return {"elapsed_s": elapsed, "epoch": epoch,
            "normal_completed": int(elapsed) if normal_completed is None else normal_completed,
            "gateway": {"rss_bytes": 48 * MIB, "fd_count": 14, "thread_count": 2,
                        "active": 0, "queued": 0, "live_tickets": 0,
                        "uptime_s": elapsed - lifetime_start + 5},
            "disk": {"gateway_audit_bytes": 4096 + int(elapsed) * 1024,
                     "gateway_log_bytes": 3000 * (epoch + 1),
                     "prometheus_bytes": 140 * MIB, "grafana_bytes": 4 * MIB},
            "containers": {"gateway": {"memory_bytes": 64 * MIB, "pids": 2},
                           "proxy": {"memory_bytes": 24 * MIB, "pids": 3},
                           "prometheus": {"memory_bytes": 180 * MIB, "pids": 8},
                           "grafana": {"memory_bytes": 220 * MIB, "pids": 10}}}


def evidence(profile="two-hour"):
    duration, interval = (7200, 1800) if profile == "two-hour" else (180, 60)
    last_epoch = duration // interval - 1
    rows = []
    for elapsed in range(0, duration + 1, 15):
        epoch = min(last_epoch, elapsed // interval)
        rows.append(sample(elapsed, epoch, lifetime_start=epoch * interval))
    counters = {"normal_completed": duration, "normal_failed": 0,
                "fault_cycles": 24 if profile == "two-hour" else 5,
                "restarts": last_epoch, "first_normal_elapsed_s": 1,
                "last_normal_elapsed_s": duration, "max_normal_gap_s": 1}
    return rows, counters, duration


def evaluate(rows, counters, duration, profile="two-hour"):
    return evaluate_soak(rows, profile=profile, duration_s=duration, counters=counters)


def checks(report):
    return {row["name"]: row["passed"] for row in report["checks"]}


class SoakEvidenceGateTests(unittest.TestCase):
    def test_every_epoch_is_evaluated_and_short_rehearsal_never_claims_two_hours(self):
        for profile, expected_epochs in (("two-hour", 4), ("rehearsal", 3)):
            with self.subTest(profile=profile):
                report = evaluate(*evidence(profile), profile=profile)
                self.assertTrue(report["passed"], report["checks"])
                self.assertEqual(len(report["resource_windows"]), expected_epochs)
                self.assertEqual(report["two_hour_soak_completed"], profile == "two-hour")
                self.assertEqual(report["long_duration_resource_growth_qualified"], profile == "two-hour")
                self.assertTrue(all(window["sufficient_samples"] for window in report["resource_windows"]))

    def test_two_hour_name_does_not_promote_short_execution(self):
        report = evaluate(*evidence("rehearsal"))
        self.assertFalse(report["passed"])
        self.assertFalse(report["two_hour_soak_completed"])
        self.assertFalse(checks(report)["requested_duration_measured"])
        self.assertFalse(checks(report)["normal_load_completed"])
        self.assertFalse(checks(report)["every_process_lifetime_has_growth_samples"])

    def test_total_request_count_cannot_hide_idle_interval_or_burst(self):
        rows, counts, duration = evidence()
        for field, value in (("first_normal_elapsed_s", 60),
                             ("last_normal_elapsed_s", duration - 60),
                             ("max_normal_gap_s", 60)):
            altered = dict(counts, **{field: value})
            with self.subTest(field=field):
                report = evaluate(rows, altered, duration)
                self.assertFalse(report["two_hour_soak_completed"])
                self.assertFalse(checks(report)["normal_load_covers_continuous_interval"])

    def test_failed_or_insufficient_workload_cannot_pass(self):
        rows, counts, duration = evidence()
        for field, value in (("normal_failed", 1), ("normal_completed", 5999),
                             ("fault_cycles", 19), ("restarts", 2)):
            with self.subTest(field=field):
                report = evaluate(rows, dict(counts, **{field: value}), duration)
                self.assertFalse(report["passed"])
                self.assertFalse(report["two_hour_soak_completed"])

    def test_early_and_late_sampling_gaps_are_not_hidden_by_total_samples(self):
        rows, counts, duration = evidence()
        for selected in (rows[3:], rows[:-3], rows[:50] + rows[53:]):
            with self.subTest(samples=len(selected)):
                report = evaluate(selected, counts, duration)
                self.assertFalse(checks(report)["resource_sampling_covers_continuous_interval"])
                self.assertGreater(report["max_observed_sample_gap_s"], 30)

    def test_underobserved_epoch_is_not_silently_omitted(self):
        rows, counts, duration = evidence()
        shortened = [row for row in rows if row["epoch"] != 1 or row["elapsed_s"] < 1830]
        report = evaluate(shortened, counts, duration)
        self.assertEqual(len(report["resource_windows"]), 4)
        self.assertFalse(report["resource_windows"][1]["sufficient_samples"])
        self.assertFalse(checks(report)["every_process_lifetime_has_growth_samples"])

    def test_restart_cannot_erase_large_growth_in_the_previous_lifetime(self):
        rows, counts, duration = evidence()
        for row in rows:
            if row["epoch"] == 0 and row["elapsed_s"] >= 1500:
                row["gateway"]["rss_bytes"] = 400 * MIB
        report = evaluate(rows, counts, duration)
        self.assertTrue(checks(report)["gateway_absolute_resources_within_budget"])
        self.assertFalse(checks(report)["per_lifetime_growth_within_declared_envelope"])
        first = report["resource_windows"][0]
        self.assertEqual(first["resources"]["rss_bytes"]["growth"], 352 * MIB)
        self.assertFalse(first["growth_within_envelope"])
        self.assertTrue(all(window["growth_within_envelope"] for window in report["resource_windows"][1:]))

    def test_resource_peak_cannot_be_hidden_by_median_or_later_recovery(self):
        rows, counts, duration = evidence()
        rows[50]["gateway"]["fd_count"] = 129
        report = evaluate(rows, counts, duration)
        self.assertTrue(checks(report)["per_lifetime_growth_within_declared_envelope"])
        self.assertFalse(checks(report)["gateway_absolute_resources_within_budget"])
        self.assertEqual(report["gateway_peaks"]["fd_count"], 129)

    def test_fixed_rss_growth_envelope_is_sixty_four_mib_before_execution(self):
        rows, counts, duration = evidence()
        for row in rows:
            if row["epoch"] == 0 and row["elapsed_s"] >= 1500:
                row["gateway"]["rss_bytes"] = 113 * MIB
        report = evaluate(rows, counts, duration)
        first = report["resource_windows"][0]["resources"]["rss_bytes"]
        self.assertEqual(first["growth_limit"], 64 * MIB)
        self.assertEqual(first["growth"], 65 * MIB)
        self.assertFalse(first["within_envelope"])
        self.assertTrue(checks(report)["gateway_absolute_resources_within_budget"])

    def test_fd_and_thread_growth_fail_even_below_absolute_caps(self):
        for field, final in (("fd_count", 31), ("thread_count", 11)):
            rows, counts, duration = evidence()
            for row in rows:
                if row["epoch"] == 2 and row["elapsed_s"] >= 5100:
                    row["gateway"][field] = final
            with self.subTest(field=field):
                report = evaluate(rows, counts, duration)
                self.assertFalse(checks(report)["per_lifetime_growth_within_declared_envelope"])
                self.assertTrue(checks(report)["gateway_absolute_resources_within_budget"])

    def test_live_tickets_and_nonidle_admission_fail_at_any_sample(self):
        for field in ("active", "queued", "live_tickets"):
            rows, counts, duration = evidence()
            rows[10]["gateway"][field] = 1
            with self.subTest(field=field):
                self.assertFalse(checks(evaluate(rows, counts, duration))["gateway_idle_between_exercises"])

    def test_component_disk_and_cgroup_budgets_are_independently_enforced(self):
        for area, role, field, limit in (("disk", None, "gateway_audit_bytes", 256 * MIB),
                ("disk", None, "gateway_log_bytes", 65536),
                ("disk", None, "prometheus_bytes", 1024 * MIB),
                ("disk", None, "grafana_bytes", 256 * MIB),
                ("containers", "grafana", "memory_bytes", 1024 * MIB),
                ("containers", "proxy", "pids", 256)):
            rows, counts, duration = evidence()
            target = rows[50][area][role] if role else rows[50][area]
            target[field] = limit + 1
            with self.subTest(area=area, role=role, field=field):
                report = evaluate(rows, counts, duration)
                self.assertFalse(checks(report)["owned_state_within_disk_budgets" if area == "disk"
                                                else "container_resources_within_budgets"])

    def test_missing_cgroups_reports_unqualified_resources(self):
        rows, counts, duration = evidence()
        for row in rows:
            del row["containers"]
        report = evaluate(rows, counts, duration)
        self.assertEqual(report["container_peaks"], {})
        self.assertFalse(checks(report)["all_four_container_cgroups_observed"])
        self.assertFalse(report["passed"])

    def test_final_cumulative_count_must_reconcile(self):
        rows, counts, duration = evidence()
        rows[-1]["normal_completed"] -= 1
        self.assertFalse(checks(evaluate(rows, counts, duration))["normal_completion_samples_reconcile"])

    def test_empty_evidence_is_failed_without_claiming_execution(self):
        counts = {"normal_completed": 0, "normal_failed": 0, "fault_cycles": 0,
                  "restarts": 0, "first_normal_elapsed_s": None,
                  "last_normal_elapsed_s": None, "max_normal_gap_s": 0}
        report = evaluate([], counts, 0)
        self.assertFalse(report["passed"])
        self.assertFalse(report["two_hour_soak_completed"])
        self.assertEqual(report["resource_windows"], [])


class SoakSchemaAndBoundsTests(unittest.TestCase):
    def test_live_budget_checks_fail_before_waiting_for_final_analysis(self):
        row = sample(0)
        self.assertTrue(all(absolute_budget_checks(row).values()))
        row["disk"]["gateway_audit_bytes"] = 257 * MIB
        result = absolute_budget_checks(row)
        self.assertFalse(result["owned_state_within_disk_budgets"])
        self.assertTrue(result["gateway_absolute_resources_within_budget"])
        row["gateway"]["rss_bytes"] = 513 * MIB
        self.assertFalse(absolute_budget_checks(row)["gateway_absolute_resources_within_budget"])
        row["gateway"]["live_tickets"] = 1
        self.assertFalse(absolute_budget_checks(row)["gateway_idle_between_exercises"])
        del row["containers"]
        self.assertFalse(absolute_budget_checks(row)["all_four_container_cgroups_observed"])
        self.assertFalse(absolute_budget_checks(row)["container_resources_within_budgets"])

    def test_samples_cannot_include_paths_pids_credentials_or_unknown_fields(self):
        for location in (None, "gateway", "disk"):
            row = sample(0)
            (row if location is None else row[location])["secret"] = "private fixture value"
            with self.subTest(location=location), self.assertRaises(ValueError) as error:
                validate_sample(row)
            self.assertNotIn("private fixture value", str(error.exception))

    def test_nonfinite_bool_negative_and_zero_liveness_measurements_rejected(self):
        for field, invalid in (("elapsed_s", True), ("elapsed_s", math.nan),
                               ("elapsed_s", math.inf), ("epoch", -1),
                               ("normal_completed", 1.5), ("normal_completed", 2**63)):
            row = sample(0)
            row[field] = invalid
            with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                validate_sample(row)
        for field, invalid in (("rss_bytes", 0), ("fd_count", False),
                               ("thread_count", 0), ("uptime_s", math.nan)):
            row = sample(0)
            row["gateway"][field] = invalid
            with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                validate_sample(row)
        row = sample(0)
        row["containers"]["grafana"]["pids"] = 0
        with self.assertRaises(ValueError):
            validate_sample(row)

    def test_order_epoch_count_uptime_and_collection_continuity_are_strict(self):
        for mutate in (lambda row: row.update(elapsed_s=0),
                       lambda row: row.update(epoch=2),
                       lambda row: row.update(normal_completed=0),
                       lambda row: row["gateway"].update(uptime_s=1),
                       lambda row: row["gateway"].update(uptime_s=500),
                       lambda row: row.pop("containers")):
            sequence = BoundedSamples()
            sequence.append(sample(15))
            changed = sample(30)
            mutate(changed)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                sequence.append(changed)
            self.assertEqual(len(sequence.samples), 1)
        with self.assertRaises(ValueError):
            BoundedSamples().append(sample(0, 1))

    def test_samples_are_detached_and_capacity_failure_preserves_old_evidence(self):
        sequence = BoundedSamples(max_samples=1)
        original = sample(0)
        sequence.append(original)
        original["gateway"]["fd_count"] = 500
        exported = sequence.samples
        exported[0]["gateway"]["fd_count"] = 1000
        before = sequence.bytes_written
        with self.assertRaises(ValueError):
            sequence.append(sample(15))
        self.assertEqual(sequence.bytes_written, before)
        self.assertEqual(sequence.samples[0]["gateway"]["fd_count"], 14)

    def test_byte_budget_and_caller_supplied_limit_cannot_expand_hard_caps(self):
        sequence = BoundedSamples(max_bytes=1)
        with self.assertRaises(ValueError):
            sequence.append(sample(0))
        self.assertEqual(sequence.samples, [])
        self.assertEqual(sequence.bytes_written, 0)
        for settings in ({"max_samples": MAX_SAMPLES + 1}, {"max_bytes": MAX_SAMPLE_BYTES + 1},
                         {"max_samples": True}, {"max_bytes": 0}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                BoundedSamples(**settings)

    def test_counter_types_and_completion_time_interval_are_strict(self):
        rows, counts, duration = evidence()
        for field, value in (("normal_completed", True), ("normal_failed", -1),
                             ("first_normal_elapsed_s", None),
                             ("last_normal_elapsed_s", duration + 1),
                             ("max_normal_gap_s", math.nan)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate(rows, dict(counts, **{field: value}), duration)
        with self.assertRaises(ValueError):
            evaluate(rows, dict(counts, credential="private"), duration)
        with self.assertRaises(ValueError):
            evaluate(rows, counts, duration - 1)

    def test_profile_and_budget_objects_cannot_mutate_future_gates(self):
        changed = profile_limits("two-hour")
        changed["duration_s"] = 1
        limits = resource_limits()
        limits["gateway_peak"]["rss_bytes"] = 2**63
        self.assertEqual(profile_limits("two-hour")["duration_s"], 7200)
        self.assertEqual(resource_limits()["gateway_peak"]["rss_bytes"], 512 * MIB)
        for name in ("smoke", "twohour", None, True):
            with self.subTest(name=name), self.assertRaises(ValueError):
                profile_limits(name)


if __name__ == "__main__":
    unittest.main()
