"""Authenticated gateway observations stay bounded, replayable, and isolated."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from specpilot import observability as obs


class TenantObservationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.index = 0

    def journal(self, producer="service_gateway_authenticated", **options):
        self.index += 1
        journal = obs.RequestJournal(self.root / str(self.index), run_id="authenticated-run",
                                     producer=producer, origin_ns=0, **options)
        self.addCleanup(lambda: journal.close(completed=False))
        return journal

    def emit(self, journal, kind, timestamp, *, request="request", attempt=None, **data):
        journal.emit(kind, request, attempt_id=attempt, observed_ns=timestamp, **data)

    def register(self, journal, *, request="request", tenant="team-a", timestamp=0):
        self.emit(journal, "request_registered", timestamp, request=request,
                  planned_ns=None, completion_rule="content_finish_done", tenant_id=tenant)

    def reject(self, journal, *, request="request", tenant="team-a", timestamp=0,
               outcome="quota_rejected"):
        self.register(journal, request=request, tenant=tenant, timestamp=timestamp)
        self.emit(journal, "request_finished", timestamp + 10, request=request, outcome=outcome)

    def success(self, journal, *, request="request", tenant="team-a", timestamp=0,
                outcome="completed"):
        self.register(journal, request=request, tenant=tenant, timestamp=timestamp)
        self.emit(journal, "request_queued", timestamp + 10, request=request)
        self.emit(journal, "request_admitted", timestamp + 20, request=request)
        for kind, offset, data in (
            ("attempt_started", 30, {"attempt_index": 1}),
            ("response_headers", 40, {"http_status": 200}),
            ("content_observed", 50, {"content_index": 1, "content_bytes": 2}),
            ("finish_observed", 60, {"finish_reason": "stop"}),
            ("done_observed", 70, {}),
            ("attempt_finished", 80, {"outcome": "completed"}),
        ):
            self.emit(journal, kind, timestamp + offset, request=request,
                      attempt=request + "-attempt", **data)
        self.emit(journal, "request_finished", timestamp + 90, request=request, outcome=outcome)

    def rewrite_events(self, journal, mutate):
        path = journal.output_dir / "events.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        mutate(events)
        for sequence, event in enumerate(events, 1):
            event["sequence"] = sequence
        raw = b"".join(obs._encode(event) for event in events)
        path.write_bytes(raw)
        manifest_path = journal.output_dir / "journal.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["events"].update(bytes=len(raw), count=len(events), sha256=hashlib.sha256(raw).hexdigest())
        manifest["recorder"]["emit_calls"] = len(events) + manifest["recorder"]["failed_emits"]
        manifest_path.write_bytes(obs._encode(manifest))

    def test_schema_three_replays_per_tenant_outcomes_and_gateway_latencies(self):
        journal = self.journal()
        self.success(journal, request="a-success")
        self.reject(journal, request="a-quota", timestamp=100)
        self.success(journal, request="b-cancelled", tenant="team-b", timestamp=200, outcome="cancelled")
        self.reject(journal, request="b-overload", tenant="team-b", timestamp=300, outcome="admission_rejected")
        report = journal.close()
        self.assertTrue(report["passed"], report)
        self.assertEqual(report, obs.replay_observations(journal.output_dir))
        self.assertEqual(report["schema_version"], 3)
        self.assertEqual(report["producer"], "service_gateway_authenticated")
        self.assertEqual(report["counts"]["requests_quota_rejected"], 1)
        self.assertEqual(report["counts"]["requests_admission_rejected"], 1)
        self.assertEqual(report["counts"]["attempts_started"], 2)
        self.assertEqual([row["tenant_id"] for row in report["requests"]],
                         ["team-a", "team-a", "team-b", "team-b"])
        self.assertEqual(set(report["tenants"]), {"team-a", "team-b"})
        first, second = report["tenants"]["team-a"], report["tenants"]["team-b"]
        self.assertEqual(first["request_outcomes"], {"completed": 1, "quota_rejected": 1})
        self.assertEqual(second["request_outcomes"], {"admission_rejected": 1, "cancelled": 1})
        self.assertEqual(first["attempt_outcomes"], {"completed": 1})
        self.assertEqual(second["attempt_outcomes"], {"completed": 1})
        self.assertEqual(first["counts"]["requests_registered"], 2)
        self.assertEqual(first["counts"]["requests_completed"], 1)
        self.assertEqual(first["counts"]["requests_quota_rejected"], 1)
        self.assertEqual(second["counts"]["requests_completed"], 0)
        self.assertEqual(second["counts"]["requests_failed"], 2)
        self.assertEqual(first["latencies_completed_s"]["gateway_e2e_s"]["p50"], 90 / 1e9)
        self.assertEqual(first["latencies_all_observed_s"]["gateway_e2e_s"]["count"], 2)
        self.assertEqual(second["latencies_completed_s"]["gateway_e2e_s"]["count"], 0)
        self.assertEqual(second["latencies_all_observed_s"]["gateway_first_content_s"]["count"], 1)
        for name, count in report["counts"].items():
            if name != "events_by_kind":
                self.assertEqual(count, sum(tenant["counts"][name] for tenant in report["tenants"].values()), name)
        for name in obs._FALSE_FLAGS:
            self.assertIs(report[name], False)
        manifest = json.loads((journal.output_dir / "journal.json").read_text())
        events = [json.loads(line) for line in (journal.output_dir / "events.jsonl").read_text().splitlines()]
        self.assertEqual(manifest["schema_version"], 3)
        self.assertTrue(all(event["schema_version"] == 3 for event in events))
        self.assertTrue(all("tenant_id" in event["data"] for event in events if event["kind"] == "request_registered"))
        self.assertTrue(all("tenant_id" not in event["data"] for event in events if event["kind"] != "request_registered"))

    def test_quota_rejection_has_no_fabricated_queue_admission_or_backend_work(self):
        journal = self.journal()
        self.reject(journal)
        report = journal.close()
        self.assertTrue(report["passed"], report)
        row = report["requests"][0]
        self.assertIsNone(row["queued_ns"])
        self.assertIsNone(row["admitted_ns"])
        self.assertEqual(row["attempts"], [])
        self.assertIsNone(row["http_e2e_s"])
        self.assertIsNone(row["gateway_first_content_s"])
        self.assertEqual(row["gateway_e2e_s"], 10 / 1e9)
        self.assertEqual(report["tenants"]["team-a"]["counts"]["attempts_started"], 0)

    def test_quota_rejection_is_invalid_after_any_reservation_observation(self):
        for stage in ("queued", "admitted", "attempt", "completed_attempt"):
            with self.subTest(stage=stage):
                journal = self.journal()
                if stage == "completed_attempt":
                    self.success(journal)
                    journal.close()
                    self.rewrite_events(journal, lambda events: events[-1]["data"].update(outcome="quota_rejected"))
                    report = obs.replay_observations(journal.output_dir)
                    self.assertFalse(report["valid"])
                    self.assertIn({"code": "quota_rejected_after_reservation"}, report["blockers"])
                    continue
                self.register(journal)
                self.emit(journal, "request_queued", 10)
                if stage in {"admitted", "attempt"}:
                    self.emit(journal, "request_admitted", 20)
                if stage == "attempt":
                    self.emit(journal, "attempt_started", 30, attempt="a", attempt_index=1)
                with self.assertRaises(obs.ObservationError):
                    self.emit(journal, "request_finished", 40, outcome="quota_rejected")
                report = journal.close()
                self.assertFalse(report["passed"])
                self.assertEqual(report["counts"]["requests_quota_rejected"], 0)

    def test_registration_requires_exact_bounded_alias_and_no_extra_fields(self):
        for alias in (None, True, 1, [], {}, "", "x" * 65, "a:b", "a/b", " a", "é", "a\n"):
            with self.subTest(alias=alias):
                journal = self.journal()
                with self.assertRaises(obs.ObservationError):
                    self.register(journal, tenant=alias)
                report = journal.close()
                self.assertFalse(report["passed"])
                self.assertEqual(report["tenants"], {})
                self.assertEqual(report["counts"]["requests_registered"], 0)
        for extra in ({}, {"tenant_id": "team-a", "credential": "forbidden"}):
            journal = self.journal()
            with self.assertRaises(obs.ObservationError):
                self.emit(journal, "request_registered", 0,
                          planned_ns=None, completion_rule="finish_done", **extra)
            self.assertFalse(journal.close()["passed"])
        journal = self.journal()
        self.reject(journal, tenant="A" + "._-" * 21)
        self.assertTrue(journal.close()["passed"])

    def test_tenant_binding_cannot_be_added_or_changed_on_later_events(self):
        for event, data in (("request_queued", {}), ("request_finished", {"outcome": "quota_rejected"})):
            with self.subTest(event=event):
                journal = self.journal()
                self.register(journal)
                with self.assertRaises(obs.ObservationError):
                    self.emit(journal, event, 10, tenant_id="team-b", **data)
                report = journal.close()
                self.assertFalse(report["passed"])
                self.assertEqual(set(report["tenants"]), {"team-a"})

    def test_replay_independently_rejects_missing_bad_or_misplaced_tenant_fields(self):
        mutations = (
            lambda events: events[0]["data"].pop("tenant_id"),
            lambda events: events[0]["data"].update(tenant_id=None),
            lambda events: events[0]["data"].update(tenant_id="a:b"),
            lambda events: events[-1]["data"].update(tenant_id="team-b"),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                journal = self.journal()
                self.reject(journal)
                journal.close()
                self.rewrite_events(journal, mutate)
                report = obs.replay_observations(journal.output_dir)
                self.assertFalse(report["passed"])
                self.assertFalse(report["valid"])

    def test_unique_tenant_bound_is_enforced_by_writer_and_replay(self):
        journal = self.journal()
        for index in range(128):
            self.reject(journal, request=f"request-{index}", tenant=f"team-{index}")
        report = journal.close()
        self.assertTrue(report["passed"], report)
        self.assertEqual(len(report["tenants"]), 128)

        def append_tenant(events):
            extra = json.loads(json.dumps(events[0]))
            extra.update(request_id="request-extra", observed_ns=20)
            extra["data"]["tenant_id"] = "team-extra"
            events.append(extra)

        self.rewrite_events(journal, append_tenant)
        report = obs.replay_observations(journal.output_dir)
        self.assertFalse(report["valid"])
        self.assertIn({"code": "tenant_count_limit"}, report["blockers"])
        self.assertEqual(len(report["tenants"]), 128)
        journal = self.journal()
        for index in range(128):
            self.reject(journal, request=f"request-{index}", tenant=f"team-{index}")
        # Existing aliases do not consume another distinct-tenant slot.
        self.reject(journal, request="same-tenant", tenant="team-0")
        with self.assertRaises(obs.ObservationError):
            self.register(journal, request="new-tenant", tenant="team-extra")
        report = journal.close()
        self.assertFalse(report["passed"])
        self.assertEqual(report["counts"]["requests_registered"], 129)
        self.assertEqual(len(report["tenants"]), 128)

    def test_legacy_producers_keep_shapes_and_reject_authenticated_extensions(self):
        for producer in ("fixture", "benchmark", "phase1_smoke", "service_gateway"):
            with self.subTest(producer=producer):
                journal = self.journal(producer)
                self.emit(journal, "request_registered", 0, planned_ns=None, completion_rule="finish_done")
                self.emit(journal, "request_finished", 10, outcome="cancelled")
                report = journal.close()
                self.assertTrue(report["passed"])
                self.assertEqual(report["schema_version"], 2 if producer == "service_gateway" else 1)
                self.assertNotIn("tenants", report)
                self.assertNotIn("tenant_id", report["requests"][0])
                self.assertNotIn("requests_quota_rejected", report["counts"])
                self.assertNotIn("tenant_id", report["definitions"])
                journal = self.journal(producer)
                with self.assertRaises(obs.ObservationError):
                    self.register(journal)
                journal = self.journal(producer)
                self.emit(journal, "request_registered", 0, planned_ns=None, completion_rule="finish_done")
                with self.assertRaises(obs.ObservationError):
                    self.emit(journal, "request_finished", 10, outcome="quota_rejected")

    def test_authenticated_producer_is_bound_to_version_three(self):
        for version, producer in ((1, "service_gateway_authenticated"),
                                  (2, "service_gateway_authenticated"),
                                  (3, "service_gateway"), (3, "fixture")):
            with self.subTest(version=version, producer=producer):
                journal = self.journal()
                self.reject(journal)
                journal.close()
                path = journal.output_dir / "journal.json"
                manifest = json.loads(path.read_text())
                manifest.update(schema_version=version, producer=producer)
                path.write_bytes(obs._encode(manifest))
                report = obs.replay_observations(journal.output_dir)
                self.assertFalse(report["valid"])
                self.assertIn({"code": "invalid_producer"}, report["blockers"])

    def test_partial_tenant_capture_reports_only_observed_work(self):
        journal = self.journal()
        self.register(journal)
        report = obs.replay_observations(journal.output_dir)
        self.assertTrue(report["valid"])
        self.assertFalse(report["passed"])
        tenant = report["tenants"]["team-a"]
        self.assertEqual(tenant["counts"]["requests_incomplete"], 1)
        self.assertEqual(tenant["counts"]["attempts_started"], 0)
        self.assertEqual(tenant["request_outcomes"], {})
        self.assertEqual(tenant["latencies_all_observed_s"]["gateway_e2e_s"]["count"], 0)

    def test_clean_empty_authenticated_capture_is_complete_without_authentication_claim(self):
        journal = self.journal()
        report = journal.close()
        self.assertTrue(report["valid"])
        self.assertTrue(report["passed"])
        self.assertTrue(report["capture_complete"])
        self.assertEqual(report, obs.replay_observations(journal.output_dir))
        self.assertEqual(report["requests"], [])
        self.assertEqual(report["tenants"], {})
        self.assertEqual(report["counts"]["events"], 0)
        self.assertEqual(report["counts"]["requests_registered"], 0)
        self.assertEqual(report["counts"]["attempts_started"], 0)
        self.assertEqual(report["capture_incomplete_reasons"], [])
        self.assertIn("does not attest authentication success", report["definitions"]["capture_complete"])
        for name in obs._FALSE_FLAGS:
            self.assertIs(report[name], False)

    def test_empty_authenticated_capture_still_requires_clean_completed_close(self):
        journal = self.journal()
        running = obs.replay_observations(journal.output_dir)
        self.assertTrue(running["valid"])
        self.assertFalse(running["passed"])
        self.assertFalse(running["capture_complete"])
        incomplete = journal.close(completed=False)
        self.assertTrue(incomplete["valid"])
        self.assertFalse(incomplete["passed"])
        self.assertIn("run_not_completed", incomplete["capture_incomplete_reasons"])
        journal = self.journal()
        self.assertTrue(journal.close()["passed"])
        path = journal.output_dir / "journal.json"
        manifest = json.loads(path.read_text())
        manifest["clock"]["domain_id"] = "different-run"
        path.write_bytes(obs._encode(manifest))
        invalid = obs.replay_observations(journal.output_dir)
        self.assertFalse(invalid["valid"])
        self.assertFalse(invalid["passed"])
        self.assertFalse(invalid["capture_complete"])

    def test_empty_legacy_captures_remain_incomplete(self):
        for producer in ("fixture", "benchmark", "phase1_smoke", "service_gateway"):
            with self.subTest(producer=producer):
                report = self.journal(producer).close()
                self.assertTrue(report["valid"])
                self.assertFalse(report["passed"])
                self.assertFalse(report["capture_complete"])
                self.assertIn("no_registered_requests", report["capture_incomplete_reasons"])


if __name__ == "__main__":
    unittest.main()
