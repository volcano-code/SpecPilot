"""Versioned gateway admission and backend/downstream observation semantics."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from specpilot import observability as obs


class ServiceObservationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.index = 0

    def journal(self, producer="service_gateway", **options):
        self.index += 1
        journal = obs.RequestJournal(self.root / str(self.index), run_id="run-service",
                                     producer=producer, origin_ns=0, **options)
        self.addCleanup(lambda: journal.close(completed=False))
        return journal

    def emit(self, journal, kind, timestamp, *, attempt=None, **data):
        journal.emit(kind, "request", attempt_id=attempt, observed_ns=timestamp, **data)

    def register(self, journal, *, queue=True, admitted=True, planned=0, registered=0):
        self.emit(journal, "request_registered", registered,
                  planned_ns=planned, completion_rule="content_finish_usage_done")
        if queue:
            self.emit(journal, "request_queued", 10)
        if admitted:
            self.emit(journal, "request_admitted", 20)

    def backend_success(self, journal):
        for kind, timestamp, data in (
            ("attempt_started", 50, {"attempt_index": 1}),
            ("response_headers", 60, {"http_status": 200}),
            ("content_observed", 70, {"content_index": 1, "content_bytes": 3}),
            ("finish_observed", 80, {"finish_reason": "stop"}),
            ("usage_observed", 90, {"completion_tokens": 2}),
            ("done_observed", 100, {}),
            ("attempt_finished", 110, {"outcome": "completed"}),
        ):
            self.emit(journal, kind, timestamp, attempt="backend-attempt", **data)

    def rewrite_events(self, journal, mutate):
        path = journal.output_dir / "events.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        mutate(events)
        raw = b"".join(obs._encode(event) for event in events)
        path.write_bytes(raw)
        manifest_path = journal.output_dir / "journal.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["events"].update(bytes=len(raw), count=len(events), sha256=hashlib.sha256(raw).hexdigest())
        manifest_path.write_bytes(obs._encode(manifest))

    def test_service_version_two_separates_admission_and_attempt_delays(self):
        journal = self.journal()
        self.register(journal, planned=None, registered=5)
        self.backend_success(journal)
        self.emit(journal, "request_finished", 140, outcome="completed")
        report = journal.close()
        self.assertTrue(report["passed"], report)
        self.assertEqual(report, obs.replay_observations(journal.output_dir))
        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["producer"], "service_gateway")
        row = report["requests"][0]
        self.assertEqual(row["admitted_ns"], 20)
        self.assertEqual(row["admission_queue_s"], 10 / 1e9)
        self.assertEqual(row["client_queue_s"], 40 / 1e9)
        self.assertEqual(row["http_e2e_s"], 60 / 1e9)
        self.assertIsNone(row["planned_ns"])
        self.assertIsNone(row["planned_first_content_s"])
        self.assertIsNone(row["planned_e2e_s"])
        self.assertEqual(row["registered_ns"], 5)
        self.assertEqual(row["gateway_first_content_s"], 65 / 1e9)
        self.assertEqual(row["gateway_e2e_s"], 135 / 1e9)
        self.assertEqual(report["latencies_completed_s"]["gateway_first_content_s"]["p50"], 65 / 1e9)
        self.assertEqual(report["latencies_completed_s"]["gateway_e2e_s"]["count"], 1)
        self.assertEqual(report["latencies_all_observed_s"]["planned_e2e_s"]["count"], 0)
        self.assertEqual(report["counts"]["requests_admitted"], 1)
        self.assertEqual(report["latencies_completed_s"]["admission_queue_s"]["count"], 1)
        self.assertEqual(report["known_completion_tokens"], 2)
        manifest = json.loads((journal.output_dir / "journal.json").read_text())
        events = [json.loads(line) for line in (journal.output_dir / "events.jsonl").read_text().splitlines()]
        self.assertEqual(manifest["schema_version"], 2)
        self.assertTrue(all(row["schema_version"] == 2 for row in events))
        self.assertTrue(all(report[name] is False for name in obs._FALSE_FLAGS))

    def test_legacy_producers_keep_version_one_shape_and_semantics(self):
        for producer in ("benchmark", "phase1_smoke", "fixture"):
            with self.subTest(producer=producer):
                journal = self.journal(producer)
                self.register(journal, admitted=False)
                self.emit(journal, "request_finished", 30, outcome="client_queue_timeout")
                report = journal.close()
                self.assertTrue(report["passed"])
                self.assertEqual(report["schema_version"], 1)
                self.assertNotIn("admitted_ns", report["requests"][0])
                self.assertNotIn("admission_queue_s", report["requests"][0])
                self.assertNotIn("admission_queue_s", report["latencies_all_observed_s"])
                self.assertNotIn("gateway_first_content_s", report["requests"][0])
                self.assertNotIn("gateway_e2e_s", report["requests"][0])
                self.assertNotIn("gateway_e2e_s", report["latencies_completed_s"])
                self.assertNotIn("requests_admitted", report["counts"])

    def test_no_attempt_service_failures_never_invent_backend_work(self):
        for outcome, admitted in (
            ("admission_rejected", False), ("client_queue_timeout", False),
            ("invalid_request", False), ("invalid_request", True),
            ("service_unavailable", False), ("service_unavailable", True),
            ("timeout", False), ("timeout", True), ("cancelled", True), ("not_started", True),
        ):
            with self.subTest(outcome=outcome, admitted=admitted):
                journal = self.journal()
                self.register(journal, admitted=admitted)
                self.emit(journal, "request_finished", 30, outcome=outcome)
                report = journal.close()
                self.assertTrue(report["passed"], report)
                self.assertEqual(report["requests"][0]["attempts"], [])
                self.assertIsNone(report["requests"][0]["http_first_content_s"])
                self.assertEqual(report["counts"]["attempts_started"], 0)
                self.assertEqual(report["counts"]["requests_failed"], 1)
                self.assertIsNone(report["output_tokens_per_s"])
                self.assertEqual(report["counts"]["requests_admission_rejected"], int(outcome == "admission_rejected"))

    def test_invalid_input_before_queue_can_be_recorded_without_fabricated_queue(self):
        journal = self.journal()
        self.register(journal, queue=False, admitted=False)
        self.emit(journal, "request_finished", 30, outcome="invalid_request")
        report = journal.close()
        self.assertTrue(report["passed"])
        self.assertIsNone(report["requests"][0]["admission_queue_s"])

    def test_completed_backend_does_not_imply_successful_downstream_delivery(self):
        for outcome in ("cancelled", "timeout", "internal_error"):
            with self.subTest(outcome=outcome):
                journal = self.journal()
                self.register(journal)
                self.backend_success(journal)
                self.emit(journal, "request_finished", 140, outcome=outcome)
                report = journal.close()
                self.assertTrue(report["passed"], report)
                self.assertEqual(report["counts"]["attempts_completed"], 1)
                self.assertEqual(report["counts"]["requests_completed"], 0)
                self.assertEqual(report["counts"]["requests_failed"], 1)
                self.assertEqual(report["requests"][0]["completion_tokens"], 2)
                self.assertEqual(report["requests"][0]["gateway_first_content_s"], 70 / 1e9)
                self.assertEqual(report["requests"][0]["gateway_e2e_s"], 140 / 1e9)
                self.assertEqual(report["known_completion_tokens"], 0)
                self.assertIsNone(report["output_tokens_per_s"])
                self.assertEqual(report["latencies_completed_s"]["admission_queue_s"]["count"], 0)

    def test_failed_backend_cannot_be_promoted_to_success_or_changed_reason(self):
        for request_outcome in ("completed", "cancelled", "admission_rejected"):
            with self.subTest(request_outcome=request_outcome):
                journal = self.journal()
                self.register(journal)
                self.emit(journal, "attempt_started", 50, attempt="a", attempt_index=1)
                self.emit(journal, "attempt_finished", 60, attempt="a", outcome="network_error")
                with self.assertRaises(obs.ObservationError):
                    self.emit(journal, "request_finished", 70, outcome=request_outcome)
                self.assertFalse(journal.close()["passed"])

    def test_backend_failure_and_matching_request_are_complete_diagnostic_evidence(self):
        for outcome in ("http_error", "timeout"):
            with self.subTest(outcome=outcome):
                journal = self.journal()
                self.register(journal, planned=None)
                self.emit(journal, "attempt_started", 50, attempt="a", attempt_index=1)
                self.emit(journal, "response_headers", 60, attempt="a",
                          http_status=503 if outcome == "http_error" else 200)
                if outcome == "timeout":
                    self.emit(journal, "content_observed", 65, attempt="a", content_index=1, content_bytes=3)
                self.emit(journal, "attempt_finished", 70, attempt="a", outcome=outcome)
                self.emit(journal, "request_finished", 80, outcome=outcome)
                report = journal.close()
                self.assertTrue(report["passed"])
                self.assertEqual(report["counts"]["requests_failed"], 1)
                self.assertEqual(report["counts"]["attempts_failed"], 1)
                row = report["requests"][0]
                self.assertIsNone(row["planned_first_content_s"])
                self.assertIsNone(row["planned_e2e_s"])
                self.assertEqual(row["gateway_e2e_s"], 80 / 1e9)
                self.assertEqual(row["gateway_first_content_s"], 65 / 1e9 if outcome == "timeout" else None)
                self.assertEqual(report["latencies_all_observed_s"]["gateway_first_content_s"]["count"], int(outcome == "timeout"))
                self.assertEqual(report["latencies_completed_s"]["gateway_e2e_s"]["count"], 0)

    def test_attempt_requires_real_admission_observation(self):
        journal = self.journal()
        self.register(journal, admitted=False)
        with self.assertRaises(obs.ObservationError):
            self.emit(journal, "attempt_started", 50, attempt="a", attempt_index=1)
        report = journal.close()
        self.assertFalse(report["passed"])
        self.assertEqual(report["counts"]["attempts_started"], 0)

    def test_admission_must_be_request_level_once_after_queue(self):
        for malformed in ("no_queue", "duplicate", "attempt_id"):
            with self.subTest(malformed=malformed):
                journal = self.journal()
                self.register(journal, queue=malformed != "no_queue", admitted=malformed == "duplicate")
                with self.assertRaises(obs.ObservationError):
                    self.emit(journal, "request_admitted", 30,
                              attempt="a" if malformed == "attempt_id" else None)
                self.assertFalse(journal.close()["passed"])

    def test_admitted_request_cannot_claim_it_expired_or_was_rejected_in_queue(self):
        for outcome in ("admission_rejected", "client_queue_timeout"):
            with self.subTest(outcome=outcome):
                journal = self.journal()
                self.register(journal)
                with self.assertRaises(obs.ObservationError):
                    self.emit(journal, "request_finished", 30, outcome=outcome)
                self.assertFalse(journal.close()["passed"])

    def test_queue_timeout_requires_a_queue_observation(self):
        journal = self.journal()
        self.register(journal, queue=False, admitted=False)
        with self.assertRaises(obs.ObservationError):
            self.emit(journal, "request_finished", 30, outcome="client_queue_timeout")
        self.assertFalse(journal.close()["passed"])

    def test_version_one_rejects_service_event_and_outcome_extensions(self):
        for extension in ("request_admitted", "admission_rejected", "timeout"):
            with self.subTest(extension=extension):
                journal = self.journal("fixture")
                self.register(journal, admitted=False)
                with self.assertRaises(obs.ObservationError):
                    if extension == "request_admitted":
                        self.emit(journal, extension, 20)
                    else:
                        self.emit(journal, "request_finished", 20, outcome=extension)
                self.assertEqual(journal.close()["schema_version"], 1)

    def test_version_one_rejects_backend_success_request_failure_mismatch(self):
        journal = self.journal("fixture")
        self.register(journal, admitted=False)
        self.backend_success(journal)
        with self.assertRaises(obs.ObservationError):
            self.emit(journal, "request_finished", 140, outcome="cancelled")
        self.assertFalse(journal.close()["passed"])

    def test_manifest_version_and_producer_are_bound(self):
        for version, producer in ((1, "service_gateway"), (2, "fixture"), (3, "service_gateway"), (True, "service_gateway")):
            with self.subTest(version=version, producer=producer):
                journal = self.journal()
                self.register(journal, admitted=False)
                self.emit(journal, "request_finished", 30, outcome="admission_rejected")
                journal.close()
                path = journal.output_dir / "journal.json"
                manifest = json.loads(path.read_text())
                manifest.update(schema_version=version, producer=producer)
                path.write_bytes(obs._encode(manifest))
                report = obs.replay_observations(journal.output_dir)
                self.assertFalse(report["passed"])
                self.assertFalse(report["valid"])

    def test_replay_rejects_cross_version_events_even_with_rehashed_files(self):
        journal = self.journal()
        self.register(journal, admitted=False)
        self.emit(journal, "request_finished", 30, outcome="admission_rejected")
        journal.close()
        self.rewrite_events(journal, lambda events: events[1].update(schema_version=1))
        report = obs.replay_observations(journal.output_dir)
        self.assertFalse(report["passed"])
        self.assertIn("unsupported_event_version", {item["code"] for item in report["blockers"]})

    def test_open_service_journal_preserves_partial_admission_but_cannot_pass(self):
        journal = self.journal()
        self.register(journal)
        report = obs.replay_observations(journal.output_dir)
        self.assertTrue(report["valid"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["counts"]["requests_admitted"], 1)
        self.assertEqual(report["requests"][0]["admission_queue_s"], 10 / 1e9)
        self.assertIsNone(report["requests"][0]["gateway_e2e_s"])
        self.assertIsNone(report["requests"][0]["gateway_first_content_s"])
        self.assertEqual(report["counts"]["attempts_started"], 0)

    def test_service_recorder_failure_keeps_prefix_without_success(self):
        journal = self.journal(max_events=3)
        self.register(journal)
        with self.assertRaises(obs.ObservationError):
            self.emit(journal, "attempt_started", 50, attempt="a", attempt_index=1)
        report = journal.close()
        self.assertFalse(report["passed"])
        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["counts"]["requests_admitted"], 1)
        self.assertEqual(report["counts"]["attempts_started"], 0)
        self.assertEqual(report["counts"]["requests_incomplete"], 1)
        self.assertEqual(report["recorder_failure"], {"code": "event_limit_exceeded"})


if __name__ == "__main__":
    unittest.main()
