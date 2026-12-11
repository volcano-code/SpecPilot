"""Replay actual journal files, including semantic tampering and writer failures."""
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from specpilot import observability as obs


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.index = 0

    def journal(self, **options):
        self.index += 1
        journal = obs.RequestJournal(self.root / str(self.index), run_id="run-1", producer="fixture",
                                     origin_ns=0, **options)
        self.addCleanup(lambda: journal.close(completed=False))
        return journal

    def emit(self, journal, kind, timestamp, *, request="request-1", attempt=None, **data):
        journal.emit(kind, request, attempt_id=attempt, observed_ns=timestamp, **data)

    def register(self, journal, *, request="request-1", rule="content_finish_usage_done", planned=100):
        self.emit(journal, "request_registered", 0, request=request, planned_ns=planned, completion_rule=rule)

    def success(self, journal=None, *, usage=True, queue=True, planned=100):
        journal = journal or self.journal()
        self.register(journal, rule="content_finish_usage_done" if usage else "content_finish_done", planned=planned)
        if queue:
            self.emit(journal, "request_queued", 100)
        self.emit(journal, "attempt_started", 200, attempt="attempt-1", attempt_index=1)
        self.emit(journal, "response_headers", 300, attempt="attempt-1", http_status=200)
        self.emit(journal, "content_observed", 400, attempt="attempt-1", content_index=1, content_bytes=2)
        self.emit(journal, "content_observed", 800, attempt="attempt-1", content_index=2, content_bytes=3)
        if usage:
            self.emit(journal, "usage_observed", 900, attempt="attempt-1", completion_tokens=2)
        self.emit(journal, "finish_observed", 1000, attempt="attempt-1", finish_reason="stop")
        self.emit(journal, "done_observed", 1100, attempt="attempt-1")
        self.emit(journal, "attempt_finished", 1200, attempt="attempt-1", outcome="completed")
        self.emit(journal, "request_finished", 1300, outcome="completed")
        return journal

    def events(self, journal):
        return [json.loads(line) for line in (journal.output_dir / "events.jsonl").read_text().splitlines()]

    def replace_events(self, journal, events, *, renumber=False):
        if renumber:
            for index, event in enumerate(events, 1):
                event["sequence"] = index
        self.replace_raw(journal, b"".join(obs._encode(event) for event in events), len(events))

    def replace_raw(self, journal, raw, count):
        (journal.output_dir / "events.jsonl").write_bytes(raw)
        path = journal.output_dir / "journal.json"
        manifest = json.loads(path.read_text())
        manifest["events"].update(count=count, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        manifest["recorder"]["emit_calls"] = count + manifest["recorder"]["failed_emits"]
        path.write_bytes(obs._encode(manifest))

    def codes(self, report):
        return {item["code"] for item in report["blockers"]}

    def test_complete_capture_recomputes_latency_usage_and_false_claims(self):
        journal = self.success()
        result = journal.close()
        self.assertTrue(result["passed"], result)
        self.assertTrue(result["valid"])
        self.assertTrue(result["capture_complete"])
        self.assertEqual(result, obs.replay_observations(journal.output_dir))
        row = result["requests"][0]
        self.assertEqual(row["client_queue_s"], 100 / 1e9)
        self.assertEqual(row["http_first_content_s"], 200 / 1e9)
        self.assertEqual(row["planned_first_content_s"], 300 / 1e9)
        self.assertEqual(row["http_e2e_s"], 1000 / 1e9)
        self.assertEqual(row["planned_e2e_s"], 1200 / 1e9)
        self.assertEqual(row["max_content_gap_s"], 400 / 1e9)
        self.assertEqual(row["final_stream_stall_s"], 400 / 1e9)
        self.assertEqual(row["attempts"][0]["content_bytes"], 5)
        self.assertEqual(result["counts"]["requests_completed"], 1)
        self.assertEqual(result["known_completion_tokens"], 2)
        self.assertEqual(result["token_count_coverage"], 1)
        self.assertIsNotNone(result["output_tokens_per_s"])
        self.assertEqual(result["latencies_completed_s"]["http_e2e_s"]["count"], 1)
        for name in obs._FALSE_FLAGS:
            self.assertIs(result[name], False)
        self.assertEqual(set(p.name for p in journal.output_dir.iterdir()), {"journal.json", "events.jsonl"})

    def test_missing_queue_plan_and_usage_remain_unavailable(self):
        result = self.success(usage=False, queue=False, planned=None).close()
        row = result["requests"][0]
        self.assertTrue(result["passed"])
        for key in ("client_queue_s", "planned_first_content_s", "planned_e2e_s", "completion_tokens"):
            self.assertIsNone(row[key])
        self.assertIsNone(result["output_tokens_per_s"])
        self.assertEqual(result["token_count_coverage"], 0)
        self.assertIsNone(result["latencies_all_observed_s"]["client_queue_s"]["mean"])

    def test_complete_http_failure_is_complete_observation_not_http_success(self):
        journal = self.journal()
        self.register(journal)
        self.emit(journal, "attempt_started", 200, attempt="a", attempt_index=1)
        self.emit(journal, "response_headers", 300, attempt="a", http_status=503)
        self.emit(journal, "attempt_finished", 400, attempt="a", outcome="http_error")
        self.emit(journal, "request_finished", 500, outcome="http_error")
        result = journal.close()
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["counts"]["requests_failed"], 1)
        self.assertEqual(result["counts"]["requests_completed"], 0)
        self.assertIsNone(result["token_count_coverage"])
        self.assertIsNone(result["output_tokens_per_s"])
        self.assertEqual(result["latencies_completed_s"]["http_e2e_s"]["count"], 0)
        self.assertEqual(result["latencies_all_observed_s"]["http_e2e_s"]["count"], 1)

    def test_failed_partial_stream_retains_latest_usage_but_not_successful_tokens(self):
        journal = self.journal()
        self.register(journal)
        for kind, timestamp, data in [
            ("attempt_started", 200, {"attempt_index": 1}),
            ("response_headers", 300, {"http_status": 200}),
            ("content_observed", 400, {"content_index": 1, "content_bytes": 1}),
            ("usage_observed", 500, {"completion_tokens": 8}),
            ("usage_observed", 600, {"completion_tokens": None}),
            ("usage_observed", 700, {"completion_tokens": 3}),
            ("attempt_finished", 800, {"outcome": "timeout"}),
        ]:
            self.emit(journal, kind, timestamp, attempt="a", **data)
        self.emit(journal, "request_finished", 900, outcome="timeout")
        result = journal.close()
        self.assertTrue(result["passed"])
        row = result["requests"][0]
        self.assertEqual(row["completion_tokens"], 3)
        self.assertEqual(row["content_event_count"], 1)
        self.assertEqual(row["http_first_content_s"], 200 / 1e9)
        self.assertIsNone(row["max_content_gap_s"])
        self.assertEqual(result["known_completion_tokens"], 0)
        self.assertIsNone(result["output_tokens_per_s"])

    def test_latest_null_usage_removes_prior_coverage(self):
        journal = self.journal()
        self.register(journal, rule="content_finish_done")
        for kind, timestamp, data in [
            ("attempt_started", 200, {"attempt_index": 1}),
            ("response_headers", 300, {"http_status": 200}),
            ("content_observed", 400, {"content_index": 1, "content_bytes": 1}),
            ("usage_observed", 500, {"completion_tokens": 3}),
            ("usage_observed", 600, {"completion_tokens": None}),
            ("finish_observed", 700, {"finish_reason": "stop"}),
            ("done_observed", 800, {}),
            ("attempt_finished", 900, {"outcome": "completed"}),
        ]:
            self.emit(journal, kind, timestamp, attempt="a", **data)
        self.emit(journal, "request_finished", 1000, outcome="completed")
        result = journal.close()
        self.assertTrue(result["passed"])
        self.assertIsNone(result["requests"][0]["completion_tokens"])
        self.assertEqual(result["token_count_coverage"], 0)

    def test_done_without_finish_or_content_can_be_recorded_as_protocol_failure(self):
        journal = self.journal()
        self.register(journal)
        self.emit(journal, "attempt_started", 200, attempt="a", attempt_index=1)
        self.emit(journal, "response_headers", 300, attempt="a", http_status=200)
        self.emit(journal, "done_observed", 400, attempt="a")
        self.emit(journal, "attempt_finished", 500, attempt="a", outcome="protocol_error")
        self.emit(journal, "request_finished", 600, outcome="protocol_error")
        self.assertTrue(journal.close()["passed"])

    def test_completion_rules_are_enforced_without_inventing_missing_content_or_usage(self):
        for rule in sorted(obs._RULES):
            with self.subTest(rule=rule):
                journal = self.journal()
                self.register(journal, rule=rule)
                self.emit(journal, "attempt_started", 200, attempt="a", attempt_index=1)
                self.emit(journal, "response_headers", 300, attempt="a", http_status=200)
                self.emit(journal, "finish_observed", 400, attempt="a", finish_reason="stop")
                self.emit(journal, "done_observed", 500, attempt="a")
                if rule == "finish_done":
                    self.emit(journal, "attempt_finished", 600, attempt="a", outcome="completed")
                    self.emit(journal, "request_finished", 700, outcome="completed")
                    self.assertTrue(journal.close()["passed"])
                else:
                    with self.assertRaises(obs.ObservationError):
                        self.emit(journal, "attempt_finished", 600, attempt="a", outcome="completed")
                    result = journal.close()
                    self.assertFalse(result["passed"])
                    self.assertEqual(result["counts"]["attempts_incomplete"], 1)

    def test_sequential_retry_uses_first_queue_and_latest_attempt_metrics(self):
        journal = self.journal()
        self.register(journal)
        self.emit(journal, "request_queued", 100)
        self.emit(journal, "attempt_started", 200, attempt="a1", attempt_index=1)
        self.emit(journal, "attempt_finished", 500, attempt="a1", outcome="network_error")
        self.emit(journal, "attempt_started", 900, attempt="a2", attempt_index=2)
        self.emit(journal, "response_headers", 1000, attempt="a2", http_status=200)
        self.emit(journal, "content_observed", 1200, attempt="a2", content_index=1, content_bytes=3)
        self.emit(journal, "attempt_finished", 1400, attempt="a2", outcome="timeout")
        self.emit(journal, "request_finished", 1500, outcome="timeout")
        result = journal.close()
        self.assertTrue(result["passed"])
        row = result["requests"][0]
        self.assertEqual(row["client_queue_s"], 100 / 1e9)
        self.assertEqual(row["latest_attempt_id"], "a2")
        self.assertEqual(row["http_first_content_s"], 300 / 1e9)
        self.assertEqual(row["planned_first_content_s"], 1100 / 1e9)
        self.assertEqual(len(row["attempts"]), 2)

    def test_explicit_no_attempt_outcomes_and_missing_terminal(self):
        for outcome in ("cancelled", "client_queue_timeout", "not_started"):
            with self.subTest(outcome=outcome):
                journal = self.journal()
                self.register(journal)
                self.emit(journal, "request_finished", 200, outcome=outcome)
                report = journal.close()
                self.assertTrue(report["passed"])
                self.assertEqual(report["counts"]["attempts_started"], 0)
                self.assertIsNone(report["requests"][0]["http_e2e_s"])
        journal = self.journal()
        self.register(journal)
        report = journal.close()
        self.assertTrue(report["valid"])
        self.assertFalse(report["capture_complete"])
        self.assertIsNone(report["requests"][0]["outcome"])
        self.assertEqual(report["counts"]["requests_incomplete"], 1)

    def test_aborted_and_running_valid_logs_are_incomplete(self):
        journal = self.success()
        running = obs.replay_observations(journal.output_dir)
        self.assertTrue(running["valid"], running)
        self.assertFalse(running["capture_complete"])
        self.assertEqual(running["counts"]["requests_completed"], 1)
        aborted = journal.close(completed=False)
        self.assertTrue(aborted["valid"])
        self.assertFalse(aborted["passed"])
        self.assertIsNone(aborted["output_tokens_per_s"])

    def test_empty_capture_is_not_evidence_of_success(self):
        result = self.journal().close()
        self.assertTrue(result["valid"])
        self.assertFalse(result["passed"])
        self.assertIsNone(result["token_count_coverage"])
        for metric in result["latencies_all_observed_s"].values():
            self.assertEqual(metric["count"], 0)
            self.assertIsNone(metric["mean"])

    def test_cross_request_timestamps_need_not_be_sorted(self):
        journal = self.journal()
        self.emit(journal, "request_registered", 500, request="later", planned_ns=None, completion_rule="finish_done")
        self.emit(journal, "request_registered", 100, request="earlier", planned_ns=None, completion_rule="finish_done")
        self.emit(journal, "request_finished", 600, request="later", outcome="not_started")
        self.emit(journal, "request_finished", 200, request="earlier", outcome="not_started")
        self.assertTrue(journal.close()["passed"])

    def test_concurrent_producers_get_contiguous_global_sequence(self):
        journal = self.journal()
        errors = []
        def worker(index):
            try:
                journal.emit("request_registered", f"r{index}", planned_ns=None, completion_rule="finish_done")
                journal.emit("request_finished", f"r{index}", outcome="not_started")
            except Exception as exc:
                errors.append(exc)
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertFalse(errors)
        report = journal.close()
        self.assertTrue(report["passed"], report)
        self.assertEqual([event["sequence"] for event in self.events(journal)], list(range(1, 25)))

    def test_global_attempt_identity_cannot_be_reused_by_another_request(self):
        journal = self.journal()
        self.register(journal, request="r1")
        self.register(journal, request="r2")
        self.emit(journal, "attempt_started", 200, request="r1", attempt="a", attempt_index=1)
        self.emit(journal, "attempt_finished", 300, request="r1", attempt="a", outcome="timeout")
        with self.assertRaises(obs.ObservationError):
            self.emit(journal, "attempt_started", 400, request="r2", attempt="a", attempt_index=1)
        self.assertFalse(journal.close()["passed"])

    def test_overlapping_attempt_and_post_terminal_events_are_rejected(self):
        journal = self.journal()
        self.register(journal)
        self.emit(journal, "attempt_started", 200, attempt="a", attempt_index=1)
        with self.assertRaises(obs.ObservationError):
            self.emit(journal, "attempt_started", 300, attempt="b", attempt_index=2)
        self.assertFalse(journal.close()["passed"])
        journal = self.success()
        with self.assertRaises(obs.ObservationError):
            self.emit(journal, "request_queued", 1400)
        self.assertFalse(journal.close()["passed"])

    def test_limits_fail_stop_without_silent_drops(self):
        for options in ({"max_events": 1}, {"max_bytes": 400}, {"max_record_bytes": 64}, {"max_requests": 1}):
            with self.subTest(options=options):
                journal = self.journal(**options)
                with self.assertRaises(obs.ObservationError):
                    self.register(journal)
                    self.register(journal, request="second")
                    self.emit(journal, "request_finished", 200, outcome="not_started")
                with self.assertRaises(obs.ObservationError):
                    self.emit(journal, "request_finished", 300, outcome="cancelled")
                result = journal.close()
                self.assertFalse(result["passed"])
                self.assertEqual(result["recorder"]["failed_emits"], 1)

    def test_closed_is_idempotent_but_never_accepts_more_events(self):
        journal = self.success()
        first = journal.close()
        first["requests"].clear()
        again = journal.close(completed=False)
        self.assertEqual(len(again["requests"]), 1)
        self.assertTrue(again["passed"])
        with self.assertRaises(obs.ObservationError):
            journal.emit("request_finished", "r", outcome="not_started")

    def test_new_directory_is_exclusive_and_invalid_options_create_nothing(self):
        journal = self.journal()
        before = (journal.output_dir / "journal.json").read_bytes()
        with self.assertRaises(FileExistsError):
            obs.RequestJournal(journal.output_dir, run_id="another", producer="fixture")
        self.assertEqual((journal.output_dir / "journal.json").read_bytes(), before)
        for key, value in [("run_id", "bad/id"), ("run_id", "é"), ("producer", "server-secret-text"),
                           ("max_events", True), ("max_bytes", 0), ("origin_ns", -1)]:
            with self.subTest(key=key, value=value):
                target = self.root / "invalid"
                kwargs = {"run_id": "r", "producer": "fixture", key: value}
                with self.assertRaises(ValueError):
                    obs.RequestJournal(target, **kwargs)
                self.assertFalse(target.exists())

    def test_syntactically_valid_mutations_cannot_bypass_lifecycle(self):
        mutations = {
            "sequence": lambda rows: rows[2].update(sequence=1),
            "clock": lambda rows: rows[4].update(observed_ns=1),
            "unknown_request": lambda rows: rows[4].update(request_id="different"),
            "unknown_attempt": lambda rows: rows[4].update(attempt_id="different"),
            "extra_field": lambda rows: rows[4].update(gpu_ms=3),
            "extra_data": lambda rows: rows[4]["data"].update(token_count=1),
            "unknown_kind": lambda rows: rows[4].update(kind="gpu_finished"),
            "boolean_time": lambda rows: rows[4].update(observed_ns=True),
            "nonascii_id": lambda rows: rows[4].update(request_id="测试"),
            "content_gap": lambda rows: rows[5]["data"].update(content_index=3),
            "usage_bool": lambda rows: rows[6]["data"].update(completion_tokens=True),
            "mismatched_terminal": lambda rows: rows[-1]["data"].update(outcome="timeout"),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                journal = self.success()
                journal.close()
                rows = self.events(journal)
                mutation(rows)
                self.replace_events(journal, rows)
                result = obs.replay_observations(journal.output_dir)
                self.assertFalse(result["valid"], result)
                self.assertFalse(result["passed"])

    def test_deleted_finish_even_with_recomputed_manifest_cannot_pass(self):
        journal = self.success()
        journal.close()
        rows = [row for row in self.events(journal) if row["kind"] != "finish_observed"]
        self.replace_events(journal, rows, renumber=True)
        result = obs.replay_observations(journal.output_dir)
        self.assertIn("completion_rule_not_satisfied", self.codes(result))

    def test_raw_hash_count_and_close_time_tampering_is_rejected(self):
        for mode in ("hash", "count", "close_time", "claim"):
            with self.subTest(mode=mode):
                journal = self.success()
                journal.close()
                path = journal.output_dir / "journal.json"
                value = json.loads(path.read_text())
                if mode == "hash": value["events"]["sha256"] = "0" * 64
                if mode == "count": value["events"]["count"] += 1
                if mode == "close_time": value["end_ns"] = 1
                if mode == "claim": value["claims"]["gpu_execution_verified"] = True
                path.write_bytes(obs._encode(value))
                self.assertFalse(obs.replay_observations(journal.output_dir)["valid"])

    def test_duplicate_json_keys_nonfinite_and_truncated_lines_are_rejected(self):
        for mode in ("duplicate", "nonfinite", "truncated", "blank"):
            with self.subTest(mode=mode):
                journal = self.success()
                journal.close()
                raw = (journal.output_dir / "events.jsonl").read_bytes()
                if mode == "duplicate": raw = raw.replace(b'"sequence":1}', b'"sequence":1,"sequence":1}', 1)
                if mode == "nonfinite": raw = raw.replace(b'"observed_ns":0,', b'"observed_ns":NaN,', 1)
                if mode == "truncated": raw = raw[:-1]
                if mode == "blank": raw += b"\n"
                self.replace_raw(journal, raw, len(self.events(journal)) if mode != "blank" else 12)
                self.assertFalse(obs.replay_observations(journal.output_dir)["valid"])

    def test_symlink_evidence_files_are_rejected(self):
        for name in ("journal.json", "events.jsonl"):
            with self.subTest(name=name):
                journal = self.success()
                journal.close()
                target = journal.output_dir / name
                outside = self.root / (name + str(self.index))
                outside.write_bytes(target.read_bytes())
                target.unlink()
                target.symlink_to(outside)
                self.assertIn("evidence_file_not_regular", self.codes(obs.replay_observations(journal.output_dir)))

    def test_missing_and_oversized_files_return_failed_reports(self):
        self.assertFalse(obs.replay_observations(self.root / "missing")["passed"])
        journal = self.success()
        journal.close()
        for kwargs in ({"max_bytes": 10}, {"max_events": 2}):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(obs.replay_observations(journal.output_dir, **kwargs)["valid"])
        (journal.output_dir / "journal.json").write_bytes(b"x" * (obs._MAX_MANIFEST_BYTES + 1))
        self.assertIn("manifest_size_limit", self.codes(obs.replay_observations(journal.output_dir)))

    def test_replay_deadline_and_invalid_args_are_distinct(self):
        journal = self.success()
        journal.close()
        with patch.object(obs.time, "monotonic", side_effect=[0, 2]):
            report = obs.replay_observations(journal.output_dir, timeout_s=1)
        self.assertIn("replay_deadline_exceeded", self.codes(report))
        for value in (True, 0, -1, float("nan"), float("inf"), "1", 10**400):
            with self.subTest(value=value), self.assertRaises(ValueError):
                obs.replay_observations(journal.output_dir, timeout_s=value)

    def test_file_mutation_during_replay_is_detected(self):
        journal = self.success()
        journal.close()
        original = obs._Replay.accept
        mutated = False
        def accept_and_mutate(machine, event):
            nonlocal mutated
            original(machine, event)
            if not mutated:
                mutated = True
                path = journal.output_dir / "events.jsonl"
                with path.open("ab") as stream:
                    stream.write(b" ")
        with patch.object(obs._Replay, "accept", accept_and_mutate):
            report = obs.replay_observations(journal.output_dir)
        self.assertFalse(report["valid"])

    def test_io_failure_propagates_and_preserves_failed_evidence(self):
        journal = self.journal()
        self.register(journal)
        original = journal._stream
        class BrokenWriter:
            def write(self, value): raise OSError("secret-reflected-server-value")
            def flush(self): return original.flush()
            def fileno(self): return original.fileno()
            def close(self): return original.close()
        journal._stream = BrokenWriter()
        with self.assertRaises(obs.ObservationError) as caught:
            self.emit(journal, "request_finished", 200, outcome="cancelled")
        self.assertNotIn("secret-reflected", str(caught.exception))
        report = journal.close()
        self.assertTrue(report["valid"], report)
        self.assertFalse(report["capture_complete"])
        self.assertEqual(report["counts"]["requests_incomplete"], 1)
        self.assertEqual(report["recorder"]["failed_emits"], 1)
        self.assertNotIn("secret-reflected", (journal.output_dir / "journal.json").read_text())

    def test_manifest_tamper_during_recording_is_not_overwritten_by_close(self):
        journal = self.success()
        path = journal.output_dir / "journal.json"
        altered = b'{"changed":true}\n'
        path.write_bytes(altered)
        report = journal.close()
        self.assertFalse(report["passed"])
        self.assertEqual(path.read_bytes(), altered)
        self.assertIn("manifest_changed", self.codes(report))

    def test_malformed_manifest_shapes_return_failure_instead_of_raising(self):
        malformed = [[], None, True, {"schema_version": 1}, {"run_id": "x"}]
        for value in malformed:
            with self.subTest(value=value):
                journal = self.success()
                journal.close()
                (journal.output_dir / "journal.json").write_bytes(obs._encode(value))
                report = obs.replay_observations(journal.output_dir)
                self.assertFalse(report["valid"])
                self.assertFalse(report["passed"])
                self.assertIsNone(report["output_tokens_per_s"])

    def test_partial_write_is_retained_but_never_certified(self):
        journal = self.journal()
        self.register(journal)
        original = journal._stream
        class ShortWriter:
            def write(self, value): return original.write(value[:10])
            def flush(self): return original.flush()
            def fileno(self): return original.fileno()
            def close(self): return original.close()
        journal._stream = ShortWriter()
        before = (journal.output_dir / "events.jsonl").read_bytes()
        with self.assertRaises(obs.ObservationError):
            self.emit(journal, "request_finished", 200, outcome="cancelled")
        report = journal.close()
        self.assertFalse(report["valid"])
        self.assertFalse(report["capture_complete"])
        raw = (journal.output_dir / "events.jsonl").read_bytes()
        self.assertEqual(len(raw), len(before) + 10)
        self.assertTrue(raw.startswith(before))

    def test_observed_emit_wall_includes_synchronous_io_and_is_not_gpu_time(self):
        result = self.success().close()
        recorder = result["recorder"]
        self.assertEqual(recorder["emit_calls"], result["counts"]["events"])
        self.assertGreater(recorder["emit_wall_ns_total"], 0)
        self.assertGreaterEqual(recorder["emit_wall_ns_total"], recorder["emit_wall_ns_max"])
        self.assertGreaterEqual(recorder["emit_wall_ns_total"], recorder["write_flush_wall_ns_total"])
        self.assertEqual(result["capture_incomplete_reasons"], [])
        self.assertFalse(result["engine_phase_timings_available"])


if __name__ == "__main__":
    unittest.main()
