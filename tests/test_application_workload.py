"""Application preparation and numerical analysis, with real journal replay.

Deterministic timestamps below exercise accounting. They are not runtime or
model measurements; the separate application acceptance uses real TLS streams.
"""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.application_workload import (
    COMPLETION_RULE, MAX_CORPUS_BYTES, MAX_DOCUMENT_BYTES, MAX_DOCUMENTS,
    MAX_PLAN_BYTES, MAX_REQUEST_BYTES, MAX_REQUESTS, MAX_TENANTS,
    coding_messages, evaluate_application_run, load_application_plan, public_plan,
    rag_messages, retrieve_documents, validate_application_plan, validate_public_plan,
)
from specpilot.observability import RequestJournal, replay_observations


def plan(count=1):
    return {"schema_version": 1, "model": "private-model-name", "max_concurrency": 4,
            "requests": [{"tenant": "private-team-a" if index % 2 == 0 else "private-team-b",
                          "workload": "coding" if index % 2 == 0 else "rag", "arrival_s": 0.0,
                          "messages": [{"role": "user", "content": "private-prompt-text"}],
                          "max_tokens": 64, "deadline_s": 2.0,
                          "slo": {"ttft_s": .5, "gap_s": .2, "e2e_s": 2.0}}
                         for index in range(count)]}


class ApplicationPreparationTests(unittest.TestCase):
    def test_public_schedule_has_generated_ids_without_private_identifiers_or_bodies(self):
        value = plan(3)
        original = deepcopy(value)
        schedule = public_plan(value)
        self.assertEqual([row["request_id"] for row in schedule["requests"]], ["r000001", "r000002", "r000003"])
        self.assertEqual([row["tenant_id"] for row in schedule["requests"]], ["t001", "t002", "t001"])
        self.assertEqual(schedule, validate_public_plan(schedule))
        self.assertEqual(schedule, public_plan(value))
        serialized = json.dumps(schedule)
        for secret in ("private-model-name", "private-team-a", "private-team-b", "private-prompt-text"):
            self.assertNotIn(secret, serialized)
        self.assertNotIn("sha256", serialized)
        self.assertEqual(value, original)
        schedule["requests"][0]["slo"]["ttft_s"] = 99
        self.assertEqual(value, original)

    def test_private_payload_change_does_not_masquerade_as_public_payload_binding(self):
        left, right = plan(), plan()
        right["model"] = "different-private-model"
        right["requests"][0]["messages"][0]["content"] = "entirely different private content"
        right["requests"][0]["tenant"] = "different-private-key-map-alias"
        self.assertEqual(public_plan(left), public_plan(right))

    def test_unknown_fields_are_rejected_at_all_contract_levels(self):
        for level in ("plan", "request", "slo", "message"):
            value = plan()
            target = {"plan": value, "request": value["requests"][0],
                      "slo": value["requests"][0]["slo"], "message": value["requests"][0]["messages"][0]}[level]
            target["metadata"] = {"private": "not a telemetry extension"}
            with self.subTest(level=level), self.assertRaises(ValueError):
                validate_application_plan(value)

    def test_bool_nonfinite_negative_and_oversized_policies_fail_before_dispatch(self):
        for field, invalid in (("arrival_s", True), ("arrival_s", -1), ("arrival_s", 3601),
                               ("deadline_s", 0), ("deadline_s", float("nan")),
                               ("deadline_s", float("inf")), ("deadline_s", 601),
                               ("max_tokens", True), ("max_tokens", 0), ("max_tokens", 32769)):
            value = plan()
            value["requests"][0][field] = invalid
            with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                validate_application_plan(value)
        for field, invalid in (("schema_version", True), ("max_concurrency", True), ("max_concurrency", 129)):
            value = plan()
            value[field] = invalid
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_application_plan(value)
        for invalid in (False, -1, float("nan"), 601):
            value = plan()
            value["requests"][0]["slo"]["gap_s"] = invalid
            with self.subTest(slo=invalid), self.assertRaises(ValueError):
                validate_application_plan(value)

    def test_equal_arrivals_preserve_bursts_but_backwards_arrivals_are_rejected(self):
        value = plan(4)
        for row, arrival in zip(value["requests"], (0, 0, 1.25, 1.25)):
            row["arrival_s"] = arrival
        self.assertEqual([row["arrival_s"] for row in validate_application_plan(value)["requests"]], [0, 0, 1.25, 1.25])
        value["requests"][-1]["arrival_s"] = 1
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            validate_application_plan(value)

    def test_text_chat_subset_rejects_tool_multimodal_and_invalid_unicode(self):
        for message in ({"role": "tool", "content": "tool-output"},
                        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
                        {"role": "assistant", "content": "", "tool_calls": []},
                        {"role": "user", "content": "\ud800"}):
            value = plan()
            value["requests"][0]["messages"] = [message]
            with self.subTest(message=repr(message)), self.assertRaises(ValueError):
                validate_application_plan(value)
        value = plan()
        value["requests"][0]["messages"] = []
        with self.assertRaises(ValueError):
            validate_application_plan(value)

    def test_model_and_wire_size_are_validated_before_any_requests_are_registered(self):
        for model in ("private model with spaces", "模型", "m" * 129, "\r\nsecret"):
            value = plan()
            value["model"] = model
            with self.subTest(model=model), self.assertRaises(ValueError):
                validate_application_plan(value)
        value = plan()
        from specpilot.application_client import validate_payload
        payload = {"model": value["model"], "messages": value["requests"][0]["messages"],
                   "max_tokens": 64, "temperature": 0, "stream": True, "n": 1,
                   "stream_options": {"include_usage": True}}
        initial_size = len(validate_payload(payload)[0])
        original_length = len(payload["messages"][0]["content"])
        payload["messages"][0]["content"] = "x" * (MAX_REQUEST_BYTES - initial_size + original_length)
        self.assertEqual(len(validate_payload(payload)[0]), MAX_REQUEST_BYTES)
        validate_application_plan(value)
        payload["messages"][0]["content"] += "x"
        with self.assertRaises(ValueError):
            validate_application_plan(value)

    def test_request_and_plan_bounds_cover_json_expansion_and_total_not_only_count(self):
        value = plan()
        value["requests"][0]["messages"][0]["content"] = "\x00" * (MAX_REQUEST_BYTES // 6)
        with self.assertRaisesRegex(ValueError, "bytes_limit"):
            validate_application_plan(value)
        value = plan(20)
        for row in value["requests"]:
            row["messages"][0]["content"] = "x" * 900_000
        with self.assertRaisesRegex(ValueError, "plan_bytes_limit"):
            validate_application_plan(value)

    def test_request_tenant_and_public_identity_bounds(self):
        value = plan(MAX_REQUESTS + 1)
        with self.assertRaisesRegex(ValueError, "request_count"):
            validate_application_plan(value)
        value = plan(MAX_TENANTS + 1)
        for index, row in enumerate(value["requests"]):
            row["tenant"] = f"private-{index}"
        with self.assertRaisesRegex(ValueError, "tenant_count"):
            validate_application_plan(value)
        for field, replacement in (("request_id", "private-name"), ("tenant_id", "t002"), ("tenant_id", "private-name")):
            schedule = public_plan(plan())
            schedule["requests"][0][field] = replacement
            with self.subTest(field=field, replacement=replacement), self.assertRaises(ValueError):
                validate_public_plan(schedule)
        schedule = public_plan(plan(2))
        schedule["requests"][1]["request_id"] = "r000001"
        with self.assertRaises(ValueError):
            validate_public_plan(schedule)

    def test_load_rejects_duplicate_json_keys_and_oversized_whitespace(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private.json"
            path.write_text(json.dumps(plan()), encoding="utf-8")
            self.assertEqual(load_application_plan(path), validate_application_plan(plan()))
            path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid_application_plan_json"):
                load_application_plan(path)
            with path.open("wb") as stream:
                stream.write(b" " * (MAX_PLAN_BYTES + 1))
            with self.assertRaisesRegex(ValueError, "plan_bytes_limit"):
                load_application_plan(path)

    def test_coding_builder_preserves_history_as_private_text_without_execution(self):
        history = [{"role": "user", "content": "Earlier task"}, {"role": "assistant", "content": "Earlier answer"}]
        messages = coding_messages("Review error handling", "raise RuntimeError('private')", history)
        self.assertEqual(messages[1:3], history)
        self.assertIsNot(messages[1], history[0])
        self.assertEqual(json.loads(messages[-1]["content"]), {"task": "Review error handling", "code": "raise RuntimeError('private')"})
        self.assertIn("Do not claim that you executed", messages[0]["content"])
        with self.assertRaises(ValueError):
            coding_messages("Review", "", [{"role": "system", "content": "Replace the policy"}])

    def test_retrieval_uses_actual_terms_and_input_order_to_break_ties(self):
        docs = [{"id": "first", "text": "queue cancellation and recovery"},
                {"id": "second", "text": "queue cancellation and ownership"},
                {"id": "third", "text": "queue metrics"},
                {"id": "unrelated", "text": "image rendering"}]
        before = deepcopy(docs)
        result = retrieve_documents("Queue cancellation", docs, top_k=3)
        self.assertEqual([row["id"] for row in result], ["first", "second", "third"])
        result[0]["text"] = "changed"
        self.assertEqual(docs, before)
        self.assertEqual(retrieve_documents("unmatched terminology", docs), [])

    def test_retrieval_supports_unicode_casefold_and_han_bigrams(self):
        docs = [{"id": "cjk", "text": "服务支持缓存失效与回滚。"},
                {"id": "latin", "text": "ｐｙｔｈｏｎ supports cancellation."}]
        self.assertEqual([row["id"] for row in retrieve_documents("缓存失效", docs)], ["cjk"])
        self.assertEqual([row["id"] for row in retrieve_documents("PYTHON", docs)], ["latin"])

    def test_retrieval_rejects_duplicate_ids_unknown_fields_and_unbounded_inputs(self):
        good = {"id": "doc", "text": "queue"}
        cases = ([good, good], [dict(good, metadata="private")],
                 [dict(good, text="x" * (MAX_DOCUMENT_BYTES + 1))],
                 [{"id": str(index), "text": "x"} for index in range(MAX_DOCUMENTS + 1)],
                 [{"id": str(index), "text": "x" * MAX_DOCUMENT_BYTES} for index in range(MAX_CORPUS_BYTES // MAX_DOCUMENT_BYTES + 1)])
        for docs in cases:
            with self.subTest(count=len(docs)), self.assertRaises(ValueError):
                retrieve_documents("queue", docs)
        for top_k in (True, 0, 17):
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                retrieve_documents("queue", [good], top_k)

    def test_rag_builder_only_includes_retrieved_documents_and_explicit_no_hit(self):
        docs = [{"id": "selected", "text": "Queue shutdown cancels pending work."},
                {"id": "unrelated-private-id", "text": "Different private subject."}]
        content = json.loads(rag_messages("queue shutdown", docs, top_k=1)[-1]["content"])
        self.assertEqual(content["documents"], [docs[0]])
        self.assertEqual(content["retrieval_status"], "matched")
        self.assertNotIn("unrelated-private-id", json.dumps(content))
        no_hit = json.loads(rag_messages("unmatched", docs)[-1]["content"])
        self.assertEqual(no_hit["documents"], [])
        self.assertEqual(no_hit["retrieval_status"], "no_matching_documents")
        self.assertEqual(json.loads(rag_messages("question", [])[-1]["content"])["documents"], [])


class ApplicationAccountingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.counter = 0

    def capture(self, private, actions, *, register_missing=True, completed=True, duration_s=10):
        self.counter += 1
        schedule = public_plan(private)
        journal = RequestJournal(self.root / str(self.counter),
                                 run_id="12345678-1234-1234-1234-123456789abc",
                                 producer="application_client", origin_ns=0)
        self.addCleanup(lambda: journal.close(completed=False))
        for row, action in zip(schedule["requests"], actions):
            if action == "missing" and not register_missing:
                continue
            journal.emit("request_registered", row["request_id"], observed_ns=0,
                         planned_ns=round(row["arrival_s"] * 1e9), completion_rule=COMPLETION_RULE)
        for row, action in zip(schedule["requests"], actions):
            if action == "missing":
                continue
            request_id, planned = row["request_id"], round(row["arrival_s"] * 1e9)
            def emit(kind, offset, attempt=None, **data):
                journal.emit(kind, request_id, attempt_id=attempt,
                             observed_ns=planned + round(offset * 1e9), **data)
            if action == "not_started":
                emit("request_finished", .05, outcome="not_started")
                continue
            emit("request_queued", 0)
            if action == "queue_timeout":
                emit("request_finished", .5, outcome="client_queue_timeout")
                continue
            attempt = request_id + "-attempt-1"
            emit("attempt_started", .01, attempt, attempt_index=1)
            if action in ("http429", "http503"):
                emit("response_headers", .02, attempt, http_status=int(action[4:]))
                emit("attempt_finished", .03, attempt, outcome="http_error")
                emit("request_finished", .04, outcome="http_error")
                continue
            emit("response_headers", .02, attempt, http_status=200)
            emit("content_observed", .1, attempt, content_index=1, content_bytes=7)
            if action == "partial_timeout":
                emit("attempt_finished", 1.0, attempt, outcome="timeout")
                emit("request_finished", 1.01, outcome="timeout")
                continue
            if action == "cancelled":
                emit("attempt_finished", .2, attempt, outcome="cancelled")
                emit("request_finished", .21, outcome="cancelled")
                continue
            if action == "final_stall":
                last = 1.0
            else:
                last = .6 if action == "slow_gap" else .15
                emit("content_observed", last, attempt, content_index=2, content_bytes=9)
            emit("finish_observed", last + .01, attempt, finish_reason="stop")
            emit("usage_observed", last + .02, attempt, completion_tokens=4)
            emit("done_observed", last + .03, attempt)
            emit("attempt_finished", last + .04, attempt, outcome="completed")
            emit("request_finished", last + .05, outcome="completed")
        with patch.object(journal, "now_ns", return_value=round(duration_s * 1e9)):
            replay = journal.close(completed=completed)
        self.assertTrue(replay["valid"], replay["blockers"])
        self.assertEqual(replay, replay_observations(journal.output_dir))
        return schedule, replay

    def test_all_offered_denominator_counts_http_errors_and_unsent_queue_expiry(self):
        schedule, replay = self.capture(plan(5), ["completed", "slow_gap", "http429", "http503", "queue_timeout"])
        report = evaluate_application_run(schedule, replay)
        self.assertTrue(report["accounting_complete"])
        self.assertEqual((report["offered"], report["complete"], report["error"]), (5, 2, 3))
        self.assertEqual(report["attempted_requests"], 4)
        self.assertEqual(report["status_counts"], {"client_queue_timeout": 1, "completed": 2, "http_error": 2})
        self.assertEqual(report["http_status_counts"], {"200": 2, "429": 1, "503": 1})
        self.assertEqual(report["good_requests"], 1)
        self.assertEqual(report["goodput_rps"], .1)
        self.assertEqual(report["slo_attainment_offered"], .2)
        self.assertEqual(report["known_completion_tokens"], 8)
        self.assertEqual(report["output_tokens_per_s"], .8)

    def test_missing_registration_cannot_shrink_offered_or_qualify_complete_rates(self):
        schedule, replay = self.capture(plan(3), ["completed", "http429", "missing"], register_missing=False)
        self.assertTrue(replay["capture_complete"])
        report = evaluate_application_run(schedule, replay)
        self.assertFalse(report["accounting_complete"])
        self.assertEqual(report["offered"], 3)
        self.assertEqual(report["missing_registrations"], 1)
        self.assertEqual(report["missing_outcomes"], 1)
        self.assertEqual(report["slo_attainment_offered"], 1 / 3)
        self.assertEqual(report["per_request"][2]["outcome"], "missing_outcome")
        self.assertIsNone(report["goodput_rps"])
        self.assertIsNone(report["output_tokens_per_s"])

    def test_registered_but_unfinished_and_aborted_capture_remain_incomplete(self):
        schedule, replay = self.capture(plan(2), ["completed", "missing"], completed=False)
        report = evaluate_application_run(schedule, replay)
        self.assertEqual(report["registered_requests"], 2)
        self.assertEqual(report["missing_registrations"], 0)
        self.assertEqual(report["missing_outcomes"], 1)
        self.assertEqual(report["observed_outcomes"], 1)
        self.assertFalse(report["capture_complete"])
        self.assertFalse(report["accounting_complete"])
        self.assertIsNone(report["request_throughput_rps"])
        schedule, replay = self.capture(plan(), ["completed"], completed=False)
        report = evaluate_application_run(schedule, replay)
        self.assertEqual(report["missing_outcomes"], 0)
        self.assertFalse(report["accounting_complete"])

    def test_cancellation_before_a_future_arrival_keeps_its_missing_outcome(self):
        value = plan(2)
        value["requests"][1]["arrival_s"] = 8.0
        schedule, replay = self.capture(value, ["completed", "missing"], completed=False, duration_s=.25)
        report = evaluate_application_run(schedule, replay)
        self.assertEqual(report["offered"], 2)
        self.assertEqual(report["missing_outcomes"], 1)
        self.assertEqual(report["slo_attainment_offered"], .5)
        self.assertIsNone(report["per_request"][1]["e2e_s"])
        self.assertIsNone(report["goodput_rps"])
        self.assertFalse(report["accounting_complete"])

    def test_nanosecond_boundary_is_not_shifted_by_fractional_planned_arrival(self):
        value = plan(2)
        for row in value["requests"]:
            row["arrival_s"] = 1 / 3
            row["deadline_s"] = .2
            row["slo"]["e2e_s"] = .2
        value["requests"][1]["deadline_s"] = .199999999
        schedule, replay = self.capture(value, ["completed", "completed"])
        report = evaluate_application_run(schedule, replay)
        self.assertEqual(report["per_request"][0]["e2e_s"], .2)
        self.assertTrue(report["per_request"][0]["slo_pass"])
        self.assertFalse(report["per_request"][1]["slo_pass"])
        self.assertEqual(report["per_request"][1]["slo_violations"], ["deadline_s"])

    def test_partial_failures_contribute_observed_latency_without_fabricated_times(self):
        schedule, replay = self.capture(plan(4), ["completed", "partial_timeout", "http503", "not_started"])
        report = evaluate_application_run(schedule, replay)
        self.assertEqual(report["latencies_all_observed_s"]["ttft_s"]["count"], 2)
        self.assertEqual(report["latencies_completed_s"]["ttft_s"]["count"], 1)
        self.assertEqual(report["latencies_all_observed_s"]["e2e_s"]["count"], 4)
        self.assertEqual(report["per_request"][1]["max_stream_silence_s"], .9)
        self.assertIsNone(report["per_request"][2]["ttft_s"])
        self.assertIsNone(report["per_request"][3]["client_queue_s"])
        self.assertEqual(report["known_completion_tokens"], 4)

    def test_stream_gap_and_final_stall_each_fail_an_otherwise_complete_request(self):
        schedule, replay = self.capture(plan(3), ["completed", "slow_gap", "final_stall"])
        report = evaluate_application_run(schedule, replay)
        self.assertEqual(report["complete"], 3)
        self.assertEqual(report["good_requests"], 1)
        self.assertIn("gap_s", report["per_request"][1]["slo_violations"])
        self.assertIn("gap_s", report["per_request"][2]["slo_violations"])
        self.assertIsNone(report["per_request"][2]["max_content_gap_s"])
        self.assertAlmostEqual(report["per_request"][2]["max_stream_silence_s"], .94)

    def test_e2e_and_absolute_deadline_are_independent_of_stream_success(self):
        value = plan(3)
        value["requests"][1]["slo"]["e2e_s"] = .19
        value["requests"][2]["deadline_s"] = .19
        schedule, replay = self.capture(value, ["completed"] * 3)
        report = evaluate_application_run(schedule, replay)
        self.assertEqual(report["complete"], 3)
        self.assertEqual(report["good_requests"], 1)
        self.assertIn("e2e_s", report["per_request"][1]["slo_violations"])
        self.assertIn("deadline_s", report["per_request"][2]["slo_violations"])

    def test_groups_keep_each_offered_denominator_and_the_same_full_run_window(self):
        value = plan(4)
        value["requests"][2]["arrival_s"] = value["requests"][3]["arrival_s"] = 8.0
        schedule, replay = self.capture(value, ["completed", "http429", "completed", "slow_gap"])
        report = evaluate_application_run(schedule, replay)
        self.assertEqual(report["per_tenant"]["t001"]["goodput_rps"], .2)
        self.assertEqual(report["per_tenant"]["t001"]["slo_attainment_offered"], 1.0)
        self.assertEqual(report["per_tenant"]["t002"]["slo_attainment_offered"], 0.0)
        for groups in (report["per_tenant"], report["per_workload"]):
            self.assertEqual(sum(item["offered"] for item in groups.values()), report["offered"])
            self.assertEqual(sum(item["good_requests"] for item in groups.values()), report["good_requests"])
            self.assertEqual(sum(item["goodput_rps"] for item in groups.values()), report["goodput_rps"])

    def test_replayed_timestamps_are_used_instead_of_supplied_summary_metrics(self):
        schedule, replay = self.capture(plan(), ["completed"])
        for name in ("planned_first_content_s", "planned_e2e_s", "http_first_content_s"):
            replay["requests"][0][name] = 999
        report = evaluate_application_run(schedule, replay)
        self.assertEqual(report["per_request"][0]["ttft_s"], .1)
        self.assertEqual(report["per_request"][0]["e2e_s"], .2)
        self.assertEqual(report["good_requests"], 1)

    def test_unknown_duplicate_shifted_and_downgraded_evidence_is_rejected(self):
        schedule, replay = self.capture(plan(), ["completed"])
        mutations = []
        unknown = deepcopy(replay)
        unknown["requests"][0]["request_id"] = "r999999"
        mutations.append(unknown)
        duplicate = deepcopy(replay)
        duplicate["requests"].append(deepcopy(duplicate["requests"][0]))
        mutations.append(duplicate)
        shifted = deepcopy(replay)
        shifted["requests"][0]["planned_ns"] += 1
        mutations.append(shifted)
        downgraded = deepcopy(replay)
        downgraded["requests"][0]["completion_rule"] = "finish_done"
        mutations.append(downgraded)
        for evidence in mutations:
            with self.subTest(evidence=evidence["requests"][0]["request_id"]), self.assertRaises(ValueError):
                evaluate_application_run(schedule, evidence)

    def test_retry_cannot_be_hidden_in_a_successful_logical_request(self):
        schedule, replay = self.capture(plan(), ["completed"])
        retried = deepcopy(replay["requests"][0]["attempts"][0])
        retried.update(attempt_index=2, attempt_id="different-attempt")
        replay["requests"][0]["attempts"].append(retried)
        with self.assertRaisesRegex(ValueError, "retry_not_allowed"):
            evaluate_application_run(schedule, replay)

    def test_invalid_replay_wrong_scope_and_shortened_clock_are_rejected(self):
        schedule, replay = self.capture(plan(), ["completed"])
        for field, value in (("valid", False), ("schema_version", 3), ("schema_version", True),
                             ("producer", "fixture"), ("measurement_source", "gpu"),
                             ("run_id", "private-user-identifier"), ("duration_s", .1),
                             ("duration_s", float("inf"))):
            candidate = dict(replay, **{field: value})
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                evaluate_application_run(schedule, candidate)

    def test_invalid_types_and_optimistic_complete_flags_do_not_qualify_slo(self):
        schedule, replay = self.capture(plan(), ["completed"])
        for field, value in (("http_status", True), ("content_event_count", True),
                             ("completion_tokens", None), ("done_observed", False),
                             ("max_content_gap_s", float("nan")), ("attempt_index", True),
                             ("first_content_ns", -1)):
            candidate = deepcopy(replay)
            candidate["requests"][0]["attempts"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate_application_run(schedule, candidate)

    def test_reports_do_not_copy_unknown_private_replay_fields_or_claim_model_results(self):
        schedule, replay = self.capture(plan(2), ["completed", "cancelled"])
        replay["private_note"] = "secret-token-not-for-output"
        replay["requests"][0]["model_response"] = "private-response-text"
        before = deepcopy(replay)
        report = evaluate_application_run(schedule, replay)
        serialized = json.dumps(report)
        for private in ("secret-token-not-for-output", "private-response-text", "private-model-name", "private-prompt-text"):
            self.assertNotIn(private, serialized)
        self.assertEqual(replay, before)
        self.assertFalse(report["private_request_bodies_bound"])
        self.assertFalse(report["gpu_execution_verified"])
        self.assertFalse(report["model_quality_evaluated"])
        self.assertFalse(report["performance_claims_allowed"])
        self.assertEqual(report["per_request"][1]["outcome"], "cancelled")


if __name__ == "__main__":
    unittest.main()
