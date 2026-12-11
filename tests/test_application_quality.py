"""Known-answer Hotpot formulae, complete denominators and inert code labels."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from specpilot.application_quality import (HOTPOT_RESPONSE_INSTRUCTION, QUALITY_PROTOCOL,
    normalize_hotpot_answer, score_application_quality, validate_quality_inputs)


def request(workload="rag", *, documents=None):
    if documents is None:
        documents = [{"id": "d001", "title": "Private Alpha", "sentences": ["First.", "Second."]},
                     {"id": "d002", "title": "Private Beta", "sentences": ["Third."]}]
    messages = [{"role": "system", "content": HOTPOT_RESPONSE_INSTRUCTION},
                {"role": "user", "content": json.dumps({"question": "Private question?",
                                                        "documents": documents})}]
    if workload == "coding":
        messages = [{"role": "user", "content": "def private_function(x):"}]
    return {"tenant": "private-tenant", "workload": workload, "arrival_s": 0,
            "deadline_s": 2, "max_tokens": 256, "messages": messages,
            "slo": {"ttft_s": 1, "gap_s": 1, "e2e_s": 2}}


def plan(rows=None):
    return {"schema_version": 1, "model": "private-model", "max_concurrency": 2,
            "requests": rows or [request()]}


def label(index=1, *, answer="amber stone", support=None, coding=False):
    return {"request_id": f"r{index:06d}", "record_id": f"private-source:item-{index}",
            "source_id": "private-source", "adapter": "humanevalplus" if coding else "hotpotqa",
            "original_id": f"item-{index}", "group_id": "a" * 64,
            "labels": {"canonical_solution": "inert code", "entry_point": "private_function",
                       "test": "raise RuntimeError('DO_NOT_EXECUTE_LABELS')"} if coding else {
                "answer": answer,
                "supporting_facts": [["Private Alpha", 0], ["Private Beta", 0]]
                    if support is None else support}}


def response(index=1, *, answer="amber stone", citations=None, text=None, **changes):
    if text is None:
        text = json.dumps({"answer": answer, "citations":
            [["d001", 0], ["d002", 0]] if citations is None else citations})
    size = len(text.encode("utf-8"))
    result = {"request_id": f"r{index:06d}", "outcome": "completed", "finish_reason": "stop",
              "capture_complete": True, "text": text, "observed_bytes": size,
              "retained_bytes": size, "limit_exceeded": False, "completion_tokens": 32,
              "attempted": True, "done_received": True}
    result.update(changes)
    return result


class ApplicationQualityTests(unittest.TestCase):
    def score(self, output=None, expected=None, request_plan=None):
        return score_application_quality(request_plan or plan(), expected or [label()],
                                         output or [response()])

    def test_exact_answer_and_support_match_are_all_one(self):
        result = self.score()
        self.assertEqual(result["records"][0]["status"], "scored")
        self.assertEqual(set(result["summary"]["hotpotqa"]["metrics"].values()), {1.0})
        self.assertEqual(result["summary"]["hotpotqa"]["offered"], 1)
        self.assertEqual(result["summary"]["hotpotqa"]["scored"], 1)
        self.assertFalse(result["summary"]["official_hotpot_submission"])
        self.assertFalse(result["summary"]["citation_entailment_verified"])
        self.assertEqual(QUALITY_PROTOCOL["hotpot_reference_revision"],
                         "fa3a36370899e1d85822de61e58c85ea19993154")

    def test_partial_answer_and_support_use_joint_precision_recall_product(self):
        metrics = self.score([response(answer="amber", citations=[["d001", 0]])])["records"][0]["metrics"]
        self.assertEqual(metrics["em"], 0)
        self.assertEqual(metrics["prec"], 1)
        self.assertEqual(metrics["recall"], .5)
        self.assertAlmostEqual(metrics["f1"], 2 / 3)
        self.assertEqual(metrics["sp_em"], 0)
        self.assertAlmostEqual(metrics["sp_f1"], 2 / 3)
        self.assertEqual(metrics["joint_prec"], 1)
        self.assertEqual(metrics["joint_recall"], .25)
        self.assertEqual(metrics["joint_f1"], .4)

    def test_answer_multiset_overlap_counts_repeated_words(self):
        metrics = self.score([response(answer="amber amber")], [label(answer="amber stone")])["records"][0]["metrics"]
        self.assertEqual(metrics["prec"], .5)
        self.assertEqual(metrics["recall"], .5)
        self.assertEqual(metrics["f1"], .5)

    def test_boolean_and_noanswer_mismatch_never_get_token_overlap_credit(self):
        for predicted, gold in (("yes no", "yes"), ("yes", "yes indeed"),
                                ("no", "yes"), ("noanswer", "noanswer detail")):
            with self.subTest(predicted=predicted, gold=gold):
                metrics = self.score([response(answer=predicted)], [label(answer=gold)])["records"][0]["metrics"]
                self.assertEqual([metrics[k] for k in ("em", "f1", "prec", "recall")], [0] * 4)

    def test_normalization_matches_english_reference_not_unicode_semantics(self):
        self.assertEqual(normalize_hotpot_answer("  The, AMBER-stone!  "), "amberstone")
        self.assertEqual(normalize_hotpot_answer("An amber   stone"), "amber stone")
        self.assertNotEqual(normalize_hotpot_answer("Ａ"), normalize_hotpot_answer("A"))
        self.assertNotEqual(normalize_hotpot_answer("amber—stone"), "amberstone")

    def test_empty_normalized_answer_and_empty_support_follow_reference_edges(self):
        metrics = self.score([response(answer="the", citations=[])],
                             [label(answer="an", support=[])])["records"][0]["metrics"]
        self.assertEqual(metrics["em"], 1)
        self.assertEqual(metrics["f1"], 0)
        self.assertEqual(metrics["sp_em"], 1)
        self.assertEqual(metrics["sp_f1"], 0)
        self.assertEqual(metrics["joint_em"], 1)
        self.assertEqual(metrics["joint_f1"], 0)

    def test_gold_support_is_a_set_even_with_duplicate_source_facts(self):
        result = self.score([response(citations=[["d001", 0]])],
                            [label(support=[["Private Alpha", 0], ["Private Alpha", 0]])])
        self.assertEqual(result["records"][0]["metrics"]["sp_em"], 1)

    def test_valid_but_wrong_citation_gets_zero_support_without_erasing_answer(self):
        metrics = self.score([response(citations=[["d001", 1]])])["records"][0]["metrics"]
        self.assertEqual(metrics["em"], 1)
        self.assertEqual(metrics["f1"], 1)
        self.assertEqual(metrics["sp_f1"], 0)
        self.assertEqual(metrics["joint_em"], 0)

    def test_malformed_json_never_gets_repaired_or_partial_answer_credit(self):
        bodies = ["```json\n" + response()["text"] + "\n```",
                  response()["text"] + " trailing", "not-json",
                  '{"answer":"amber stone","answer":"wrong","citations":[]}',
                  '{"answer":"amber stone","citations":[],"private-key":null}',
                  '{"answer":NaN,"citations":[]}',
                  '{"answer":"\\ud800","citations":[]}',
                  '{"answer":"","citations":[]}',
                  '{"answer":"amber stone","citations":null}']
        for body in bodies:
            with self.subTest(body=body):
                result = self.score([response(text=body)])
                self.assertEqual(result["records"][0]["status"], "invalid_prediction")
                self.assertEqual(set(result["records"][0]["metrics"].values()), {0.0})
                self.assertEqual(result["summary"]["hotpotqa"]["offered"], 1)

    def test_citation_reference_types_bounds_and_duplicates_are_strict(self):
        for citations in ([["d999", 0]], [["d001", -1]], [["d001", 2]],
                          [["d001", True]], [["d001", 0.0]], [["d001", "0"]],
                          [["Private Alpha", 0]], [["d001", 0], ["d001", 0]],
                          [{"document": "d001", "sentence": 0}], [[None, 0]]):
            with self.subTest(citations=citations):
                result = self.score([response(citations=citations)])
                self.assertEqual(result["records"][0]["status"], "invalid_prediction")
                self.assertEqual(result["records"][0]["metrics"]["em"], 0)

    def test_all_offered_hotpot_denominator_includes_every_failed_response(self):
        rows = [response(), response(2, answer="amber", citations=[["d001", 0]]),
                response(3, citations=[["d001", 1]]), response(4, citations=[["d999", 0]]),
                response(5, text="malformed"), response(6, finish_reason="length"),
                response(7, outcome="incomplete_stream", capture_complete=False, done_received=False),
                response(8, text="", outcome="http_error", capture_complete=False,
                         finish_reason=None, done_received=False, completion_tokens=None),
                response(9, text="partial", outcome="internal_error", capture_complete=False,
                         finish_reason=None, done_received=False, completion_tokens=None,
                         observed_bytes=3000, limit_exceeded=True),
                response(10, text="", outcome="timeout", capture_complete=False,
                         finish_reason=None, done_received=False, completion_tokens=None),
                response(11, text="inert generated Python")]
        result = self.score(rows, [label(i) for i in range(1, 11)] + [label(11, coding=True)],
                            plan([request() for _ in range(10)] + [request("coding")]))
        hotpot = result["summary"]["hotpotqa"]
        self.assertEqual(hotpot["offered"], 10)
        self.assertEqual(hotpot["scored"], 3)
        self.assertEqual(sum(hotpot["status_counts"].values()), 10)
        self.assertEqual(hotpot["metric_sums"]["em"], 2)
        self.assertAlmostEqual(hotpot["metric_sums"]["f1"], 8 / 3)
        self.assertAlmostEqual(hotpot["metric_sums"]["sp_f1"], 5 / 3)
        self.assertAlmostEqual(hotpot["metric_sums"]["joint_f1"], 1.4)
        self.assertAlmostEqual(hotpot["metrics"]["joint_f1"], .14)
        self.assertEqual(hotpot["metrics"]["em"], .2)
        self.assertEqual(result["summary"]["humanevalplus"]["offered"], 1)
        self.assertIsNone(result["records"][-1]["metrics"])

    def test_length_finished_valid_json_is_truncated_with_zero_quality(self):
        result = self.score([response(finish_reason="length")])
        self.assertEqual(result["records"][0]["status"], "truncated")
        self.assertEqual(result["summary"]["hotpotqa"]["metrics"]["em"], 0)

    def test_unattempted_requests_remain_in_quality_denominator(self):
        for outcome in ("not_started", "client_queue_timeout", "cancelled"):
            result = self.score([response(text="", outcome=outcome, attempted=False,
                finish_reason=None, capture_complete=False, completion_tokens=None, done_received=False)])
            self.assertEqual(result["summary"]["hotpotqa"]["offered"], 1)
            self.assertEqual(result["records"][0]["status"], "transport_failed")

    def test_failed_same_frame_can_observe_text_that_was_never_retained(self):
        result = self.score([response(text="", observed_bytes=19, outcome="protocol_error",
            finish_reason=None, done_received=False, completion_tokens=None, capture_complete=False)])
        self.assertEqual(result["records"][0]["status"], "transport_failed")

    def test_completed_response_must_have_consistent_capture_and_http_facts(self):
        for changes in ({"capture_complete": False}, {"done_received": False},
                        {"attempted": False}, {"completion_tokens": None},
                        {"completion_tokens": True}, {"completion_tokens": 257},
                        {"finish_reason": None}, {"observed_bytes": 8000},
                        {"limit_exceeded": True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.score([response(**changes)])

    def test_record_flags_integers_and_wire_bytes_are_strict(self):
        changes = [{field: 1} for field in ("capture_complete", "attempted", "done_received", "limit_exceeded")]
        changes += [{"retained_bytes": True}, {"retained_bytes": 0}, {"observed_bytes": -1},
                    {"observed_bytes": True}, {"outcome": "passed"},
                    {"finish_reason": "tool_calls"}]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.score([response(**change)])

    def test_response_coverage_order_duplicates_and_unknown_fields_reject(self):
        good = response()
        for outputs in ([], [good, good], [dict(good, request_id="r000002")],
                        [dict(good, private_field="do not retain")]):
            with self.subTest(outputs=outputs), self.assertRaises(ValueError):
                score_application_quality(plan(), [label()], outputs)

    def test_label_coverage_identity_and_workload_reject(self):
        for labels in ([], [label(), label()], [dict(label(), request_id="r000002")],
                       [dict(label(), group_id="wrong")], [dict(label(), record_id="wrong")],
                       [dict(label(), adapter="humanevalplus")]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                validate_quality_inputs(plan(), labels)

    def test_old_freeform_prompt_requires_new_preparation_not_runtime_rewrite(self):
        value = plan()
        value["requests"][0]["messages"][0]["content"] = "Answer freely with citations."
        with self.assertRaisesRegex(ValueError, "unsupported_hotpot_prompt_protocol"):
            validate_quality_inputs(value, [label()])
        with self.assertRaisesRegex(ValueError, "unsupported_application_quality_protocol"):
            validate_quality_inputs(plan(), [label()], protocol="guess_format")

    def test_input_document_ids_titles_sentence_types_and_shape_reject(self):
        base = json.loads(plan()["requests"][0]["messages"][1]["content"])
        variants = []
        for path, replacement in (("id", "d009"), ("title", "Private Beta"),
                                  ("sentences", "text"), ("sentences", [3])):
            data = deepcopy(base)
            data["documents"][0][path] = replacement
            variants.append(data)
        variants += [dict(base, extra="private"), dict(base, documents=[])]
        for data in variants:
            value = plan()
            value["requests"][0]["messages"][1]["content"] = json.dumps(data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                validate_quality_inputs(value, [label()])

    def test_invalid_gold_reference_is_evidence_error_not_a_zero_score(self):
        for fact in (["missing-title", 0], ["Private Alpha", 2], ["Private Alpha", True]):
            with self.subTest(fact=fact), self.assertRaises(ValueError):
                self.score(expected=[label(support=[fact])])

    def test_private_parser_error_has_no_json_key_or_label_echo(self):
        value = plan()
        value["requests"][0]["messages"][1]["content"] = '{"SECRET_PRIVATE_KEY":1,"SECRET_PRIVATE_KEY":2}'
        with self.assertRaises(ValueError) as error:
            validate_quality_inputs(value, [label()])
        self.assertEqual(str(error.exception), "invalid_hotpot_input")
        result = self.score([response(text='{"SECRET_PRIVATE_KEY":1,"SECRET_PRIVATE_KEY":2}')])
        self.assertNotIn("SECRET_PRIVATE_KEY", json.dumps(result))

    def test_code_outputs_and_labels_are_never_executed_or_called_correct(self):
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / "must-not-exist"
            code = f"__import__('pathlib').Path({str(marker)!r}).write_text('executed')"
            target = label(coding=True)
            target["labels"]["canonical_solution"] = code
            target["labels"]["test"] = code
            result = self.score([response(text=code)], [target], plan([request("coding")]))
            self.assertFalse(marker.exists())
            self.assertEqual(result["records"][0]["status"], "not_evaluated")
            self.assertIsNone(result["records"][0]["metrics"])
            self.assertEqual(result["summary"]["hotpotqa"]["offered"], 0)
            self.assertEqual(set(result["summary"]["hotpotqa"]["metrics"].values()), {None})
            self.assertIsNone(result["summary"]["humanevalplus"]["pass_at_1"])
            self.assertFalse(result["summary"]["code_execution_performed"])
            self.assertFalse(result["summary"]["humanevalplus"]["quality_evaluated"])

    def test_scoring_is_repeatable_detached_and_public_result_has_no_private_content(self):
        inputs = (plan(), [label()], [response()])
        before = deepcopy(inputs)
        first = score_application_quality(*inputs)
        second = score_application_quality(*inputs)
        self.assertEqual(inputs, before)
        self.assertEqual(first, second)
        serialized = json.dumps(first)
        for secret in ("private-model", "private-source", "private-tenant", "Private Alpha",
                       "Private question", "amber stone"):
            self.assertNotIn(secret, serialized)
        first["records"][0]["metrics"]["em"] = 0
        self.assertEqual(second["records"][0]["metrics"]["em"], 1)

    def test_preflight_counts_do_not_claim_content_scores(self):
        result = validate_quality_inputs(plan(), [label()])
        self.assertEqual(result, {"protocol": "hotpot_json_v1", "requests": 1,
                                 "hotpotqa_requests": 1, "humanevalplus_requests": 0})


if __name__ == "__main__":
    unittest.main()
