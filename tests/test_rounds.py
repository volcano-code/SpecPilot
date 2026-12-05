import json
import tempfile
import unittest
from pathlib import Path

from specpilot.rounds import (
    load_rounds, strict_json_loads, validate_round, validate_split_leakage, write_rounds,
)


def row(**changes):
    value = {
        "schema_version": 1, "run_id": "run-1", "request_group_id": "group-1",
        "split": "train", "prompt_ids": ["prompt-1"], "batch_size": 1,
        "padded_batch_size": 2, "context_mean": 512.0, "context_max": 512.0,
        "recent_accept": None, "step": 3, "round_ms": 10.0,
        "committed_tokens": 3, "source": "engine", "complete_round": True,
    }
    value.update(changes)
    return value


class RoundTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "rounds.jsonl"

    def test_round_trip_preserves_unknown_history_and_source(self):
        write_rounds(self.path, [row(), row(step=1, recent_accept=0.0)])
        loaded = load_rounds(self.path)
        self.assertIsNone(loaded[0].recent_accept)
        self.assertEqual(loaded[1].recent_accept, 0.0)
        self.assertEqual(loaded[0].source, "engine")
        self.assertEqual(loaded[0].prompt_ids, ("prompt-1",))
        self.assertEqual(loaded[0].to_dict()["prompt_ids"], ["prompt-1"])

    def test_fixture_requires_explicit_opt_in(self):
        write_rounds(self.path, [row(source="fixture")])
        with self.assertRaisesRegex(ValueError, "allow_fixture=True"):
            load_rounds(self.path)
        self.assertEqual(load_rounds(self.path, allow_fixture=True)[0].source, "fixture")

    def test_required_fields_are_never_imputed(self):
        for field in ("recent_accept", "source", "complete_round", "request_group_id", "split", "step"):
            with self.subTest(field=field):
                invalid = row()
                del invalid[field]
                with self.assertRaisesRegex(ValueError, "missing"):
                    validate_round(invalid)
        with self.assertRaisesRegex(ValueError, "unknown"):
            validate_round(row(counterfactual_round_ms={"5": 7.0}))

    def test_numeric_and_structural_validation(self):
        invalid_changes = [
            {"schema_version": 2}, {"schema_version": True}, {"batch_size": True},
            {"batch_size": 0}, {"padded_batch_size": 0}, {"context_max": 511.0},
            {"context_mean": float("nan")}, {"recent_accept": float("inf")},
            {"recent_accept": -1}, {"round_ms": 0}, {"round_ms": -2.0},
            {"round_ms": "10.0"}, {"committed_tokens": 0}, {"committed_tokens": 1.5},
            {"accepted_draft_tokens": 4}, {"accepted_draft_tokens": -1},
            {"prompt_ids": []}, {"prompt_ids": "prompt-1"}, {"prompt_ids": [""]},
            {"step": 0}, {"step": True}, {"split": "validation"},
            {"source": "estimated"}, {"complete_round": 1}, {"run_id": " "},
        ]
        for changes in invalid_changes:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    validate_round(row(**changes))

    def test_incomplete_round_can_commit_zero_but_has_positive_elapsed_time(self):
        record = validate_round(row(complete_round=False, committed_tokens=0, accepted_draft_tokens=0))
        self.assertFalse(record.complete_round)
        self.assertEqual(record.committed_tokens, 0)
        with self.assertRaises(ValueError):
            validate_round(row(complete_round=False, committed_tokens=0, round_ms=0))

    def test_identical_prompts_in_distinct_active_requests_are_valid(self):
        record = validate_round(row(batch_size=2, padded_batch_size=2,
                                    prompt_ids=["same", "same"]))
        self.assertEqual(record.prompt_ids, ("same", "same"))

    def test_strict_json_rejects_duplicate_keys_and_nonfinite_numbers(self):
        for text in ('{"x": 1, "x": 2}', '{"x": NaN}', '{"x": Infinity}'):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    strict_json_loads(text)
        bad = json.dumps(row()).replace('"round_ms": 10.0', '"round_ms": 1e400')
        self.path.write_text(bad, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "rounds.jsonl:1"):
            load_rounds(self.path)

    def test_prompt_leakage_is_global_even_across_runs_and_groups(self):
        train = row()
        validation = row(run_id="run-2", request_group_id="group-val", split="val")
        with self.assertRaisesRegex(ValueError, "split leakage: prompt_id"):
            validate_split_leakage([train, validation])

    def test_request_group_leakage_is_rejected_even_with_distinct_prompts(self):
        validation = row(split="test", prompt_ids=["different-prompt"])
        with self.assertRaisesRegex(ValueError, "split leakage: request_group_id"):
            validate_split_leakage([row(), validation])

    def test_same_split_repeated_rounds_are_permitted(self):
        validate_split_leakage([row(), row(run_id="another-run", step=5)])

    def test_validation_fails_before_overwriting_existing_data(self):
        self.path.write_text("keep existing data", encoding="utf-8")
        with self.assertRaises(ValueError):
            write_rounds(self.path, [row(), row(round_ms=0)])
        self.assertEqual(self.path.read_text(encoding="utf-8"), "keep existing data")

    def test_empty_file_has_no_training_records(self):
        self.path.write_text("\n  \n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no records"):
            load_rounds(self.path)


if __name__ == "__main__":
    unittest.main()
