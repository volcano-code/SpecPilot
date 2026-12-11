"""Offline source contracts; fixtures are original small schema examples.

These tests parse evaluation code as inert text. They neither execute candidate
code nor certify any model or benchmark score.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.application_sources import (
    assign_source_groups, read_application_sources, validate_source_specs,
)


def human(identifier="HumanEval/0", prompt="def increment(x):\n    \"\"\"Add one.\"\"\"\n"):
    return {"task_id": identifier, "prompt": prompt,
            "canonical_solution": "    return x + 1\n", "entry_point": "increment",
            "test": "def check(candidate):\n    assert candidate(2) == 3\n"}


def hotpot(identifier="q1", question="Which city contains the library?", title="Library",
           sentences=None):
    return {"_id": identifier, "question": question,
            "context": [[title, sentences if sentences is not None else ["The library is in Delta."]]],
            "answer": "Delta", "supporting_facts": [[title, 0]], "type": "bridge", "level": "hard"}


class _SourceTestCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def source(self, rows=None, *, adapter="humanevalplus", identifier="fixture", raw=None,
               origin="fixture"):
        if raw is None:
            if rows is None:
                rows = [human()] if adapter == "humanevalplus" else [hotpot()]
            text = ("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
                    if adapter == "humanevalplus" else json.dumps(rows, ensure_ascii=False))
            raw = text.encode("utf-8")
        name = identifier + (".jsonl" if adapter == "humanevalplus" else ".json")
        (self.root / name).write_bytes(raw)
        return {"id": identifier, "adapter": adapter, "path": name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "source_url": "https://example.org/datasets/" + name,
                "revision": None, "license": "Apache-2.0" if adapter == "humanevalplus" else "CC-BY-SA-4.0",
                "sha256_origin": origin}

    def read(self, *sources):
        return read_application_sources(list(sources), self.root, allow_fixture=True)


class ApplicationSourceTests(_SourceTestCase):
    def test_published_hf_five_columns_preserve_input_and_isolate_all_labels(self):
        value = human()
        value["test"] = "raise SystemExit('must remain inert')\n"
        value["prompt"] += "\n# \u2028 Unicode separator stays inside this single JSONL row.\n"
        source = self.source([value])
        records, receipts = self.read(source)
        self.assertEqual(len(records), 1)
        row = records[0]
        self.assertEqual(row["input"], {"prompt": value["prompt"]})
        self.assertEqual(row["labels"], {key: value[key] for key in ("canonical_solution", "entry_point", "test")})
        self.assertEqual(row["record_id"], "fixture:HumanEval/0")
        self.assertEqual(row["original_id"], "HumanEval/0")
        self.assertEqual(row["workload"], "coding")
        self.assertNotIn("path", receipts[0])
        self.assertEqual(receipts[0]["sha256"], source["sha256"])
        self.assertEqual(receipts[0]["record_count"], 1)
        self.assertEqual(receipts[0]["bytes"], (self.root / source["path"]).stat().st_size)

    def test_native_evalplus_fields_are_kept_verbatim_without_execution(self):
        value = human()
        del value["test"]
        value.update(contract="", base_input=[[1], [2]], plus_input=[[5], [8]], atol=0.0)
        records, _ = self.read(self.source([value]))
        self.assertEqual(records[0]["labels"], {key: value[key] for key in value if key not in {"task_id", "prompt"}})
        self.assertEqual(set(records[0]["input"]), {"prompt"})

    def test_hotpot_preserves_every_context_and_never_chooses_supporting_documents(self):
        value = hotpot()
        value["context"].append(["Distractor", ["This unrelated original sentence must also remain."]])
        source = self.source([value], adapter="hotpotqa")
        records, _ = self.read(source)
        row = records[0]
        self.assertEqual(row["input"], {"question": value["question"], "context": value["context"]})
        self.assertEqual(row["labels"], {"answer": "Delta", "supporting_facts": [["Library", 0]]})
        self.assertEqual(row["metadata"], {"type": "bridge", "level": "hard"})
        self.assertEqual(row["workload"], "rag")
        self.assertEqual(len(row["group_keys"]), 5)
        self.assertEqual(row["group_keys"], sorted(set(row["group_keys"])))
        self.assertNotIn("answer", row["input"])

    def test_label_and_metadata_changes_leave_input_and_groups_unchanged(self):
        first = hotpot()
        first["context"].append(["Distractor", ["Another city is Beta."]])
        source = self.source([first], adapter="hotpotqa")
        left, _ = self.read(source)
        changed = deepcopy(first)
        changed.update(answer="Beta", supporting_facts=[["Distractor", 0]], type="comparison", level="easy")
        right, _ = self.read(self.source([changed], adapter="hotpotqa"))
        self.assertEqual(left[0]["input"], right[0]["input"])
        self.assertEqual(left[0]["group_keys"], right[0]["group_keys"])
        a, _ = assign_source_groups(left, seed=42, tune_percent=50)
        b, _ = assign_source_groups(right, seed=42, tune_percent=50)
        self.assertEqual((a[0]["group_id"], a[0]["split"]), (b[0]["group_id"], b[0]["split"]))

    def test_fixture_requires_explicit_boolean_opt_in(self):
        source = self.source()
        with self.assertRaisesRegex(ValueError, "explicit_opt_in"):
            read_application_sources([source], self.root)
        for invalid in (1, None, "true"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_source_specs([source], allow_fixture=invalid)
        self.assertEqual(validate_source_specs([source], allow_fixture=True), [source])

    def test_specs_are_strict_and_validation_does_not_read_files(self):
        source = self.source(origin="local")
        (self.root / source["path"]).unlink()
        detached = validate_source_specs([source])
        detached[0]["license"] = "changed"
        self.assertEqual(source["license"], "Apache-2.0")
        cases = [("id", "bad/id"), ("adapter", "python"), ("sha256", "0" * 63),
                 ("sha256", "F" * 64), ("revision", "main"), ("revision", "0" * 39),
                 ("path", "\x00secret"), ("license", "line\nbreak"),
                 ("sha256_origin", "verified"), ("source_url", "http://example.org/x"),
                 ("source_url", "https://user:password@example.org/x"),
                 ("source_url", "https://example.org:99999/x"),
                 ("source_url", "https://example.org/x#fragment"),
                 ("source_url", "https://example.org/line\nbreak")]
        for field, invalid in cases:
            candidate = {**source, field: invalid}
            with self.subTest(field=field, invalid=repr(invalid)), self.assertRaises(ValueError):
                validate_source_specs([candidate])
        for candidate in ({key: value for key, value in source.items() if key != "license"},
                          {**source, "extra": "not accepted"}):
            with self.assertRaises(ValueError):
                validate_source_specs([candidate])
        validate_source_specs([{**source, "revision": "a" * 40, "sha256_origin": "upstream"}])

    def test_source_count_and_duplicate_source_ids_fail(self):
        source = self.source()
        for values in ([], [source, source], [source] * 9, {"source": source}):
            with self.subTest(count=len(values)), self.assertRaises(ValueError):
                read_application_sources(values, self.root, allow_fixture=True)

    def test_digest_mismatch_and_nonregular_files_are_rejected(self):
        source = self.source()
        with self.assertRaisesRegex(ValueError, "sha256_mismatch"):
            self.read({**source, "sha256": "0" * 64})
        directory = self.root / "directory"
        directory.mkdir()
        with self.assertRaises(ValueError):
            self.read({**source, "path": "directory"})
        link = self.root / "link.jsonl"
        link.symlink_to(source["path"])
        with self.assertRaises(ValueError):
            self.read({**source, "path": "link.jsonl"})

    def test_change_during_adaptation_is_rejected(self):
        import specpilot.application_sources as module
        source = self.source()
        original = module._loads

        def changing_parse(text):
            value = original(text)
            with (self.root / source["path"]).open("ab") as stream:
                stream.write(b" ")
            return value

        with patch.object(module, "_loads", side_effect=changing_parse):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.read(source)

    def test_duplicate_ids_are_rejected_within_source_but_preserved_across_sources(self):
        with self.assertRaisesRegex(ValueError, "duplicate_source_record_id"):
            self.read(self.source([human(), human()]))
        one, two = self.source(identifier="one"), self.source(identifier="two")
        records, _ = self.read(one, two)
        self.assertEqual([record["record_id"] for record in records], ["one:HumanEval/0", "two:HumanEval/0"])
        grouped, summary = assign_source_groups(records, seed=7, tune_percent=50)
        self.assertEqual(summary["groups"], 1)
        self.assertEqual(grouped[0]["group_id"], grouped[1]["group_id"])

    def test_jsonl_uses_lf_and_accepts_crlf_without_splitting_unicode_separators(self):
        values = [human(prompt="def f():\n    # alpha\u2028beta\u2029gamma\n")]
        line = json.dumps(values[0], ensure_ascii=False)
        for suffix in ("", "\n", "\r\n"):
            source = self.source(raw=(line + suffix).encode("utf-8"))
            records, _ = self.read(source)
            self.assertEqual(records[0]["input"]["prompt"], values[0]["prompt"])
        for payload in ("", line + "\n\n", line + "\r" + line, line + "\u2028" + line):
            with self.subTest(payload=payload[-20:]), self.assertRaises(ValueError):
                self.read(self.source(raw=payload.encode("utf-8")))

    def test_duplicate_keys_nonfinite_invalid_unicode_and_deep_json_fail_without_echo(self):
        payloads = [b'{"task_id":"secret", "task_id":"duplicate"}',
                    b'{"private_secret_marker":NaN}', b'{"private_secret_marker":Infinity}',
                    b'{"private_secret_marker":1e999}',
                    b'{"private_secret_marker":"\\ud800"}',
                    b'{"private_secret_marker":"\xff"}',
                    b'{"private_secret_marker":{"x":1,"x":2}}',
                    b"[" * 100 + b"0" + b"]" * 100]
        for payload in payloads:
            with self.subTest(payload=repr(payload[:50])):
                with self.assertRaises(ValueError) as error:
                    self.read(self.source(raw=payload))
                self.assertNotIn("private_secret_marker", str(error.exception))

    def test_humaneval_schema_requires_a_complete_known_label_format(self):
        malformed = []
        for field in ("prompt", "canonical_solution", "entry_point", "task_id", "test"):
            value = human()
            del value[field]
            malformed.append(value)
        malformed.extend([{**human(), "unknown": 1}, {**human(), "contract": ""},
                          {**human(), "prompt": ""}, {**human(), "entry_point": 7},
                          {**human(), "test": []}])
        for value in malformed:
            with self.subTest(keys=list(value)), self.assertRaises(ValueError):
                self.read(self.source([value]))
        native = {**human(), "contract": "", "base_input": [], "plus_input": [], "atol": 0}
        for field, bad in (("base_input", "[]"), ("plus_input", {}), ("atol", True), ("atol", -1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.read(self.source([{**native, field: bad}]))

    def test_hotpot_supporting_fact_references_and_schema_are_checked(self):
        variants = []
        for facts in ([["missing", 0]], [["Library", -1]], [["Library", 1]],
                      [["Library", True]], [["Library"]], {"Library": 0}):
            variants.append({**hotpot(), "supporting_facts": facts})
        for field, value in (("context", []), ("context", [["Library", "sentence"]]),
                             ("context", [["Library", ["x"]], ["Library", ["y"]]]),
                             ("context", [["Library", [1]]]), ("type", "unknown"),
                             ("level", "very-hard"), ("answer", []), ("unknown", "hidden")):
            variants.append({**hotpot(), field: value})
        missing = hotpot()
        del missing["answer"]
        variants.append(missing)
        for value in variants:
            with self.subTest(value=repr(value)[:80]), self.assertRaises(ValueError):
                self.read(self.source([value], adapter="hotpotqa"))
        with self.assertRaises(ValueError):
            self.read(self.source(adapter="hotpotqa", raw=b"{}"))

    def test_byte_and_record_budgets_apply_before_selection(self):
        first, second = self.source(identifier="first"), self.source(identifier="second")
        size = (self.root / first["path"]).stat().st_size
        with patch("specpilot.application_sources.MAX_SOURCE_BYTES", size - 1):
            with self.assertRaises(ValueError):
                self.read(first)
        with patch("specpilot.application_sources.MAX_TOTAL_SOURCE_BYTES", size * 2 - 1):
            with self.assertRaises(ValueError):
                self.read(first, second)
        with patch("specpilot.application_sources.MAX_SOURCE_RECORDS", 1):
            with self.assertRaisesRegex(ValueError, "record_count_limit"):
                self.read(first, second)
        larger = self.source([hotpot("q1"), hotpot("q2")], adapter="hotpotqa")
        with patch("specpilot.application_sources.MAX_SOURCE_RECORDS", 1):
            with self.assertRaisesRegex(ValueError, "record_count_limit"):
                self.read(larger)

    def test_absolute_path_is_supported_without_leaking_it_in_receipt(self):
        source = self.source()
        source["path"] = str(self.root / source["path"])
        records, receipts = self.read(source)
        self.assertEqual(len(records), 1)
        self.assertNotIn(str(self.root), json.dumps(receipts))

    def test_maximum_alias_and_original_id_remain_groupable(self):
        source = self.source([human("x" * 256)], identifier="s" * 64)
        records, _ = self.read(source)
        grouped, _ = assign_source_groups(records, seed=1, tune_percent=50)
        self.assertEqual(len(grouped[0]["record_id"]), 321)


class SourceGroupingTests(_SourceTestCase):
    def test_empty_context_bodies_are_not_silently_removed_from_grouping(self):
        left = hotpot("left", "Left question", "Left title", [])
        right = hotpot("right", "Right question", "Right title", [])
        left["supporting_facts"] = right["supporting_facts"] = []
        records, _ = self.read(self.source([left, right], adapter="hotpotqa"))
        grouped, summary = assign_source_groups(records, seed=7, tune_percent=50)
        self.assertEqual(summary["groups"], 1)
        self.assertEqual(grouped[0]["group_id"], grouped[1]["group_id"])

    def test_all_shared_documents_connect_transitively_before_split(self):
        a = hotpot("a", "Question A", "Document A", ["Body A"])
        a["context"].append(["Shared distractor", ["Shared body"]])
        b = hotpot("b", "Question B", "Shared distractor", ["Edited text"])
        b["context"].append(["Document C", ["Body C"]])
        c = hotpot("c", "Question C", "Different title", ["Body C"])
        records, _ = self.read(self.source([a, b, c], adapter="hotpotqa"))
        grouped, summary = assign_source_groups(records, seed=123, tune_percent=50)
        self.assertEqual(summary["groups"], 1)
        self.assertEqual(summary["largest_group_records"], 3)
        self.assertEqual(len({row["group_id"] for row in grouped}), 1)
        self.assertEqual(len({row["split"] for row in grouped}), 1)

    def test_normalized_input_duplicates_join_across_sources_and_keep_original_text(self):
        a = human("HumanEval/0", "ＦＵＮＣＴＩＯＮ  Alpha\n")
        b = human("HumanEval/1", "function\talpha")
        first, second = self.source([a], identifier="first"), self.source([b], identifier="second")
        records, _ = self.read(first, second)
        self.assertEqual(records[0]["input"]["prompt"], a["prompt"])
        grouped, summary = assign_source_groups(records, seed=1, tune_percent=25)
        self.assertEqual(summary["groups"], 1)
        self.assertEqual(grouped[0]["group_keys"], grouped[1]["group_keys"])

    def test_multi_source_order_and_record_order_do_not_change_group_or_split(self):
        one = self.source([human("HumanEval/2", "input two"), human("HumanEval/1", "input one")], identifier="one")
        two = self.source([human("HumanEval/3", "input three")], identifier="two")
        forward, receipts = self.read(one, two)
        backward, backward_receipts = self.read(two, one)
        self.assertEqual(receipts, backward_receipts)
        self.assertEqual(forward, backward)
        grouped, summary = assign_source_groups(forward, seed=830, tune_percent=37)
        reordered, reordered_summary = assign_source_groups(list(reversed(backward)), seed=830, tune_percent=37)
        self.assertEqual((grouped, summary), (reordered, reordered_summary))
        self.assertEqual([row["record_id"] for row in grouped], sorted(row["record_id"] for row in forward))

    def test_summary_reports_large_components_without_rebalancing(self):
        values = [hotpot(str(index), f"Question {index}", "Shared", ["same body"]) for index in range(30)]
        records, _ = self.read(self.source(values, adapter="hotpotqa"))
        grouped, summary = assign_source_groups(records, seed=7, tune_percent=50)
        self.assertEqual(summary["groups"], 1)
        self.assertEqual(summary["largest_group_records"], 30)
        self.assertIn(summary["tune_records"], (0, 30))
        self.assertEqual(summary["tune_records"] + summary["evaluation_records"], 30)
        self.assertEqual(len({row["split"] for row in grouped}), 1)
        self.assertTrue(all(type(value) is int or key in {"rule", "split_rule"} for key, value in summary.items()))

    def test_grouping_supports_private_audit_rows_without_input_or_labels(self):
        records, _ = self.read(self.source())
        audit = [{"record_id": row["record_id"], "group_keys": row["group_keys"]} for row in records]
        grouped, summary = assign_source_groups(audit, seed=7, tune_percent=50)
        full, full_summary = assign_source_groups(records, seed=7, tune_percent=50)
        self.assertEqual(summary, full_summary)
        self.assertEqual(grouped[0]["group_id"], full[0]["group_id"])
        self.assertEqual(grouped[0]["split"], full[0]["split"])
        self.assertNotIn("group_id", audit[0])
        grouped[0]["group_keys"].append("0" * 64)
        self.assertEqual(len(audit[0]["group_keys"]), 1)

    def test_integer_threshold_extremes_and_input_validation(self):
        records, _ = self.read(self.source())
        for percent, expected in ((0, "evaluation"), (100, "tune")):
            grouped, _ = assign_source_groups(records, seed=0, tune_percent=percent)
            self.assertEqual(grouped[0]["split"], expected)
        for seed, percent in ((True, 50), (-1, 50), (2 ** 63, 50), (1, True), (1, -1), (1, 101)):
            with self.subTest(seed=seed, percent=percent), self.assertRaises(ValueError):
                assign_source_groups(records, seed=seed, tune_percent=percent)
        for invalid in ([records[0], records[0]], [{"record_id": "id", "group_keys": []}],
                        [{"record_id": "id", "group_keys": ["not-hash"]}],
                        [{"record_id": "id", "group_keys": ["0" * 64, "0" * 64]}],
                        [{"record_id": "id", "group_keys": ["f" * 64, "0" * 64]}]):
            with self.assertRaises(ValueError):
                assign_source_groups(invalid, seed=7, tune_percent=50)
        empty, summary = assign_source_groups([], seed=7, tune_percent=50)
        self.assertEqual(empty, [])
        self.assertEqual(summary["groups"], 0)


if __name__ == "__main__":
    unittest.main()
