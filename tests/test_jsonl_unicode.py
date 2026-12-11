"""Regression for actual GSM8K U+2028 content and atomic dataset publication."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.correctness import check_greedy_text, _rows
from specpilot.dataset import check_dataset, prepare_dataset
from specpilot.io import read_json, write_json
from specpilot.reporting import build_report
from specpilot.trace import generate_trace, write_trace
from tests.test_dataset import fixture_config


class UnicodeJSONLTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_unescaped_unicode_separators_survive_source_prepare_and_check(self):
        config = fixture_config(self.root)
        source = self.root / "source.jsonl"
        rows = [json.loads(line) for line in source.read_text().split("\n") if line]
        text = "Distinct apples\u2028and oranges\u2029plus copper\u0085and birch"
        rows[0]["prompt"] = text
        source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        value = read_json(config)
        value["sources"][0]["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        write_json(config, value)
        output = self.root / "dataset"
        manifest = prepare_dataset(config, output, allow_fixture=True)
        checked = check_dataset(output, allow_fixture=True)
        actual = [row for split in checked["splits"].values() for row in split]
        self.assertEqual(len(actual), 80)
        self.assertIn(text, [row["prompt"] for row in actual])
        self.assertEqual(sum(manifest["counts"].values()), 80)
        self.assertTrue(any("\u2028" in (output / f"{split}.jsonl").read_text() for split in ("train", "val", "test")))

    def test_failed_self_check_never_publishes_successful_bundle(self):
        config = fixture_config(self.root)
        output = self.root / "rejected"
        with patch("specpilot.dataset.check_dataset", side_effect=ValueError("intentional self-check rejection")):
            with self.assertRaisesRegex(ValueError, "self-check rejection"):
                prepare_dataset(config, output, allow_fixture=True)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".rejected-prepare-*")), [])

    def test_dangling_output_symlink_is_refused(self):
        config = fixture_config(self.root)
        output = self.root / "linked"
        target = self.root / "not-created"
        output.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "must not exist"):
            prepare_dataset(config, output, allow_fixture=True)
        self.assertTrue(output.is_symlink())
        self.assertFalse(target.exists())

    def test_unicode_content_preserved_through_greedy_comparison_and_metrics(self):
        trace = self.root / "trace.jsonl"
        records = generate_trace(count=1)
        write_trace(trace, records)
        identifier = records[0]["request_id"]
        content = "数学\u2028第二行\u2029第三段\u0085结束"
        for name in ("reference", "candidate"):
            run = self.root / name
            run.mkdir()
            write_json(run / "metadata.json", {"model": "fixture", "offered": 1, "duration_s": 1,
                       "workload_sources": ["fixture"], "slo": {"ttft_s": 1, "gap_s": .2},
                       "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest()})
            row = {"request_id": identifier, "complete": True, "status": "complete",
                   "content_event_count": 1, "completion_tokens": 4, "token_count_source": "server_usage",
                   "ttft_s": .1, "e2e_s": .2, "max_stream_silence_s": .1, "note": content}
            (run / "requests.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\r\n", encoding="utf-8")
            event = {"request_id": identifier, "event_index": 0, "text": content, "content_redacted": False}
            (run / "content_events.jsonl").write_text(json.dumps(event, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(build_report(run)["complete"], 1)
            self.assertEqual(_rows(run / "content_events.jsonl")[0]["text"], content)
        self.assertTrue(check_greedy_text(str(self.root / "reference"), str(self.root / "candidate"), str(trace))["passed"])

    def test_unicode_separator_between_objects_is_not_a_jsonl_delimiter(self):
        source = self.root / "invalid.jsonl"
        source.write_text('{"id":1}\u2028{"id":2}\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            _rows(source)


if __name__ == "__main__":
    unittest.main()
