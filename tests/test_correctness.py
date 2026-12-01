import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from specpilot.correctness import check_greedy_text
from specpilot.io import write_json
from specpilot.trace import generate_trace, write_trace


class CorrectnessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.trace = self.root / "greedy.jsonl"
        self.records = generate_trace(count=1)
        write_trace(self.trace, self.records)
        self.identifier = self.records[0]["request_id"]

    def make_run(self, name, texts, *, complete=True, redacted=False):
        run = self.root / name
        run.mkdir()
        write_json(run / "metadata.json", {"model": "fixture", "offered": 1,
                   "trace_sha256": hashlib.sha256(self.trace.read_bytes()).hexdigest()})
        (run / "requests.jsonl").write_text(json.dumps({"request_id": self.identifier,
             "complete": complete, "status": "complete" if complete else "timeout",
             "content_event_count": len(texts), "completion_tokens": 2}) + "\n")
        (run / "content_events.jsonl").write_text("".join(json.dumps({"request_id": self.identifier,
            "event_index": index, "text": text, "content_redacted": redacted}) + "\n"
            for index, text in enumerate(texts)))
        return str(run)

    def test_stream_chunk_boundaries_do_not_change_text_agreement(self):
        reference = self.make_run("reference", ["hello", " world"])
        candidate = self.make_run("candidate", ["he", "llo world"])
        result = check_greedy_text(reference, candidate, str(self.trace))
        self.assertTrue(result["passed"])
        self.assertTrue(result["fixture_workload"])
        self.assertFalse(result["sampling_equivalence_proven"])

    def test_mismatch_and_incomplete_cannot_pass(self):
        reference = self.make_run("reference", ["a"])
        candidate = self.make_run("candidate", ["b"])
        self.assertFalse(check_greedy_text(reference, candidate, str(self.trace))["passed"])
        incomplete = self.make_run("incomplete", ["a"], complete=False)
        result = check_greedy_text(reference, incomplete, str(self.trace))
        self.assertFalse(result["passed"])
        self.assertEqual(result["compared"], 0)

    def test_redaction_cannot_hide_a_mismatch(self):
        reference = self.make_run("reference", ["[REDACTED]"], redacted=True)
        candidate = self.make_run("candidate", ["[REDACTED]"], redacted=True)
        self.assertFalse(check_greedy_text(reference, candidate, str(self.trace))["passed"])

    def test_changed_trace_rejected(self):
        reference = self.make_run("reference", ["a"])
        candidate = self.make_run("candidate", ["a"])
        self.records[0]["prompt"] = "A different prompt"
        write_trace(self.trace, self.records)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            check_greedy_text(reference, candidate, str(self.trace))

    def test_sampling_run_rejected(self):
        self.records[0]["temperature"] = 0.5
        write_trace(self.trace, self.records)
        with self.assertRaisesRegex(ValueError, "temperature"):
            check_greedy_text("unused", "unused", str(self.trace))


if __name__ == "__main__":
    unittest.main()
