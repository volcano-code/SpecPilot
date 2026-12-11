"""Public replay CLI and immutable-input/new-output boundaries."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from specpilot.observability import RequestJournal


ROOT = Path(__file__).resolve().parents[1]


class ObservabilityCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="specpilot-observe-cli-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / "observations"

    def fixture(self, *, finished=True, completed=True):
        journal = RequestJournal(self.run, run_id="cli-fixture-run", producer="fixture")
        request_id, attempt_id = "request-1", "attempt-1"
        journal.emit("request_registered", request_id, planned_ns=None,
                     completion_rule="content_finish_done")
        journal.emit("attempt_started", request_id, attempt_id=attempt_id, attempt_index=1)
        journal.emit("response_headers", request_id, attempt_id=attempt_id, http_status=200)
        journal.emit("content_observed", request_id, attempt_id=attempt_id, content_index=1, content_bytes=2)
        if finished:
            journal.emit("finish_observed", request_id, attempt_id=attempt_id, finish_reason="stop")
            journal.emit("done_observed", request_id, attempt_id=attempt_id)
            journal.emit("attempt_finished", request_id, attempt_id=attempt_id, outcome="completed")
            journal.emit("request_finished", request_id, outcome="completed")
        journal.close(completed=completed)

    def invoke(self, *arguments, run_dir=None):
        return subprocess.run(
            [sys.executable, "-m", "specpilot", "observe", "replay", "--run-dir",
             str(run_dir or self.run), *map(str, arguments)],
            cwd=ROOT, capture_output=True, text=True, timeout=15, check=False)

    def snapshot(self):
        return {path.relative_to(self.run).as_posix(): path.read_bytes()
                for path in self.run.rglob("*") if path.is_file()}

    def test_successful_replay_is_read_only(self):
        self.fixture()
        before = self.snapshot()
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["passed"])
        self.assertTrue(report["valid"])
        self.assertTrue(report["capture_complete"])
        self.assertEqual(report["counts"]["requests_completed"], 1)
        self.assertEqual(report["counts"]["attempts_completed"], 1)
        self.assertEqual(report["counts"]["content_events"], 1)
        self.assertEqual(before, self.snapshot())

    def test_new_output_matches_stdout_without_changing_inputs(self):
        self.fixture()
        before = self.snapshot()
        output = self.root / "new-reports" / "replayed.json"
        result = self.invoke("--output", output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), json.loads(output.read_text()))
        self.assertEqual(before, self.snapshot())

    def test_incomplete_request_capture_has_nonzero_exit(self):
        self.fixture(finished=False, completed=False)
        before = self.snapshot()
        result = self.invoke()
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["valid"])
        self.assertFalse(report["passed"])
        self.assertFalse(report["capture_complete"])
        self.assertEqual(report["counts"]["requests_incomplete"], 1)
        self.assertEqual(before, self.snapshot())

    def test_uncompleted_capture_cannot_pass_with_finished_requests(self):
        self.fixture(completed=False)
        result = self.invoke()
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report["capture_complete"])
        self.assertFalse(report["passed"])

    def test_tampered_closed_events_return_failed_report(self):
        self.fixture()
        events = self.run / "events.jsonl"
        events.write_bytes(events.read_bytes() + b"{}\n")
        before = self.snapshot()
        output = self.root / "tampering-report.json"
        result = self.invoke("--output", output)
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report["valid"])
        self.assertFalse(report["passed"])
        self.assertTrue(report["blockers"])
        self.assertEqual(report, json.loads(output.read_text()))
        self.assertEqual(before, self.snapshot())

    def test_truncated_events_return_failed_report(self):
        self.fixture()
        events = self.run / "events.jsonl"
        events.write_bytes(events.read_bytes()[:-7])
        before = self.snapshot()
        result = self.invoke()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse(json.loads(result.stdout)["passed"])
        self.assertEqual(before, self.snapshot())

    def test_invalid_journal_is_reported_without_rewriting_it(self):
        self.run.mkdir()
        (self.run / "journal.json").write_text("{not-json\n")
        (self.run / "events.jsonl").write_text("")
        before = self.snapshot()
        result = self.invoke()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse(json.loads(result.stdout)["valid"])
        self.assertEqual(before, self.snapshot())

    def test_missing_input_does_not_create_a_capture(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse(json.loads(result.stdout)["passed"])
        self.assertFalse(self.run.exists())

    def test_output_inside_input_is_rejected(self):
        self.fixture()
        before = self.snapshot()
        for name in ("new-report.json", "journal.json", "events.jsonl"):
            with self.subTest(name=name):
                result = self.invoke("--output", self.run / name)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertEqual(before, self.snapshot())

    def test_output_symlinks_cannot_overwrite_or_extend_inputs(self):
        self.fixture()
        before = self.snapshot()
        for name in ("journal.json", "events.jsonl", "not-created.json"):
            with self.subTest(name=name):
                output = self.root / (name + ".link")
                output.symlink_to(self.run / name)
                result = self.invoke("--output", output)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertTrue(output.is_symlink())
                self.assertEqual(before, self.snapshot())

    def test_output_parent_symlink_into_input_is_rejected(self):
        self.fixture()
        before = self.snapshot()
        alias = self.root / "input-alias"
        alias.symlink_to(self.run, target_is_directory=True)
        result = self.invoke("--output", alias / "not-created.json")
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertEqual(before, self.snapshot())

    def test_input_hardlinks_cannot_be_used_as_output(self):
        self.fixture()
        before = self.snapshot()
        for name in ("journal.json", "events.jsonl"):
            with self.subTest(name=name):
                alias = self.root / (name + ".hardlink")
                os.link(self.run / name, alias)
                original = alias.read_bytes()
                result = self.invoke("--output", alias)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertEqual(original, alias.read_bytes())
                self.assertEqual(before, self.snapshot())

    def test_existing_output_is_never_replaced(self):
        self.fixture()
        output = self.root / "existing.json"
        output.write_bytes(b"keep this report\n")
        result = self.invoke("--output", output)
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertEqual(output.read_bytes(), b"keep this report\n")

    def test_invalid_timeout_returns_argument_error_without_output(self):
        self.fixture()
        before = self.snapshot()
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(timeout=value):
                output = self.root / ("invalid-timeout-" + value + ".json")
                result = self.invoke("--timeout", value, "--output", output)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertTrue(result.stderr)
                self.assertFalse(output.exists())
                self.assertEqual(before, self.snapshot())

    def test_output_io_error_returns_operational_exit(self):
        self.fixture()
        before = self.snapshot()
        parent = self.root / "not-a-directory"
        parent.write_text("unchanged")
        result = self.invoke("--output", parent / "report.json")
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertEqual(parent.read_text(), "unchanged")
        self.assertEqual(before, self.snapshot())


if __name__ == "__main__":
    unittest.main()
