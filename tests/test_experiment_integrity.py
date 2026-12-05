"""Evidence gates for failures occurring before a complete job snapshot."""

import hashlib
from pathlib import Path
import tempfile
import unittest

from specpilot.cloud import _evidence_index
from specpilot.experiment import _verify_attempt
from specpilot.io import write_json


class ExperimentFailureIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sequence = 0

    def failure(self, *, engine_started=False, measured=False, status="failed"):
        self.sequence += 1
        relative = f"runs/job/attempt-{self.sequence:03d}"
        directory = self.root / relative
        directory.mkdir(parents=True)
        write_json(directory / "result.json", {
            "status": status, "passed": status == "passed",
            "engine_process_started": engine_started,
            "error": "CPU fixture of a failure before the immutable snapshot was completed"})
        if measured:
            write_json(directory / "requests/metadata.json", {"status": "running", "test_fixture": True})
        _evidence_index(directory)
        attempt = {"path": relative, "status": status, "job_sha256": None,
                   "evidence_index_sha256": hashlib.sha256((directory / "evidence_index.json").read_bytes()).hexdigest()}
        return directory, attempt

    def test_unstarted_presnapshot_failure_remains_inspectable_but_cannot_pass(self):
        directory, attempt = self.failure()
        self.assertEqual(_verify_attempt(self.root, attempt), directory)
        with self.assertRaisesRegex(ValueError, "must have passed"):
            _verify_attempt(self.root, attempt, require_passed=True)

    def test_measured_or_started_attempt_requires_complete_job_snapshot(self):
        for options in ({"engine_started": True}, {"measured": True}, {"engine_started": None}, {"status": "passed"}):
            with self.subTest(options=options):
                _, attempt = self.failure(**options)
                with self.assertRaisesRegex(ValueError, "snapshot is missing"):
                    _verify_attempt(self.root, attempt)

    def test_presnapshot_failure_still_enforces_index_integrity(self):
        directory, attempt = self.failure()
        (directory / "result.json").write_text('{"status":"failed","engine_process_started":false}\n')
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            _verify_attempt(self.root, attempt)


if __name__ == "__main__":
    unittest.main()
