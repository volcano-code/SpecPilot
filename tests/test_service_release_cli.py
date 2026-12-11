"""Release inspection stays offline and never substitutes saved success summaries."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ServiceReleaseCLITests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, "-S", "-m", "specpilot", "service", "release", *map(str, args)],
            cwd=ROOT, capture_output=True, text=True, timeout=20,
        )

    def prepare_args(self, receipts):
        return ("prepare", "--comparison-dir", self.root / "comparison",
                "--baseline-config", self.root / "baseline.json",
                "--candidate-config", self.root / "candidate.json",
                "--deployments", receipts,
                "--source-commit", "a" * 40, "--source-tree", "b" * 40,
                "--image-id", "sha256:" + "c" * 64,
                "--output-dir", self.root / "public",
                "--private-dir", self.root / "private")

    def test_help_requires_no_http_engine_or_docker_dependencies(self):
        for action in ("prepare", "validate", "report"):
            with self.subTest(action=action):
                result = self.invoke(action, "--help")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)
        self.assertFalse(list(self.root.iterdir()))

    def test_report_refuses_a_saved_success_without_source_evidence(self):
        run = self.root / "run"
        run.mkdir()
        saved = json.dumps({"passed": True, "outcome": "promoted"})
        (run / "report.json").write_text(saved)
        result = self.invoke("report", "--run-dir", run)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual((run / "report.json").read_text(), saved)
        self.assertEqual([p.name for p in run.iterdir()], ["report.json"])

    def test_duplicate_receipt_keys_fail_before_creating_candidate_directories(self):
        receipts = self.root / "receipts.json"
        private_value = "private-release-input-must-not-be-printed"
        raw = json.dumps({"secret": private_value})[:-1] + ',"secret":"replacement"}'
        receipts.write_text(raw)
        result = self.invoke(*self.prepare_args(receipts))
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertNotIn(private_value, result.stderr)
        self.assertFalse((self.root / "public").exists())
        self.assertFalse((self.root / "private").exists())
        self.assertEqual(receipts.read_text(), raw)

    def test_symlink_receipts_are_not_followed(self):
        source = self.root / "source.json"
        source.write_text("[]")
        receipt = self.root / "receipts.json"
        receipt.symlink_to(source)
        result = self.invoke(*self.prepare_args(receipt))
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertFalse((self.root / "public").exists())
        self.assertFalse((self.root / "private").exists())

    def test_public_manifest_does_not_replace_missing_comparison(self):
        release = self.root / "release"
        release.mkdir()
        (release / "candidate.json").write_text('{"eligible":true,"passed":true}')
        before = (release / "candidate.json").read_bytes()
        result = self.invoke("validate", "--release-dir", release,
                             "--comparison-dir", self.root / "missing-comparison")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual((release / "candidate.json").read_bytes(), before)

    def test_cli_does_not_accept_an_arbitrary_deployment_command(self):
        marker = self.root / "must-not-exist"
        result = self.invoke("run", "--command", f"touch {marker}")
        self.assertEqual(result.returncode, 2)
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
