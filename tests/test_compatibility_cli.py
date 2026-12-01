"""User-facing compatibility exits and portable installed CLI contracts."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from specpilot.cli import main


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "configs/phase1_compatibility_manifest.json"
MTP = ROOT / "configs/phase1_mtp_manifest.json"


class CompatibilityCLITests(unittest.TestCase):
    def invoke(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(["compatibility", *args])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_candidate_profiles_are_valid_without_claiming_gpu_execution(self):
        digests = set()
        for profile in (TARGET, MTP):
            with self.subTest(profile=profile.name):
                code, output, error = self.invoke("validate", "--manifest", str(profile))
                self.assertEqual(code, 0, error)
                result = json.loads(output)
                self.assertEqual(result["status"], "manifest_valid")
                self.assertTrue(result["configuration_valid"])
                self.assertIsNone(result["metadata_matches"])
                for field in ("gpu_validated", "source_integrity_verified", "performance_claims_allowed"):
                    self.assertFalse(result[field])
                digests.add(result["manifest_sha256"])
        self.assertEqual(len(digests), 2)

    def test_report_written_is_the_same_report_printed(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "nested" / "report.json"
            code, output, error = self.invoke("validate", "--manifest", str(TARGET),
                                               "--output", str(destination))
            self.assertEqual(code, 0, error)
            self.assertEqual(json.loads(destination.read_text()), json.loads(output))

    def test_output_cannot_destroy_input_even_through_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_bytes(TARGET.read_bytes())
            alias = Path(directory) / "alias.json"
            alias.symlink_to(manifest)
            for output in (manifest, alias):
                code, stdout, error = self.invoke("validate", "--manifest", str(manifest),
                                                  "--output", str(output))
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertIn("must not overwrite", error)
                self.assertEqual(manifest.read_bytes(), TARGET.read_bytes())

    def test_invalid_profile_is_actionable_and_writes_no_success_report(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            report = Path(directory) / "report.json"
            value = json.loads(TARGET.read_text())
            value["model"]["revision"] = "main"
            manifest.write_text(json.dumps(value))
            code, output, error = self.invoke("validate", "--manifest", str(manifest),
                                               "--output", str(report))
            self.assertEqual(code, 2)
            self.assertEqual(output, "")
            self.assertIn("immutable", error)
            self.assertNotIn("Traceback", error)
            self.assertFalse(report.exists())

    def test_missing_manifest_is_operational_error(self):
        code, output, error = self.invoke("inspect", "--manifest", "/no/such/specpilot-profile.json")
        self.assertEqual(code, 2)
        self.assertEqual(output, "")
        self.assertNotIn("Traceback", error)

    def test_inspect_without_site_packages_is_a_blocked_report_not_import_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(ROOT)
            result = subprocess.run(
                [sys.executable, "-S", "-m", "specpilot", "compatibility", "inspect",
                 "--manifest", str(TARGET)], cwd=directory, env=environment,
                capture_output=True, text=True, timeout=20, check=False)
            self.assertEqual(result.returncode, 1, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["status"], "blocked")
            self.assertFalse(report["metadata_matches"])
            self.assertFalse(report["gpu_validated"])
            self.assertIn("runtime_snapshot", report)
            checks = {row["id"]: row for row in report["checks"]}
            self.assertEqual(checks["package:sglang"]["status"], "missing")
            self.assertEqual(checks["engine_revision"]["status"], "missing")
            self.assertEqual(checks["gpu_execution"]["status"], "pending")


if __name__ == "__main__":
    unittest.main()
