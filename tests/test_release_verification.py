"""Portable release verification with changed bytes and hostile path entries."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.verify_release import verify_release


PROJECT = Path(__file__).resolve().parents[1]


class ReleaseVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "release"
        self.root.mkdir()
        (self.root / "src").mkdir()
        self.file = self.root / "src" / "sample.py"
        self.file.write_bytes(b"example source\n")
        self.manifest = {"schema_version": 1, "project": "SpecPilot", "version": "test-release",
                         "manifest_self_hash_excluded": True, "files": [{
                             "path": "src/sample.py", "bytes": self.file.stat().st_size,
                             "sha256": hashlib.sha256(self.file.read_bytes()).hexdigest()}]}
        self.save()

    def save(self):
        (self.root / "release_manifest.json").write_text(json.dumps(self.manifest))

    def test_valid_release_is_integrity_only_and_needs_no_package(self):
        result = verify_release(self.root, strict=True)
        self.assertTrue(result["passed"])
        self.assertEqual(result["verified_files"], 1)
        self.assertFalse(result["publisher_authenticated"])
        self.assertFalse(result["tests_reexecuted"])
        self.assertFalse(result["gpu_execution_verified"])

    def test_same_size_corruption_is_not_hidden_by_size_match(self):
        self.file.write_bytes(b"Example source\n")
        result = verify_release(self.root)
        self.assertFalse(result["passed"])
        self.assertEqual(result["errors"], [{"path": "src/sample.py", "reason": "content_mismatch"}])

    def test_missing_and_size_mismatch_are_reported_without_crash(self):
        self.file.write_bytes(b"short")
        self.assertEqual(verify_release(self.root)["errors"][0]["reason"], "size_mismatch")
        self.file.unlink()
        result = verify_release(self.root)
        self.assertFalse(result["passed"])
        self.assertEqual(result["errors"][0]["error_type"], "FileNotFoundError")

    def test_unsafe_and_noncanonical_paths_are_rejected_before_file_reads(self):
        for name in ("../outside", "/etc/passwd", "src/../sample.py", "src//sample.py",
                     "src/./sample.py", "src/", "C:/file", "src\\sample.py", "src/\x00x",
                     "release_manifest.json"):
            with self.subTest(name=name):
                self.manifest["files"][0]["path"] = name
                self.save()
                with self.assertRaises(ValueError):
                    verify_release(self.root)

    def test_symlink_file_and_symlink_parent_are_rejected_even_with_matching_bytes(self):
        original = self.root / "original.py"
        self.file.rename(original)
        self.file.symlink_to(original)
        self.assertFalse(verify_release(self.root)["passed"])
        self.file.unlink()
        (self.root / "src").rmdir()
        actual = self.root / "actual"
        actual.mkdir()
        original.rename(actual / "sample.py")
        (self.root / "src").symlink_to(actual, target_is_directory=True)
        self.assertFalse(verify_release(self.root)["passed"])

    def test_manifest_symlink_is_rejected(self):
        manifest = self.root / "release_manifest.json"
        actual = self.root.parent / "manifest.json"
        manifest.rename(actual)
        manifest.symlink_to(actual)
        with self.assertRaises(ValueError):
            verify_release(self.root)

    def test_duplicate_entries_and_json_keys_are_rejected(self):
        self.manifest["files"].append(dict(self.manifest["files"][0]))
        self.save()
        with self.assertRaisesRegex(ValueError, "Duplicate manifest"):
            verify_release(self.root)
        (self.root / "release_manifest.json").write_text('{"schema_version":1,"schema_version":1}')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            verify_release(self.root)

    def test_bad_hash_counts_and_schema_are_rejected(self):
        original = dict(self.manifest["files"][0])
        for change in ({"bytes": True}, {"bytes": -1}, {"bytes": 1.0}, {"sha256": "unknown"}):
            with self.subTest(change=change):
                self.manifest["files"] = [dict(original, **change)]
                self.save()
                with self.assertRaises(ValueError):
                    verify_release(self.root)
        self.manifest["files"] = [original]
        self.manifest["manifest_self_hash_excluded"] = False
        self.save()
        with self.assertRaises(ValueError):
            verify_release(self.root)

    def test_strict_mode_finds_unlisted_files_and_directory_symlinks(self):
        (self.root / "added.txt").write_text("user edits")
        (self.root / "alias").symlink_to(self.root / "src", target_is_directory=True)
        self.assertTrue(verify_release(self.root)["passed"])
        strict = verify_release(self.root, strict=True)
        self.assertFalse(strict["passed"])
        self.assertEqual(strict["unexpected_paths"], ["added.txt", "alias"])

    def test_cli_runs_with_site_packages_disabled_and_preserves_existing_report(self):
        command = [sys.executable, "-S", str(PROJECT / "scripts/verify_release.py"),
                   "--root", str(self.root), "--strict"]
        report = self.root.parent / "verification.json"
        result = subprocess.run([*command, "--output", str(report)], cwd=self.root.parent,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)["passed"])
        original = report.read_bytes()
        result = subprocess.run([*command, "--output", str(report)], cwd=self.root.parent,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(report.read_bytes(), original)
        self.file.write_text("changed")
        result = subprocess.run(command, cwd=self.root.parent, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 1)
        self.assertFalse(json.loads(result.stdout)["passed"])
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
