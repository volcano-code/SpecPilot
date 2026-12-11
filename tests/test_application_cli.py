"""Installed/public application commands keep private plans and credentials separate."""
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from specpilot.application import load_application_credentials


ROOT = Path(__file__).resolve().parents[1]


class ApplicationCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.tasks = self.root / "tasks.json"
        source = json.loads((ROOT / "examples/application_tasks.json").read_text())
        source["requests"][0]["input"]["code"] = "private-source-code-canary"
        source["documents"][0]["text"] += " private-document-canary"
        self.tasks.write_text(json.dumps(source))

    def invoke(self, *args, isolated=False):
        return subprocess.run([sys.executable, *(["-S"] if isolated else []), "-m", "specpilot", "application",
                               *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=20)

    def test_prepare_creates_private_plan_and_prints_only_public_schedule(self):
        target = self.root / "private/plan.json"
        result = self.invoke("prepare", "--tasks", self.tasks, "--output", target)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)["prepared"])
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
        self.assertIn("private-source-code-canary", target.read_text())
        self.assertNotIn("private-source-code-canary", result.stdout + result.stderr)
        self.assertNotIn("private-document-canary", result.stdout + result.stderr)
        validated = self.invoke("validate", "--plan", target)
        self.assertEqual(validated.returncode, 0, validated.stderr)
        self.assertEqual(json.loads(validated.stdout)["schedule"], json.loads(result.stdout)["schedule"])

    def test_prepare_does_not_overwrite_input_existing_file_or_link(self):
        existing = self.root / "plan.json"
        existing.write_text("existing")
        link = self.root / "link.json"
        link.symlink_to(existing)
        original = self.tasks.read_bytes()
        for destination in (existing, link, self.tasks):
            result = self.invoke("prepare", "--tasks", self.tasks, "--output", destination)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(existing.read_text(), "existing")
            self.assertEqual(self.tasks.read_bytes(), original)

    def test_unknown_private_fields_fail_before_output_and_are_not_echoed(self):
        value = json.loads(self.tasks.read_text())
        value["private-secret-field"] = "credential-value-canary"
        self.tasks.write_text(json.dumps(value))
        target = self.root / "never-created.json"
        result = self.invoke("prepare", "--tasks", self.tasks, "--output", target)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(target.exists())
        self.assertNotIn("credential-value-canary", result.stderr + result.stdout)

    def test_duplicate_keys_fail_without_exposing_input(self):
        self.tasks.write_text('{"schema_version":1,"schema_version":1,"private":"value-canary"}')
        result = self.invoke("prepare", "--tasks", self.tasks, "--output", self.root / "absent.json")
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("value-canary", result.stderr + result.stdout)

    def test_prepare_and_help_require_no_optional_dependencies(self):
        result = self.invoke("prepare", "--tasks", self.tasks, "--output", self.root / "plan.json", isolated=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for action in ("prepare", "validate", "run", "report"):
            result = self.invoke(action, "--help", isolated=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_private_credential_file_permissions_shape_and_links(self):
        path = self.root / "keys.json"
        path.write_text(json.dumps({"developer": "private_token_value_123456789"}))
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            load_application_credentials(path)
        path.chmod(0o600)
        self.assertEqual(load_application_credentials(path), {"developer": "private_token_value_123456789"})
        link = self.root / "keys-link.json"
        link.symlink_to(path)
        with self.assertRaises(ValueError):
            load_application_credentials(link)
        path.write_text('{"developer":"bad\\nheader"}')
        with self.assertRaises(ValueError):
            load_application_credentials(path)
