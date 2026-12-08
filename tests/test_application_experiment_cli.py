"""Public comparison commands validate private inputs without contacting services."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from specpilot.application import prepare_application_plan


ROOT = Path(__file__).resolve().parents[1]


class ApplicationExperimentCLITests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        source = json.loads((ROOT / "examples/application_tasks.json").read_text())
        source["model"] = "private-model-canary"
        source["requests"][0]["input"]["code"] = "private-code-canary"
        source["documents"][0]["text"] += " private-document-canary"
        tasks = self.root / "tasks.json"
        tasks.write_text(json.dumps(source))
        self.plan = self.root / "plan.json"
        prepare_application_plan(tasks, self.plan)
        self.protocol = self.root / "protocol.json"
        self.protocol.write_bytes((ROOT / "examples/application_comparison.json").read_bytes())

    def invoke(self, *args):
        return subprocess.run([sys.executable, "-S", "-m", "specpilot", "application", "experiment",
                               *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=20)

    def test_validate_works_without_optional_dependencies_and_emits_only_public_inputs(self):
        original = {path.name: path.read_bytes() for path in self.root.iterdir()}
        result = self.invoke("validate", "--plan", self.plan, "--protocol", self.protocol)
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertTrue(value["valid"])
        self.assertTrue(value["configuration_only"])
        self.assertEqual(value["protocol"]["pairs"], 5)
        self.assertEqual(len(value["schedule"]["requests"]), 2)
        for canary in ("private-model-canary", "private-code-canary", "private-document-canary"):
            self.assertNotIn(canary, result.stdout + result.stderr)
        self.assertEqual(original, {path.name: path.read_bytes() for path in self.root.iterdir()})

    def test_help_is_available_without_installing_transport_or_engine(self):
        for action in ("validate", "run", "report"):
            with self.subTest(action=action):
                result = self.invoke(action, "--help")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_invalid_or_unknown_policy_is_rejected_without_echoing_private_input(self):
        value = json.loads(self.protocol.read_text())
        value["private-secret-name"] = "private-secret-value"
        self.protocol.write_text(json.dumps(value))
        result = self.invoke("validate", "--plan", self.plan, "--protocol", self.protocol)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("private-secret", result.stderr)

    def test_inconsistent_tenant_projection_is_invalid_before_execution(self):
        value = json.loads(self.protocol.read_text())
        for arm in value["arms"].values():
            arm["tenants"].pop()
        self.protocol.write_text(json.dumps(value))
        result = self.invoke("validate", "--plan", self.plan, "--protocol", self.protocol)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")

    def test_duplicate_protocol_keys_do_not_silently_change_the_gate(self):
        raw = self.protocol.read_text()
        self.protocol.write_text(raw.replace('"pairs": 5,', '"pairs": 5, "pairs": 20,', 1))
        result = self.invoke("validate", "--plan", self.plan, "--protocol", self.protocol)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")

    @unittest.skipUnless(os.name == "posix", "Private POSIX file permissions")
    def test_run_rejects_public_connection_credentials_before_creating_evidence(self):
        connections = self.root / "connections.json"
        connections.write_text("{}")
        connections.chmod(0o644)
        destination = self.root / "never-created"
        result = self.invoke("run", "--plan", self.plan, "--protocol", self.protocol,
            "--connections-file", connections, "--output-dir", destination)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(destination.exists())
        self.assertIn("private", result.stderr)

    def test_report_cannot_replace_missing_source_evidence_with_a_saved_summary(self):
        directory = self.root / "unsealed"
        directory.mkdir()
        (directory / "report.json").write_text('{"gate_passed":true}')
        result = self.invoke("report", "--run-dir", directory)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
