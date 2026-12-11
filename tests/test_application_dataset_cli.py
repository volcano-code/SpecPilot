"""Public application-dataset commands print body-free results and fixed errors."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests.test_application_dataset import make_recipe


ROOT = Path(__file__).resolve().parents[1]


class ApplicationDatasetCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = make_recipe(self.root)
        self.recipe = self.root / "recipe.json"
        self.recipe.write_text(json.dumps(self.config))

    def invoke(self, *args):
        return subprocess.run([sys.executable, "-S", "-m", "specpilot", "application", "dataset", *map(str, args)],
                              cwd=ROOT, text=True, capture_output=True, timeout=20)

    def test_help_and_fixture_preparation_work_without_optional_packages(self):
        for action in ("prepare", "validate"):
            result = self.invoke(action, "--help")
            self.assertEqual(result.returncode, 0, result.stderr)
        result = self.invoke("prepare", "--config", self.recipe, "--output", self.root / "prepared", "--allow-fixture")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)["plan_ready"])
        for private in ("private-coding-source", "private-tenant", "private-model", "LABEL_ONLY_CANARY", "sha256"):
            self.assertNotIn(private, result.stdout + result.stderr)
        checked = self.invoke("validate", "--dataset", self.root / "prepared", "--allow-fixture")
        self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_unallowed_fixture_and_bad_input_have_fixed_errors(self):
        result = self.invoke("prepare", "--config", self.recipe, "--output", self.root / "absent")
        self.assertEqual(result.returncode, 2)
        self.assertFalse((self.root / "absent").exists())
        self.recipe.write_text('{"private-credential-canary":')
        result = self.invoke("prepare", "--config", self.recipe, "--output", self.root / "absent", "--allow-fixture")
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("private-credential-canary", result.stdout + result.stderr)

    def test_empty_eligible_sample_retains_diagnostics_and_returns_one(self):
        self.config["budgets"]["max_input_tokens"] = 1
        self.recipe.write_text(json.dumps(self.config))
        result = self.invoke("prepare", "--config", self.recipe, "--output", self.root / "empty", "--allow-fixture")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse(json.loads(result.stdout)["plan_ready"])
        self.assertTrue((self.root / "empty" / "records.jsonl").is_file())
        self.assertFalse((self.root / "empty" / "plan.json").exists())
        checked = self.invoke("validate", "--dataset", self.root / "empty", "--allow-fixture")
        self.assertEqual(checked.returncode, 1, checked.stderr)
