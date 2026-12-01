"""Public release commands with actual files and subprocess exit contracts."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from specpilot.io import read_json, write_json
from tests.test_dataset import fixture_config
from tests.test_experiment import make_fixture_spec


PROJECT = Path(__file__).resolve().parents[1]


class ReleaseCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def invoke(self, *arguments, expected=0):
        result = subprocess.run([sys.executable, "-m", "specpilot", *map(str, arguments)],
                                cwd=PROJECT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, expected, result.stderr or result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        return result

    def test_dataset_prepare_and_check_require_explicit_fixture_optin(self):
        config = fixture_config(self.root)
        output = self.root / "prepared"
        rejected = self.invoke("dataset", "prepare", "--config", config, "--output", output, expected=2)
        self.assertIn("Fixture", rejected.stderr)
        self.assertFalse(output.exists())
        prepared = self.invoke("dataset", "prepare", "--config", config, "--output", output, "--allow-fixture")
        manifest = json.loads(prepared.stdout)
        self.assertTrue(manifest["contains_fixture_data"])
        self.assertFalse(manifest["formal_ready"])
        self.invoke("dataset", "check", "--dataset", output, expected=2)
        check_path = self.root / "check.json"
        checked = self.invoke("dataset", "check", "--dataset", output, "--allow-fixture", "--output", check_path)
        result = json.loads(checked.stdout)
        self.assertEqual(read_json(check_path), result)
        self.assertTrue(result["valid"])
        with (output / "train.jsonl").open("a") as stream:
            stream.write("{}\n")
        self.invoke("dataset", "check", "--dataset", output, "--allow-fixture", expected=2)

    def test_malformed_dataset_configs_fail_without_partial_deliverables(self):
        config = fixture_config(self.root)
        original = read_json(config)
        malformed = dict(original, unexpected_contract_field=True)
        write_json(config, malformed)
        output = self.root / "unknown-field"
        self.invoke("dataset", "prepare", "--config", config, "--output", output, "--allow-fixture", expected=2)
        self.assertFalse(output.exists())
        config.write_text(json.dumps(original).replace('"seed": 42', '"seed": NaN'))
        output = self.root / "nonfinite"
        rejected = self.invoke("dataset", "prepare", "--config", config, "--output", output, "--allow-fixture", expected=2)
        self.assertIn("Non-finite", rejected.stderr)
        self.assertFalse(output.exists())

    def test_experiment_prepare_status_and_early_stage_gates_use_public_cli(self):
        spec = make_fixture_spec(self.root / "input")
        output = self.root / "experiment"
        self.invoke("experiment", "prepare", "--spec", spec, "--output", output, expected=2)
        self.assertFalse(output.exists())
        prepared = self.invoke("experiment", "prepare", "--spec", spec, "--output", output, "--allow-fixture")
        first = json.loads(prepared.stdout)
        self.assertTrue(first["fixture"])
        self.assertFalse(first["selection_frozen"])
        status_path = self.root / "status.json"
        self.invoke("experiment", "status", "--plan", output, "--output", status_path)
        status = read_json(status_path)
        self.assertEqual(status["plan_sha256"], first["plan_sha256"])
        for stage in ("calibration", "validation", "test"):
            self.assertGreater(status["stages"][stage]["planned"], 0)
            self.assertFalse(status["stages"][stage]["complete"])
            self.assertEqual(status["stages"][stage]["status_counts"], {"missing": status["stages"][stage]["planned"]})
        before = (output / "state.json").read_bytes()
        preflight_path = self.root / "preflight.json"
        self.invoke("experiment", "preflight", "--plan", output, "--output", preflight_path, expected=1)
        preflight = read_json(preflight_path)
        self.assertFalse(preflight["ready"])
        self.assertTrue(preflight["fixture"])
        self.assertFalse(preflight["engine_process_started"])
        self.invoke("experiment", "fit", "--plan", output, expected=2)
        self.invoke("experiment", "freeze", "--plan", output, expected=2)
        self.invoke("experiment", "run", "--plan", output, "--stage", "test", "--max-jobs", "1", expected=2)
        self.assertEqual((output / "state.json").read_bytes(), before)
        self.assertFalse((output / "freeze.json").exists())
        self.assertFalse((output / "runs").exists())

    def test_asset_cli_stages_only_pinned_files_and_retains_blocked_status(self):
        # These are hash-contract fixtures, not executable tokenizer assets.
        config = fixture_config(self.root)
        value = read_json(config)
        source = self.root / "authorized-local-fixture"
        source.mkdir()
        pins = {}
        for name in ("tokenizer.json", "tokenizer_config.json"):
            payload = json.dumps({"explicit_software_fixture": name}).encode()
            (source / name).write_bytes(payload)
            pins[name] = {"sha256": hashlib.sha256(payload).hexdigest()}
        (source / "ignored-credential-fixture.txt").write_text("must not be copied")
        value["sources"][0]["fixture"] = False
        value["models"]["target"]["id"] = "example/test-tokenizer"
        value["tokenizer"].update(backend="transformers", model_id="example/test-tokenizer", files=pins,
                                    transformers_version="5.19.0", tokenizers_version="0.23.2")
        write_json(config, value)
        directory = self.root / "tokenizer-output"
        missing_report = self.root / "missing-assets.json"
        self.invoke("assets", "check", "--config", config, "--directory", directory,
                    "--output", missing_report, expected=1)
        self.assertFalse(read_json(missing_report)["ready"])
        self.assertFalse(directory.exists())
        imported = self.invoke("assets", "import", "--config", config, "--source", source, "--directory", directory)
        report = json.loads(imported.stdout)
        self.assertTrue(report["ready"])
        self.assertFalse(report["network_used"])
        self.assertFalse(report["tokenizer_implementation_executed"])
        self.assertEqual({path.name for path in directory.iterdir()}, set(pins))
        checked = self.invoke("assets", "check", "--config", config, "--directory", directory)
        self.assertTrue(json.loads(checked.stdout)["ready"])
        (directory / "tokenizer.json").write_text("changed")
        blocked = self.invoke("assets", "check", "--config", config, "--directory", directory, expected=1)
        self.assertFalse(json.loads(blocked.stdout)["ready"])
        self.invoke("assets", "import", "--config", config, "--source", source, "--directory", directory, expected=1)
        self.assertEqual((directory / "tokenizer.json").read_text(), "changed")

    def missing_run_manifest(self):
        label = '<script>alert("fixture")</script>'
        expected = {"trace_sha256": "a" * 64, "model": "fixture-model", "offered": 3,
                    "slo": {"ttft_s": 1.0, "gap_s": 0.2}, "max_workers": 1, "timeout_s": 2.0}
        return {"schema_version": 1, "baseline": "target", "runs": [
            {"label": arm, "condition_id": "steady", "replicate_id": f"r{replicate}",
             "pair_id": f"test/steady/r{replicate}", "stage": "test", "status": "missing",
             "run_dir": None, "environment": {"source": "explicit_cpu_fixture"}, "expected": expected}
            for replicate in range(3) for arm in ("target", label)]}

    def test_compare_keeps_missing_coverage_and_writes_safe_json_and_html(self):
        manifest = write_json(self.root / "comparison_manifest.json", self.missing_run_manifest())
        json_path, html_path = self.root / "comparison.json", self.root / "comparison.html"
        for output in (json_path, html_path):
            command = self.invoke("compare", "--manifest", manifest, "--output", output,
                                  "--bootstrap-samples", "100", "--seed", "5090")
            self.assertEqual(json.loads(command.stdout)["usable_runs"], 0)
        report = read_json(json_path)
        self.assertEqual(report["planned_runs"], 6)
        self.assertEqual(report["run_status_counts"], {"missing": 6})
        comparison = report["groups"][0]["comparisons"][0]
        self.assertEqual(comparison["expected_pairs"], 3)
        self.assertEqual(comparison["complete_pairs"], 0)
        self.assertEqual(comparison["metrics"]["goodput_rps"]["ci_status"], "incomplete_pair_coverage")
        self.assertIsNone(comparison["metrics"]["goodput_rps"]["confidence_interval"])
        self.assertFalse(report["performance_claims_allowed"])
        text = html_path.read_text()
        self.assertNotIn("<script>", text)
        self.assertIn("&lt;script&gt;", text)
        self.assertIn("Every planned run", text)
        self.assertIn("missing", text)

    def test_compare_missing_or_malformed_input_returns_nonzero_without_report(self):
        output = self.root / "rejected.html"
        self.invoke("compare", "--manifest", self.root / "missing.json", "--output", output, expected=2)
        self.assertFalse(output.exists())
        manifest = self.missing_run_manifest()
        manifest["runs"][0]["expected"]["trace_sha256"] = "mutable-trace"
        source = write_json(self.root / "bad_manifest.json", manifest)
        self.invoke("compare", "--manifest", source, "--output", output, expected=2)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
