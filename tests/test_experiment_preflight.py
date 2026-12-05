"""Two-environment gates with explicit CPU-only data/probe test doubles."""

import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from specpilot.dataset import prepare_dataset
from specpilot.experiment import prepare_experiment, preflight_experiment
from specpilot.io import read_json, write_json
from tests.test_cloud_preflight import completed_probe, valid_probe
from tests.test_experiment import make_fixture_spec


class ExperimentPreflightTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="specpilot-preflight-unit-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def plan(self, *, fixture=False):
        spec = make_fixture_spec(self.root / "inputs")
        if not fixture:
            # Exercise the formal branch with an explicitly mocked tokenizer.
            # These artifacts live only in this test's temporary directory and
            # must never be retained as real-tokenizer/GPU evidence.
            config_path = self.root / "inputs/dataset_input/config.json"
            config = read_json(config_path)
            config["sources"][0]["fixture"] = False
            config["sources"][0]["id"] = "cpu-protocol-test-fixture"
            assets = config_path.parent / "tokenizer"
            assets.mkdir()
            pins = {}
            for name in ("tokenizer.json", "tokenizer_config.json"):
                blob = json.dumps({"test_fixture": name}).encode()
                (assets / name).write_bytes(blob)
                pins[name] = {"sha256": hashlib.sha256(blob).hexdigest()}
            config["tokenizer"].update(backend="transformers", files=pins,
                                        transformers_version="5.19.0", tokenizers_version="0.23.2")
            write_json(config_path, config)
            tokenizer = types.SimpleNamespace(is_fast=True, encode=lambda *args, **kwargs: [0, 1, 2, 3])
            module = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer))
            versions = {"transformers": "5.19.0", "tokenizers": "0.23.2"}
            dataset = self.root / "mocked-tokenizer-dataset"
            with patch.dict("sys.modules", {"transformers": module}), \
                    patch("specpilot.dataset.importlib.metadata.version", side_effect=versions.__getitem__):
                prepare_dataset(config_path, dataset)
            recipe = read_json(spec)
            recipe["dataset"] = str(dataset)
            write_json(spec, recipe)
        plan = self.root / "experiment"
        prepare_experiment(spec, plan, allow_fixture=fixture)
        return plan

    @staticmethod
    def inventory(root):
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*") if p.is_file()}

    def probe(self, argv, **kwargs):
        value = valid_probe()
        executable = argv[0]
        value["python_executable"] = executable
        value["environment"]["python"].update(executable=executable, version="3.12.1")
        value["environment"]["torch"].update(version="2.10.0-test-fixture", cuda_runtime="12.8")
        value["environment"]["torch"]["gpus"][0]["compute_capability"] = [12, 0]
        value["api_probe"]["bridge_source_patch"]["state"] = "clean" if "pristine" in executable else "applied"
        value["tokenizer_versions"] = {"transformers": "5.19.0", "tokenizers": "0.23.2"}
        return value

    def test_fixture_is_blocked_before_interpreter_execution_or_plan_mutation(self):
        plan = self.plan(fixture=True)
        before = self.inventory(plan)
        with patch("specpilot.cloud_preflight.subprocess.run") as subprocess_run, \
                patch("specpilot.experiment.run_job") as run_job:
            result = preflight_experiment(plan)
        self.assertFalse(result["ready"])
        self.assertTrue(result["fixture"])
        self.assertEqual(result["cases"], [])
        subprocess_run.assert_not_called()
        run_job.assert_not_called()
        self.assertEqual(before, self.inventory(plan))

    def test_missing_interpreters_are_actually_probed_and_both_blockers_retained(self):
        plan = self.plan()
        before = self.inventory(plan)
        result = preflight_experiment(plan)
        self.assertEqual([case["name"] for case in result["cases"]], ["pristine", "patched"])
        self.assertFalse(result["ready"])
        self.assertIsNone(result["environment_match"])
        self.assertTrue(any(message.startswith("pristine:") for message in result["blockers"]))
        self.assertTrue(any(message.startswith("patched:") for message in result["blockers"]))
        self.assertEqual(before, self.inventory(plan))

    def test_matching_mocked_environments_do_not_claim_model_execution(self):
        plan = self.plan()
        before = self.inventory(plan)
        with patch("specpilot.cloud_preflight.subprocess.run", side_effect=lambda *a, **k: completed_probe(self.probe(*a, **k))) as probe, \
                patch("specpilot.experiment.run_job") as run_job:
            result = preflight_experiment(plan)
        self.assertEqual(probe.call_count, 2)
        self.assertTrue(result["ready"], result["blockers"])
        self.assertTrue(result["environment_match"])
        for key in ("engine_process_started", "model_access_verified", "model_memory_fit_verified",
                    "gpu_model_execution_verified", "performance_claims_allowed", "plan_modified"):
            self.assertFalse(result[key])
        run_job.assert_not_called()
        self.assertEqual(before, self.inventory(plan))

    def test_individually_ready_environments_with_software_drift_are_blocked(self):
        plan = self.plan()

        def probe(argv, **kwargs):
            value = self.probe(argv, **kwargs)
            if "patched" in argv[0]:
                value["environment"]["torch"]["version"] = "different-test-fixture"
            return completed_probe(value)

        with patch("specpilot.cloud_preflight.subprocess.run", side_effect=probe):
            result = preflight_experiment(plan)
        self.assertTrue(all(case["preflight"]["ready"] for case in result["cases"]))
        self.assertFalse(result["ready"])
        self.assertFalse(result["environment_match"])
        self.assertTrue(any("properties differ" in reason for reason in result["blockers"]))

    def test_one_blocked_environment_does_not_hide_the_other(self):
        plan = self.plan()

        def probe(argv, **kwargs):
            value = self.probe(argv, **kwargs)
            if "pristine" in argv[0]:
                value["environment"]["gpu_ready"] = False
            return completed_probe(value)

        with patch("specpilot.cloud_preflight.subprocess.run", side_effect=probe) as called:
            result = preflight_experiment(plan)
        self.assertEqual(called.call_count, 2)
        self.assertFalse(result["ready"])
        self.assertTrue(result["cases"][1]["preflight"]["ready"])

    def test_missing_stable_identity_cannot_look_like_matching_environments(self):
        plan = self.plan()

        def probe(argv, **kwargs):
            value = self.probe(argv, **kwargs)
            del value["environment"]["torch"]["version"]
            return completed_probe(value)

        with patch("specpilot.cloud_preflight.subprocess.run", side_effect=probe):
            result = preflight_experiment(plan)
        self.assertFalse(result["ready"])
        self.assertTrue(any("Complete Python" in reason for reason in result["blockers"]))

    def test_changed_frozen_input_fails_before_any_probe(self):
        plan = self.plan()
        with (plan / "engine.json").open("a") as stream:
            stream.write("\n")
        with patch("specpilot.cloud_preflight.subprocess.run") as called:
            with self.assertRaisesRegex(ValueError, "input changed"):
                preflight_experiment(plan)
        called.assert_not_called()


if __name__ == "__main__":
    unittest.main()
