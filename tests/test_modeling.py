import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from specpilot.modeling import FEATURE_NAMES, fit_ridge, fit_table, load_predictor
from specpilot.policy import CostAwarePolicy, Observation
from specpilot.rounds import write_rounds


def row(identifier, **changes):
    value = {
        "schema_version": 1, "run_id": "fixture-run", "request_group_id": f"group-{identifier}",
        "split": "train", "prompt_ids": [f"prompt-{identifier}"], "batch_size": 1,
        "padded_batch_size": 1, "context_mean": 512.0, "context_max": 512.0,
        "recent_accept": 0.0, "step": 1, "round_ms": 8.0,
        "committed_tokens": 1, "source": "fixture", "complete_round": True,
    }
    value.update(changes)
    return value


def training_rows():
    rows = []
    for recent in (0.0, 4.0):
        for context in (512.0, 1024.0):
            for step in (1, 3):
                for replicate in range(4):
                    identifier = f"{recent}-{context}-{step}-{replicate}"
                    rows.append(row(identifier, recent_accept=recent, context_mean=context,
                                    context_max=context, step=step,
                                    round_ms=8.0 if step == 1 else 12.0,
                                    committed_tokens=4 if step == 3 and recent == 4 else 1))
    return rows


def observation(**changes):
    values = dict(batch_size=1, padded_batch_size=1, context_mean=512.0,
                  context_max=512.0, recent_accept=0.0, current_step=1, dwell_rounds=10)
    values.update(changes)
    return Observation(**values)


class ModelingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.rounds_path = self.directory / "rounds.jsonl"
        self.model_path = self.directory / "model.json"

    def fit(self, method=fit_table, rows=None):
        write_rounds(self.rounds_path, training_rows() if rows is None else rows)
        return method(self.rounds_path, self.model_path, allow_fixture=True)

    def load_modified(self, artifact, modification):
        artifact = copy.deepcopy(artifact)
        modification(artifact)
        self.model_path.write_text(json.dumps(artifact), encoding="utf-8")
        return load_predictor(self.model_path)

    def test_fixture_gate_and_provenance_survive_loading(self):
        write_rounds(self.rounds_path, training_rows())
        for method in (fit_table, fit_ridge):
            with self.subTest(method=method.__name__):
                with self.assertRaisesRegex(ValueError, "allow_fixture=True"):
                    method(self.rounds_path, self.model_path)
                artifact = method(self.rounds_path, self.model_path, allow_fixture=True)
                predictor = load_predictor(self.model_path)
                self.assertEqual(artifact["training"]["source"], "fixture")
                self.assertTrue(predictor.contains_fixture_data)
                self.assertFalse(predictor.metadata["training"]["performance_claims_allowed"])
                self.assertFalse(predictor.metadata["training"]["feature_history_verified"])
                self.assertEqual(predictor.steps, (1, 3))

    def test_engine_source_still_does_not_certify_policy_speedup(self):
        self.fit(rows=[row(index, source="engine") for index in range(4)])
        predictor = load_predictor(self.model_path)
        self.assertFalse(predictor.contains_fixture_data)
        self.assertFalse(predictor.metadata["training"]["performance_claims_allowed"])
        self.assertEqual(predictor.metadata["training"]["evidence_scope"],
                         "prediction_errors_for_executed_actions_only")

    def test_validation_labels_do_not_change_either_fitted_model(self):
        for method in (fit_table, fit_ridge):
            with self.subTest(method=method.__name__):
                first = self.fit(method, training_rows() + [row("val", split="val", round_ms=10)])
                second = self.fit(method, training_rows() + [row("val", split="val", round_ms=100000)])
                self.assertEqual(first["model"], second["model"])
                self.assertEqual(first["domains"], second["domains"])
                self.assertNotEqual(first["metrics"]["val"], second["metrics"]["val"])

    def test_same_training_budget_features_and_fingerprint_for_both_baselines(self):
        table = self.fit(fit_table)
        ridge = self.fit(fit_ridge)
        self.assertEqual(table["training"], ridge["training"])
        self.assertEqual(table["feature_names"], list(FEATURE_NAMES))
        self.assertEqual(table["feature_names"], ridge["feature_names"])
        self.assertEqual(table["domains"], ridge["domains"])
        self.assertEqual(table["steps"], ridge["steps"])

    def test_table_uses_prior_acceptance_to_change_decision(self):
        self.fit()
        policy = CostAwarePolicy(load_predictor(self.model_path), steps=(1, 3))
        self.assertEqual(policy.choose(observation(recent_accept=0)).step, 1)
        self.assertEqual(policy.choose(observation(recent_accept=4)).step, 3)

    def test_unknown_history_is_not_imputed_as_zero(self):
        for method in (fit_table, fit_ridge):
            with self.subTest(method=method.__name__):
                self.fit(method)
                predictor = load_predictor(self.model_path)
                self.assertGreater(predictor.predict(observation(recent_accept=0), 1).support, 0)
                result = predictor.predict(observation(recent_accept=None), 1)
                self.assertEqual(result.support, 0)
                self.assertFalse(result.in_distribution)
                decision = CostAwarePolicy(predictor).choose(observation(recent_accept=None))
                self.assertTrue(decision.fallback)

    def test_explicit_unknown_history_domain_can_be_learned(self):
        rows = training_rows() + [row(f"unknown-{index}", recent_accept=None, round_ms=40) for index in range(4)]
        self.fit(rows=rows)
        predictor = load_predictor(self.model_path)
        unknown = predictor.predict(observation(recent_accept=None), 1)
        known_zero = predictor.predict(observation(recent_accept=0), 1)
        self.assertEqual(unknown.round_ms, 40)
        self.assertEqual(known_zero.round_ms, 8)
        self.assertTrue(unknown.in_distribution)

    def test_unexecuted_action_and_unseen_batch_have_no_support(self):
        for method in (fit_table, fit_ridge):
            with self.subTest(method=method.__name__):
                self.fit(method)
                predictor = load_predictor(self.model_path)
                self.assertEqual(predictor.predict(observation(), 5).support, 0)
                self.assertEqual(predictor.predict(observation(batch_size=2, padded_batch_size=2), 1).support, 0)
                self.assertFalse(predictor.predict(observation(context_mean=16384, context_max=16384), 1).in_distribution)

    def test_incomplete_rounds_are_counted_but_not_fitted(self):
        incomplete = row("incomplete", step=5, complete_round=False, round_ms=1e6, committed_tokens=0)
        for method in (fit_table, fit_ridge):
            with self.subTest(method=method.__name__):
                artifact = self.fit(method, training_rows() + [incomplete])
                self.assertEqual(artifact["steps"], [1, 3])
                self.assertEqual(artifact["training"]["excluded_incomplete_rounds"], 1)
                self.assertEqual(artifact["training"]["complete_train_rounds"], 32)
                self.assertEqual(artifact["metrics"]["train"]["observed_rounds"], 32)

    def test_no_complete_training_data_fails_without_writing_a_model(self):
        write_rounds(self.rounds_path, [row("only-val", split="val")])
        with self.assertRaisesRegex(ValueError, "complete train"):
            fit_table(self.rounds_path, self.model_path, allow_fixture=True)
        self.assertFalse(self.model_path.exists())

    def test_training_rejects_prompt_split_leakage(self):
        rows = [row("collision"), row("other", split="val", prompt_ids=["prompt-collision"])]
        self.rounds_path.write_text("\n".join(json.dumps(value) for value in rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "split leakage"):
            fit_ridge(self.rounds_path, self.model_path, allow_fixture=True)

    def test_metrics_use_only_executed_action_labels_and_report_missing_support(self):
        validation = [row("supported-val", split="val", round_ms=10),
                      row("unsupported-val", split="val", step=5, round_ms=1, committed_tokens=6)]
        for method in (fit_table, fit_ridge):
            with self.subTest(method=method.__name__):
                artifact = self.fit(method, training_rows() + validation)
                metrics = artifact["metrics"]["val"]
                self.assertEqual(metrics["observed_rounds"], 2)
                self.assertEqual(metrics["predicted_rounds"], 1)
                self.assertEqual(metrics["unsupported_rounds"], 1)
                self.assertAlmostEqual(metrics["round_ms_mae"], 2)
                self.assertNotIn("regret", metrics)
                self.assertNotIn("oracle", metrics)
                self.assertIsNone(artifact["metrics"]["test"]["round_ms_mae"])

    def test_loaded_ridge_inference_works_without_site_packages(self):
        self.fit(fit_ridge)
        script = (
            "import sys; from specpilot.modeling import load_predictor; "
            "from specpilot.policy import Observation; "
            "p=load_predictor(sys.argv[1]); "
            "r=p.predict(Observation(1,1,512,512,4,1,10),3); "
            "assert r.round_ms > 0 and r.committed_tokens > 0 and r.support > 0; "
            "assert 'numpy' not in sys.modules"
        )
        result = subprocess.run([sys.executable, "-S", "-c", script, str(self.model_path)],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_metadata_is_an_independent_snapshot(self):
        self.fit()
        predictor = load_predictor(self.model_path)
        metadata = predictor.metadata
        metadata["training"]["source"] = "engine"
        metadata["steps"].append(99)
        self.assertEqual(predictor.metadata["training"]["source"], "fixture")
        self.assertEqual(predictor.steps, (1, 3))

    def test_loader_rejects_incompatible_or_tampered_common_metadata(self):
        artifact = self.fit()
        changes = [
            lambda value: value.update(schema_version=2),
            lambda value: value.update(model_version=3),
            lambda value: value.update(feature_version="future-v2"),
            lambda value: value["feature_names"].reverse(),
            lambda value: value["training"].update(contains_fixture_data=False),
            lambda value: value["training"].update(performance_claims_allowed=True),
            lambda value: value["training"].update(feature_history_verified=True),
            lambda value: value["training"].update(complete_train_rounds=100),
            lambda value: value["training"].update(excluded_incomplete_rounds=100),
            lambda value: value["metrics"]["train"].update(predicted_rounds=100),
            lambda value: value["fit_config"].update(domain_margin_log2=float("nan")),
            lambda value: value["domains"][0]["feature_min"].__setitem__(0, 1),
        ]
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    self.load_modified(artifact, change)

    def test_loader_rejects_invalid_table_geometry_counts_and_predictions(self):
        artifact = self.fit()
        changes = [
            lambda value: value["model"]["cells"][0].update(round_ms=float("inf")),
            lambda value: value["model"]["cells"][0].update(committed_tokens=0),
            lambda value: value["model"]["cells"][0].update(count=100),
            lambda value: value["model"]["cells"][0]["features"].__setitem__(2, 999),
            lambda value: value["model"]["cells"].append(copy.deepcopy(value["model"]["cells"][0])),
        ]
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    self.load_modified(artifact, change)

    def test_loader_rejects_invalid_ridge_coefficients_scales_and_counts(self):
        artifact = self.fit(fit_ridge)
        changes = [
            lambda value: value["model"]["fits"][0]["feature_scale"].__setitem__(0, 0),
            lambda value: value["model"]["fits"][0]["round_coefficients"].pop(),
            lambda value: value["model"]["fits"][0]["token_coefficients"].__setitem__(0, float("inf")),
            lambda value: value["model"]["fits"][0].update(count=1),
        ]
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    self.load_modified(artifact, change)


if __name__ == "__main__":
    unittest.main()
