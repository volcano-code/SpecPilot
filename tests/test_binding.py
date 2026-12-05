"""Constructed CPU protocol evidence, never measurements from the named GPU."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot import __version__
from specpilot.binding import (execution_identity, validate_launch_compatibility,
                              validate_runtime_compatibility)
from specpilot.bridge_config import validate_bridge_config
from specpilot.capture import merge_captures
from specpilot.integrations.sglang import load_engine_config
from specpilot.launcher import launch_engine, prepare_bridge_config
from specpilot.modeling import fit_ridge, fit_table, load_predictor
from specpilot.observer import RoundObserver
from specpilot.rounds import write_rounds


ROOT = Path(__file__).resolve().parents[1]


def engine_config():
    result = load_engine_config(ROOT / "configs/engine_5090_bridge_smoke.json")
    result.update(model_revision="a" * 40, draft_model_revision="b" * 40)
    return result


def provenance(config, *, engine=None):
    engine = engine or engine_config()
    return {
        "source": "engine", "target_model": engine["model_path"],
        "target_revision": engine["model_revision"], "draft_model": engine["draft_model_path"],
        "draft_revision": engine["draft_model_revision"], "sglang_version": "0.5.22",
        "bridge_version": "0.4.0", "specpilot_version": __version__,
        "torch_version": "constructed-cpu-test", "cuda_runtime": "constructed-cpu-test",
        "gpu_name": "constructed-cpu-test-GPU", "gpu_compute_capability": [12, 0],
        "gpu_total_memory_bytes": 32 * 1024 ** 3,
        "prompt_id_scheme": "constructed-token-id-hash", "feature_history_scope": "prior EMA by batch",
        "execution_profile_scope": "constructed startup config; not observed kernels",
        "capabilities": {
            **dict.fromkeys(("tp_size", "pp_size", "dp_size", "attn_dp_size", "attn_cp_size",
                             "dcp_size", "nnodes", "num_continuous_decode_steps"), 1),
            "disable_overlap_schedule": True, "speculative_algorithm": "EAGLE3",
            "speculative_eagle_topk": 1, "speculative_adaptive": True,
            "speculative_use_block_verification": False, "dtype": "torch.bfloat16",
            "kv_cache_dtype": "bfloat16", "device": "cuda:0", "load_format": "safetensors",
            "draft_load_format": "safetensors", "simulate_accept_length": -1},
        "execution_profile": {
            "kv_cache_dtype": "bfloat16", "context_length": engine["context_length"],
            **{key: engine[key] for key in ("mem_fraction_static", "max_total_tokens",
                                           "max_running_requests", "chunked_prefill_size")},
            "attention_backend": "constructed_attention", "prefill_attention_backend": None,
            "decode_attention_backend": None, "cuda_graph_backend_decode": engine["cuda_graph_backend"],
            "cuda_graph_bs_decode": engine["cuda_graph_bs"], "cuda_graph_max_bs_decode": engine["cuda_graph_max_bs"],
            "disable_cuda_graph_padding": False, "target_runner_kv_dtype": "torch.bfloat16",
            "target_runner_kv_dtype_str": "bfloat16", "draft_runner_kv_dtype": "torch.bfloat16",
            "draft_runner_kv_dtype_str": "bfloat16", "draft_runner_attention_backend": None,
            "speculative_attention_mode": "prefill"},
        "source_patch": {"state": "applied", "patch_id": "constructed-test-patch",
                         "reference_version": "0.5.22", "sglang_root": "/temporary/location",
                         "files": [{"path": "srt/test.py", "state": "applied",
                                    "sha256": "c" * 64, "patched_sha256": "c" * 64}]},
        "config": config, "round_time_scope": "constructed synchronized forward",
        "excluded_from_round_time": ["scheduler commit", "observer write"],
        "timing_perturbs_execution": config["timing"] == "cuda_sync",
    }


def row(number=0, *, source="engine", run_id="train", split="train", step=1):
    return {"schema_version": 1, "run_id": run_id, "request_group_id": f"{run_id}-{number}",
            "split": split, "prompt_ids": [f"{split}-{number}"], "batch_size": 1, "padded_batch_size": 1,
            "context_mean": 512.0, "context_max": 512.0, "recent_accept": None, "step": step,
            "round_ms": float(step + 2), "committed_tokens": step, "source": source,
            "complete_round": True}


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = self.root / "rounds.jsonl"
        self.model = self.root / "table.json"

    def merged(self, *, engine=None, graph_nulls=False):
        directories = []
        for split in ("train", "val"):
            for step in (1, 3, 5):
                name = f"{split}-{step}"
                directory = self.root / name
                config = validate_bridge_config({"run_id": name, "output_dir": str(directory),
                                                  "mode": "collect", "fixed_step": step, "split": split})
                observed = provenance(config, engine=engine)
                if graph_nulls:
                    observed["execution_profile"].update(cuda_graph_bs_decode=None, cuda_graph_max_bs_decode=None)
                with RoundObserver(directory, observed, flush_every=1) as observer:
                    for index in range(3):
                        observer.submit(row(index, run_id=name, split=split, step=step))
                directories.append(directory)
        return merge_captures(directories, self.rows)

    def fit(self):
        self.merged()
        return fit_table(self.rows, self.model)

    def bridge(self, **changes):
        return validate_bridge_config({"run_id": "serve", "output_dir": str(self.root / "capture"),
            "mode": "table", "model_path": str(self.model), "timing": "none", "split": "test", **changes})

    def runtime(self, config=None):
        config = config or self.bridge()
        return provenance(config)

    def test_audited_merge_binding_survives_both_fitters_and_portable_load(self):
        merge = self.merged()
        for fitter in (fit_table, fit_ridge):
            with self.subTest(fitter=fitter.__name__):
                artifact = fitter(self.rows, self.model)
                binding = artifact["environment_binding"]
                self.assertEqual(binding["status"], "bound")
                self.assertEqual(binding["merge_evidence"]["rows_sha256"], merge["rows_sha256"])
                self.assertEqual(binding["merge_evidence"]["complete_rows"], 18)
                self.assertNotIn("sglang_root", binding["identity"]["source_patch"])
                self.assertFalse(binding["source_independently_attested"])
                portable = self.root / f"portable-{fitter.__name__}.json"
                portable.write_bytes(self.model.read_bytes())
                self.assertEqual(load_predictor(portable).metadata["environment_binding"], binding)

    def test_synchronized_calibration_allows_none_serving_with_same_identity(self):
        artifact = self.fit()
        for timing in ("none", "cuda_sync"):
            with self.subTest(timing=timing):
                config = self.bridge(timing=timing)
                result = validate_runtime_compatibility(artifact, self.runtime(config), config)
                self.assertEqual(result["status"], "runtime_compatible")
                self.assertEqual(result["runtime_timing"], timing)
                self.assertFalse(result["production_speedup_verified"])
        self.assertEqual(validate_launch_compatibility(artifact, engine_config(), self.bridge())["status"],
                         "prelaunch_compatible")

    def test_patch_relocation_dtype_alias_and_cuda_ordinal_are_not_mismatches(self):
        artifact = self.fit()
        runtime = self.runtime()
        runtime["source_patch"]["sglang_root"] = "/entirely/different/location"
        runtime["capabilities"].update(dtype="bfloat16", device="cuda:7")
        runtime["execution_profile"]["target_runner_kv_dtype"] = "bfloat16"
        result = validate_runtime_compatibility(artifact, runtime, self.bridge())
        self.assertEqual(result["status"], "runtime_compatible")

    def test_explicitly_disabled_graphs_normalize_upstream_null_aliases(self):
        engine = engine_config()
        engine.update(cuda_graph_backend="disabled", cuda_graph_bs=[], cuda_graph_max_bs=0)
        self.merged(engine=engine, graph_nulls=True)
        artifact = fit_table(self.rows, self.model)
        profile = load_predictor(self.model).metadata["environment_binding"]["identity"]["execution_profile"]
        self.assertEqual(profile["cuda_graph_bs_decode"], [])
        self.assertEqual(profile["cuda_graph_max_bs_decode"], 0)
        config = self.bridge()
        self.assertEqual(validate_launch_compatibility(artifact, engine, config)["status"], "prelaunch_compatible")
        runtime = provenance(config, engine=engine)
        for buckets, maximum in (([], 0), (None, None)):
            runtime["execution_profile"].update(cuda_graph_bs_decode=buckets, cuda_graph_max_bs_decode=maximum)
            self.assertEqual(validate_runtime_compatibility(artifact, runtime, config)["status"], "runtime_compatible")
        runtime["execution_profile"]["cuda_graph_backend_decode"] = "full"
        with self.assertRaisesRegex(ValueError, "explicit CUDA graph buckets"):
            execution_identity(runtime)
        runtime["execution_profile"].update(cuda_graph_backend_decode="disabled", cuda_graph_bs_decode=[1],
                                           cuda_graph_max_bs_decode=1)
        with self.assertRaisesRegex(ValueError, "empty buckets"):
            execution_identity(runtime)

    def test_runtime_rejects_changed_hardware_model_software_backend_and_feature_contract(self):
        artifact = self.fit()
        changes = [
            ("gpu_name", lambda p: p.update(gpu_name="different GPU")),
            ("gpu_total_memory_bytes", lambda p: p.update(gpu_total_memory_bytes=16 * 1024 ** 3)),
            ("gpu_compute_capability", lambda p: p.update(gpu_compute_capability=[9, 0])),
            ("target_revision", lambda p: p.update(target_revision="d" * 40)),
            ("draft_revision", lambda p: p.update(draft_revision="e" * 40)),
            ("torch_version", lambda p: p.update(torch_version="different torch")),
            ("cuda_runtime", lambda p: p.update(cuda_runtime="different CUDA")),
            ("execution_profile", lambda p: p["execution_profile"].update(attention_backend="different_backend")),
            ("execution_profile", lambda p: p["execution_profile"].update(draft_runner_attention_backend="different_backend")),
            ("execution_profile", lambda p: p["execution_profile"].update(speculative_attention_mode="decode")),
            ("execution_profile", lambda p: p["execution_profile"].update(max_running_requests=8)),
            ("source_patch", lambda p: p["source_patch"]["files"][0].update(sha256="d" * 64, patched_sha256="d" * 64)),
            ("round_timing_contract", lambda p: p.update(round_time_scope="different boundary")),
        ]
        for label, change in changes:
            with self.subTest(label=label):
                runtime = self.runtime()
                change(runtime)
                with self.assertRaisesRegex(ValueError, label):
                    validate_runtime_compatibility(artifact, runtime, self.bridge())
        config = self.bridge(history_alpha=0.7)
        with self.assertRaisesRegex(ValueError, "history_alpha"):
            validate_runtime_compatibility(artifact, self.runtime(config), config)

    def test_missing_runtime_identity_and_unknown_backend_fail_closed(self):
        artifact = self.fit()
        for change in (lambda p: p.pop("gpu_total_memory_bytes"),
                       lambda p: p["execution_profile"].update(attention_backend=None),
                       lambda p: p["execution_profile"].update(prefill_attention_backend=False),
                       lambda p: p["execution_profile"].update(decode_attention_backend="auto"),
                       lambda p: p["execution_profile"].update(draft_runner_attention_backend="unavailable"),
                       lambda p: p["execution_profile"].pop("decode_attention_backend"),
                       lambda p: p.update(target_revision="main"),
                       lambda p: p.pop("source_patch")):
            runtime = self.runtime()
            change(runtime)
            with self.assertRaises(ValueError):
                validate_runtime_compatibility(artifact, runtime, self.bridge())

    def test_launch_rejects_known_mismatch_before_probing_or_starting_engine(self):
        self.fit()
        config_path, bridge_path = self.root / "engine.json", self.root / "bridge.json"
        config = engine_config()
        config["model_revision"] = "d" * 40
        config_path.write_text(json.dumps(config))
        bridge_path.write_text(json.dumps(self.bridge()))
        with patch("specpilot.launcher.subprocess.run") as probe, patch("specpilot.launcher.subprocess.Popen") as popen:
            with self.assertRaisesRegex(ValueError, "model_revision"):
                launch_engine(str(config_path), "adaptive", str(self.root / "launch"),
                              bridge_config_path=str(bridge_path))
            probe.assert_not_called()
            popen.assert_not_called()

    def test_raw_engine_data_and_version_one_remain_offline_only_even_with_fixture_flag(self):
        write_rounds(self.rows, [row(index) for index in range(3)])
        artifact = fit_table(self.rows, self.model)
        self.assertEqual(artifact["environment_binding"]["status"], "unbound")
        for legacy in (False, True):
            candidate = deepcopy(artifact)
            if legacy:
                candidate.pop("environment_binding")
                candidate["model_version"] = 1
            self.model.write_text(json.dumps(candidate))
            predictor = load_predictor(self.model)
            for allow_fixture in (False, True):
                with self.subTest(legacy=legacy, allow_fixture=allow_fixture), self.assertRaisesRegex(ValueError, "offline-only"):
                    validate_launch_compatibility(predictor.metadata, engine_config(),
                                                  self.bridge(allow_fixture_model=allow_fixture))

    def test_fixture_opt_in_cannot_be_relabelled_as_engine_capture(self):
        write_rounds(self.rows, [row(index, source="fixture") for index in range(3)])
        artifact = fit_table(self.rows, self.model, allow_fixture=True)
        self.assertEqual(artifact["environment_binding"]["status"], "fixture")
        with self.assertRaisesRegex(ValueError, "allow_fixture_model"):
            validate_launch_compatibility(artifact, engine_config(), self.bridge())
        config = self.bridge(allow_fixture_model=True)
        runtime = self.runtime(config)
        with self.assertRaisesRegex(ValueError, "fixture runtime provenance"):
            validate_runtime_compatibility(artifact, runtime, config)
        runtime["source"] = "fixture"
        result = validate_runtime_compatibility(artifact, runtime, config)
        self.assertEqual(result["status"], "fixture_opt_in")

    def test_sidecar_mutation_and_row_mutation_do_not_silently_drop_binding(self):
        self.merged()
        sidecar = self.rows.with_name(self.rows.name + ".captures.json")
        original = sidecar.read_text()
        for mutate in (lambda m: m.update(rows_sha256="0" * 64),
                       lambda m: m["inputs"][0]["audit"].update(valid=False),
                       lambda m: m["inputs"][0]["file_sha256"].update({"observer.json": "bad"}),
                       lambda m: m["matching_provenance"].update(target_revision="main"),
                       lambda m: m["matching_provenance"].pop("specpilot_version")):
            changed = json.loads(original)
            mutate(changed)
            sidecar.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                fit_table(self.rows, self.model)
            self.assertFalse(self.model.exists())
        sidecar.write_text(original)
        raw = self.rows.read_text().replace('"round_ms":3.0', '"round_ms":4.0')
        self.rows.write_text(raw)
        with self.assertRaisesRegex(ValueError, "sidecar"):
            fit_table(self.rows, self.model)

    def test_model_loader_rejects_binding_hash_and_semantics_tampering(self):
        artifact = self.fit()
        for change in (
            lambda a: a["environment_binding"].update(identity_sha256="0" * 64),
            lambda a: a["environment_binding"]["identity"].update(gpu_name="changed"),
            lambda a: a["environment_binding"]["calibration"].update(permitted_runtime_timing=["none"]),
            lambda a: a["environment_binding"].update(source_independently_attested=True),
            lambda a: a["environment_binding"]["merge_evidence"].update(complete_rows=1),
        ):
            candidate = deepcopy(artifact)
            change(candidate)
            self.model.write_text(json.dumps(candidate))
            with self.assertRaises(ValueError):
                load_predictor(self.model)

    def test_valid_copied_model_kind_and_binding_checked_before_engine_spawn(self):
        self.fit()
        bridge_path = self.root / "bridge.json"
        bridge_path.write_text(json.dumps(self.bridge()))
        self.assertEqual(prepare_bridge_config(engine_config(), "adaptive", str(bridge_path))["mode"], "table")
        metadata = load_predictor(self.model).metadata
        self.assertEqual(len(metadata["environment_binding"]["identity_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
