"""Constructed CPU contract evidence; these tests never execute a model or GPU."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.compatibility import (evaluate_compatibility, inspect_runtime,
    load_compatibility_manifest, manifest_sha256, validate_compatibility_manifest)


def candidate(method="target_only"):
    value = {
        "schema_version": 2, "profile_id": "constructed-cpu-profile", "status": "candidate",
        "engine": {"repo": "sgl-project/sglang", "version": "0.5.23", "revision": "a" * 40},
        "model": {"repo": "fixture/target", "revision": "b" * 40, "quantization": "mixed-nvfp4-fp8"},
        "python": {"min": [3, 11], "max_exclusive": [3, 13]},
        "packages": {"sglang": "0.5.23", "torch": "2.8.0+cu128"},
        "method": {"name": method, "parameters": {}, "draft_model": None},
        "hardware": {"gpu_name": "constructed GPU", "compute_capability": [12, 0],
                     "min_memory_bytes": 32_000_000_000, "gpu_count": 1},
        "execution": {"dtype": "auto", "kv_cache_dtype": "fp8_e4m3", "attention_backend": "flashinfer",
                      "cuda_graph": True, "cuda_graph_max_bs_decode": 1,
                      "context_length": 4096, "max_running_requests": 1, "mem_fraction_static": 0.9,
                      "ssm_dtype": "float32", "chunked_prefill_size": 4096,
                      "enable_linear_replayssm_spec": False},
    }
    if method in {"mtp", "eagle3"}:
        value["method"]["parameters"] = {"algorithm": "EAGLE" if method == "mtp" else "EAGLE3",
                                           "num_steps": 3, "topk": 1, "num_draft_tokens": 4}
    elif method == "dspark":
        value["method"]["parameters"] = {"gamma": 7}
    elif method == "dflash":
        value["method"]["parameters"] = {"block_size": 8}
    if method in {"eagle3", "dspark", "dflash"}:
        value["method"]["draft_model"] = {"repo": "fixture/draft", "revision": "c" * 64}
    return value


def snapshot(profile):
    return {"schema_version": 1, "source": "importlib.metadata", "manifest_sha256": manifest_sha256(profile),
            "python_executable": "/constructed/environment/bin/python", "python_version": [3, 12, 15],
            "packages": deepcopy(profile["packages"]), "engine_revision": profile["engine"]["revision"]}


def checks(report):
    return {item["id"]: item for item in report["checks"]}


class CompatibilityManifestTests(unittest.TestCase):
    def test_valid_candidate_is_copied_and_does_not_certify_gpu(self):
        profile = candidate()
        copied = validate_compatibility_manifest(profile)
        self.assertEqual(profile, copied)
        copied["execution"]["context_length"] = 8192
        self.assertEqual(profile["execution"]["context_length"], 4096)
        report = evaluate_compatibility(profile)
        self.assertEqual(report["status"], "manifest_valid")
        self.assertIsNone(report["metadata_matches"])
        self.assertFalse(report["gpu_validated"])
        self.assertFalse(report["source_integrity_verified"])
        self.assertFalse(report["performance_claims_allowed"])
        self.assertEqual(checks(report)["runtime_metadata"]["status"], "pending")

    def test_each_method_has_its_own_parameter_contract(self):
        for method in ("target_only", "mtp", "eagle3", "dspark", "dflash"):
            with self.subTest(method=method):
                self.assertEqual(validate_compatibility_manifest(candidate(method))["method"]["name"], method)
        for method, wrong in (("target_only", {"num_steps": 0}),
                              ("mtp", {"gamma": 3}), ("dspark", {"block_size": 7}),
                              ("dflash", {"gamma": 8})):
            with self.subTest(method=method, wrong=wrong):
                profile = candidate(method)
                profile["method"]["parameters"] = wrong
                with self.assertRaises(ValueError):
                    validate_compatibility_manifest(profile)

    def test_mtp_uses_target_checkpoint_not_external_draft(self):
        for method in ("target_only", "mtp"):
            profile = candidate(method)
            profile["method"]["draft_model"] = {"repo": "fixture/draft", "revision": "c" * 40}
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "draft_model=null"):
                validate_compatibility_manifest(profile)

    def test_external_methods_require_immutable_draft(self):
        for method in ("eagle3", "dspark", "dflash"):
            for invalid in (None, {"repo": "fixture/draft", "revision": "main"}):
                profile = candidate(method)
                profile["method"]["draft_model"] = invalid
                with self.subTest(method=method, invalid=invalid), self.assertRaises(ValueError):
                    validate_compatibility_manifest(profile)

    def test_eagle_tree_width_and_token_count_are_not_interchangeable(self):
        for method in ("mtp", "eagle3"):
            for key, value in (("num_steps", True), ("num_steps", 0), ("topk", 2),
                               ("num_draft_tokens", 3), ("algorithm", "DFLASH")):
                profile = candidate(method)
                profile["method"]["parameters"][key] = value
                with self.subTest(method=method, key=key, value=value), self.assertRaises(ValueError):
                    validate_compatibility_manifest(profile)

    def test_draft_block_parameters_reject_bools_and_zero(self):
        for method, field in (("dspark", "gamma"), ("dflash", "block_size")):
            for invalid in (True, 0, -1, 7.0, "7"):
                profile = candidate(method)
                profile["method"]["parameters"][field] = invalid
                with self.subTest(method=method, invalid=invalid), self.assertRaises(ValueError):
                    validate_compatibility_manifest(profile)

    def test_floating_and_short_revisions_are_rejected(self):
        for field in ("engine", "model"):
            for invalid in ("main", "v0.5.23", "a" * 7, "a" * 39, "a" * 41, "z" * 40, True):
                profile = candidate()
                profile[field]["revision"] = invalid
                with self.subTest(field=field, invalid=invalid), self.assertRaisesRegex(ValueError, "immutable"):
                    validate_compatibility_manifest(profile)

    def test_candidate_cannot_self_promote_to_validated(self):
        for status in ("validated", "gpu_validated", "production_ready", True):
            profile = candidate()
            profile["status"] = status
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, "self-certify"):
                validate_compatibility_manifest(profile)

    def test_unknown_and_missing_fields_are_rejected_at_every_level(self):
        for path in ((), ("engine",), ("model",), ("python",), ("method",),
                     ("method", "parameters"), ("hardware",), ("execution",)):
            for remove in (False, True):
                profile = candidate("mtp")
                obj = profile
                for field in path:
                    obj = obj[field]
                if remove:
                    obj.pop(next(iter(obj)))
                else:
                    obj["unbound_setting"] = True
                with self.subTest(path=path, remove=remove), self.assertRaises(ValueError):
                    validate_compatibility_manifest(profile)

    def test_package_versions_are_exact_and_consistent(self):
        for invalid in (">=2.8", "latest", "*", "2.8; arbitrary", "2.8.0+", "2.8.0..", True):
            profile = candidate()
            profile["packages"]["torch"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_compatibility_manifest(profile)
        profile = candidate()
        profile["packages"]["sglang"] = "0.5.22"
        with self.assertRaisesRegex(ValueError, "engine.version"):
            validate_compatibility_manifest(profile)
        profile = candidate()
        profile["packages"]["Torch"] = profile["packages"]["torch"]
        with self.assertRaisesRegex(ValueError, "canonical"):
            validate_compatibility_manifest(profile)

    def test_python_range_and_hardware_values_must_be_concrete(self):
        changes = [("python", "min", [3, True]), ("python", "max_exclusive", [3, 11]),
                   ("python", "min", [3, 10]), ("hardware", "compute_capability", [True, 0]),
                   ("hardware", "min_memory_bytes", True), ("hardware", "gpu_count", 2),
                   ("hardware", "gpu_name", "GPU\nforged log")]
        for section, field, invalid in changes:
            profile = candidate()
            profile[section][field] = invalid
            with self.subTest(section=section, field=field), self.assertRaises(ValueError):
                validate_compatibility_manifest(profile)

    def test_execution_memory_graphs_and_replay_cannot_be_ambiguous(self):
        changes = [("mem_fraction_static", value) for value in (True, 0, 1, -0.1, float("nan"), float("inf"))]
        changes += [("max_running_requests", True), ("cuda_graph", 1),
                    ("cuda_graph_max_bs_decode", 0), ("chunked_prefill_size", 0),
                    ("ssm_dtype", "auto"), ("enable_linear_replayssm_spec", True)]
        for field, invalid in changes:
            profile = candidate()
            profile["execution"][field] = invalid
            with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                validate_compatibility_manifest(profile)
        profile = candidate()
        profile["execution"].update(cuda_graph=False, cuda_graph_max_bs_decode=0)
        self.assertFalse(validate_compatibility_manifest(profile)["execution"]["cuda_graph"])
        profile["execution"]["cuda_graph_max_bs_decode"] = 1
        with self.assertRaises(ValueError):
            validate_compatibility_manifest(profile)

    def test_hash_binds_method_models_memory_and_execution(self):
        profile = candidate()
        baseline = manifest_sha256(profile)
        changes = [("engine", "revision", "d" * 40), ("model", "revision", "d" * 40),
                   ("model", "quantization", "bfloat16"),
                   ("execution", "kv_cache_dtype", "bfloat16"),
                   ("execution", "ssm_dtype", "bfloat16"),
                   ("execution", "mem_fraction_static", 0.8),
                   ("execution", "chunked_prefill_size", 2048),
                   ("execution", "cuda_graph_max_bs_decode", 2),
                   ("hardware", "min_memory_bytes", 31_000_000_000)]
        for section, field, value in changes:
            modified = deepcopy(profile)
            modified[section][field] = value
            with self.subTest(section=section, field=field):
                self.assertNotEqual(manifest_sha256(modified), baseline)
        self.assertNotEqual(manifest_sha256(candidate("mtp")), baseline)
        profile["engine"]["revision"] = "A" * 40
        self.assertEqual(manifest_sha256(profile), baseline)
        self.assertEqual(manifest_sha256(dict(reversed(list(profile.items())))), baseline)

    def test_loader_rejects_duplicate_keys_and_nonfinite_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            for invalid in ('{"schema_version":2,"schema_version":2}', '{"value":NaN}'):
                path.write_text(invalid)
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    load_compatibility_manifest(path)
            path.write_text(json.dumps(candidate()))
            self.assertEqual(load_compatibility_manifest(path), candidate())


class RuntimeMetadataTests(unittest.TestCase):
    def test_matching_metadata_never_validates_sources_gpu_or_performance(self):
        profile = candidate()
        report = evaluate_compatibility(profile, snapshot(profile))
        self.assertEqual(report["status"], "metadata_match")
        self.assertTrue(report["metadata_matches"])
        for field in ("gpu_validated", "performance_claims_allowed", "source_integrity_verified",
                      "source_independently_attested"):
            self.assertFalse(report[field])
        for field in ("source_integrity", "gpu_execution"):
            self.assertEqual(checks(report)[field]["status"], "pending")

    def test_same_versions_from_a_different_profile_are_blocked(self):
        profile = candidate()
        captured = snapshot(profile)
        profile["execution"]["context_length"] *= 2
        report = evaluate_compatibility(profile, captured)
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(checks(report)["manifest_binding"]["status"], "mismatch")
        self.assertEqual(checks(report)["package:torch"]["status"], "pass")

    def test_missing_or_inexact_distribution_is_actionable(self):
        profile = candidate()
        for value, status in ((None, "missing"), ("2.8.0", "mismatch"), ("2.8.1+cu128", "mismatch")):
            observed = snapshot(profile)
            observed["packages"]["torch"] = value
            report = evaluate_compatibility(profile, observed)
            with self.subTest(value=value):
                self.assertFalse(report["metadata_matches"])
                self.assertEqual(checks(report)["package:torch"]["status"], status)
                self.assertIn("isolated environment", checks(report)["package:torch"]["reason"])

    def test_wheel_version_without_immutable_source_is_not_a_full_metadata_match(self):
        profile = candidate()
        for revision, status in ((None, "missing"), ("d" * 40, "mismatch")):
            observed = snapshot(profile)
            observed["engine_revision"] = revision
            report = evaluate_compatibility(profile, observed)
            with self.subTest(revision=revision):
                self.assertEqual(report["status"], "blocked")
                self.assertEqual(checks(report)["engine_revision"]["status"], status)

    def test_python_maximum_is_exclusive(self):
        profile = candidate()
        for version, expected in (([3, 10, 15], "mismatch"), ([3, 11, 0], "pass"),
                                  ([3, 12, 15], "pass"), ([3, 13, 0], "mismatch")):
            observed = snapshot(profile)
            observed["python_version"] = version
            with self.subTest(version=version):
                self.assertEqual(checks(evaluate_compatibility(profile, observed))["python"]["status"], expected)

    def test_snapshot_cannot_smuggle_hardware_validation_or_unknown_packages(self):
        profile = candidate()
        observed = snapshot(profile)
        observed["gpu_validated"] = True
        with self.assertRaises(ValueError):
            evaluate_compatibility(profile, observed)
        observed = snapshot(profile)
        observed["packages"]["unbound-package"] = "1.0.0"
        with self.assertRaises(ValueError):
            evaluate_compatibility(profile, observed)
        observed = snapshot(profile)
        observed["python_version"] = [3, True, 0]
        with self.assertRaises(ValueError):
            evaluate_compatibility(profile, observed)

    def test_inspector_only_reads_metadata_and_never_imports_torch_or_sglang(self):
        profile = candidate()
        imported = []
        original_import = __import__

        def guard_import(name, *args, **kwargs):
            imported.append(name)
            if name.split(".")[0] in {"torch", "sglang", "cuda", "flashinfer"}:
                raise AssertionError("GPU or engine package was imported")
            return original_import(name, *args, **kwargs)

        class Distribution:
            def __init__(self, name):
                self.version = profile["packages"][name]

            def read_text(self, name):
                if name != "direct_url.json":
                    raise AssertionError("unexpected distribution file")
                return json.dumps({"vcs_info": {"vcs": "git", "commit_id": "a" * 40}})

        with patch("specpilot.compatibility.metadata.distribution", side_effect=Distribution) as observed:
            with patch("builtins.__import__", side_effect=guard_import):
                result = inspect_runtime(profile)
        self.assertEqual(sorted(call.args[0] for call in observed.call_args_list), sorted(profile["packages"]))
        self.assertEqual(result["packages"], profile["packages"])
        self.assertEqual(result["engine_revision"], profile["engine"]["revision"])
        self.assertEqual(result["manifest_sha256"], manifest_sha256(profile))
        self.assertFalse({"torch", "sglang", "cuda", "flashinfer"} & set(imported))

    def test_malformed_vcs_metadata_cannot_be_upgraded_into_revision_evidence(self):
        profile = candidate()
        for malformed in (None, "{", "[]", '{"vcs_info":[]}',
                          '{"vcs_info":{"vcs":"git","commit_id":"main"}}',
                          '{"vcs_info":{"vcs":"hg","commit_id":"' + "a" * 40 + '"}}',
                          '{"vcs_info":{},"vcs_info":{}}'):
            class Distribution:
                version = "0.5.23"

                def read_text(self, name):
                    return malformed

            with self.subTest(malformed=malformed):
                with patch("specpilot.compatibility.metadata.distribution", return_value=Distribution()):
                    result = inspect_runtime(profile)
                self.assertIsNone(result["engine_revision"])

    def test_missing_distribution_is_reported_without_import_attempt(self):
        from importlib.metadata import PackageNotFoundError
        with patch("specpilot.compatibility.metadata.distribution", side_effect=PackageNotFoundError):
            result = inspect_runtime(candidate())
        self.assertEqual(result["packages"], {"sglang": None, "torch": None})
        self.assertIsNone(result["engine_revision"])


if __name__ == "__main__":
    unittest.main()
