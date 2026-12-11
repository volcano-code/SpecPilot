"""Cloud readiness requires evidence from the engine interpreter, not the CLI."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from specpilot import __version__
from specpilot.cloud_preflight import PROBE_MARKER, preflight
from specpilot.integrations.sglang import load_engine_config
from specpilot.launcher import BRIDGE_ENV

ROOT = Path(__file__).resolve().parents[1]
PROFILE = str(ROOT / "configs/engine_5090_bridge_smoke.json")
BRIDGE = str(ROOT / "configs/bridge_collect_step3.json")


def valid_probe() -> dict:
    return {
        "python_executable": "/opt/engine/bin/python3", "python_version": [3, 12, 1],
        "specpilot_version": __version__,
        "environment": {
            "os": {"system": "Linux"},
            "python": {"executable": "/opt/engine/bin/python3", "supported": True},
            "gpu_ready": True, "sglang_version": "0.5.22",
            "torch": {"status": "ok", "cuda_available": True,
                      "gpus": [{"index": 0, "name": "Fixture CUDA device",
                                "total_memory_bytes": 32 * 1024 ** 3}]},
        },
        "api_probe": {
            "installed": True, "version_matches_reference": True,
            "version": "0.5.22", "reference_version": "0.5.22",
            "launch_graph_fields_match": True, "adaptive_protocol_matches": True,
            "bridge_source_patch": {"state": "applied"},
        },
    }


def completed_probe(value: dict) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], 0, "package diagnostic line\n" + PROBE_MARKER
                                       + json.dumps(value) + "\n", "")


class CloudPreflightTests(unittest.TestCase):
    def run_probe(self, value=None, *, mode="adaptive", bridge=BRIDGE):
        with patch("specpilot.cloud_preflight.subprocess.run",
                   return_value=completed_probe(valid_probe() if value is None else value)):
            return preflight(PROFILE, mode=mode, bridge_config_path=bridge)

    def test_ready_is_only_a_prerequisite_claim(self):
        result = self.run_probe()
        self.assertTrue(result["ready"])
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["blockers"], [])
        self.assertTrue(all(check["passed"] for check in result["checks"]))
        for field in ("gpu_model_execution_verified", "sglang_kernels_verified",
                      "model_memory_fit_verified", "model_access_verified",
                      "dependencies_installed", "model_download_started"):
            self.assertFalse(result[field])
        self.assertEqual(result["environment"]["torch"]["gpus"][0]["total_memory_bytes"],
                         32 * 1024 ** 3)
        self.assertTrue(any("model_revision" in warning for warning in result["warnings"]))
        json.dumps(result, allow_nan=False)

    def test_exact_engine_interpreter_and_no_inherited_bridge(self):
        with tempfile.TemporaryDirectory(prefix="preflight args '") as temporary:
            config = load_engine_config(PROFILE)
            config["python_executable"] = "/opt/custom engine/python3"
            path = Path(temporary) / "engine.json"
            path.write_text(json.dumps(config))
            with patch.dict(os.environ, {BRIDGE_ENV: "unrelated.json", "HF_TOKEN": "secret-fixture"}), \
                    patch("specpilot.cloud_preflight.subprocess.run",
                          return_value=completed_probe(valid_probe())) as run:
                result = preflight(str(path), mode="target", workdir=temporary)
            self.assertTrue(result["ready"])
            arguments = run.call_args.args[0]
            self.assertEqual(arguments[0], config["python_executable"])
            self.assertEqual(arguments[-1], str(Path(temporary).resolve()))
            self.assertNotIn(temporary, arguments[2])
            self.assertNotIn(BRIDGE_ENV, run.call_args.kwargs["env"])
            self.assertLessEqual(run.call_args.kwargs["timeout"], 60)
            self.assertNotIn("shell", run.call_args.kwargs)
            self.assertNotIn("secret-fixture", json.dumps(result))

    def test_missing_torch_cuda_cannot_be_replaced_by_nvidia_smi(self):
        value = valid_probe()
        value["environment"]["gpu_ready"] = False
        value["environment"]["torch"] = {"status": "not_installed", "cuda_available": False, "gpus": []}
        value["environment"]["nvidia_smi"] = {"status": "ok", "gpus": [{"name": "RTX 5090"}]}
        result = self.run_probe(value)
        self.assertFalse(result["ready"])
        self.assertEqual(result["status"], "blocked")
        self.assertTrue(any(reason.startswith("cuda_visible:") for reason in result["blockers"]))

    def test_multiple_devices_must_be_explicitly_narrowed(self):
        value = valid_probe()
        devices = value["environment"]["torch"]["gpus"]
        devices.append(dict(devices[0], index=1))
        result = self.run_probe(value)
        self.assertFalse(result["ready"])
        self.assertTrue(any("observed 2" in reason and "CUDA_VISIBLE_DEVICES" in reason
                            for reason in result["blockers"]))

    def test_invalid_single_device_metadata_cannot_pass(self):
        for field, invalid in (("index", True), ("index", 1), ("name", ""),
                               ("total_memory_bytes", 0), ("total_memory_bytes", True)):
            with self.subTest(field=field, value=invalid):
                value = valid_probe()
                value["environment"]["torch"]["gpus"][0][field] = invalid
                result = self.run_probe(value)
                self.assertFalse(result["ready"])

    def test_python_os_and_diagnosed_interpreter_are_checked(self):
        cases = []
        value = valid_probe()
        value["python_version"] = [3, 10, 12]
        cases.append((value, "python_version:"))
        value = valid_probe()
        value["environment"]["os"]["system"] = "Darwin"
        cases.append((value, "linux_host:"))
        value = valid_probe()
        value["environment"]["python"]["executable"] = "/different/python3"
        cases.append((value, "environment_interpreter:"))
        for value, expected in cases:
            with self.subTest(expected=expected):
                result = self.run_probe(value)
                self.assertFalse(result["ready"])
                self.assertTrue(any(reason.startswith(expected) for reason in result["blockers"]))

    def test_different_specpilot_release_is_blocked(self):
        value = valid_probe()
        value["specpilot_version"] = "0.0.0"
        result = self.run_probe(value)
        self.assertFalse(result["ready"])
        self.assertTrue(any(reason.startswith("specpilot_version:") for reason in result["blockers"]))

    def test_exact_sglang_version_is_required_even_if_boolean_matches(self):
        for section, field in (("api_probe", "version"), ("api_probe", "reference_version"),
                               ("environment", "sglang_version")):
            with self.subTest(section=section, field=field):
                value = valid_probe()
                value[section][field] = "0.5.21"
                result = self.run_probe(value)
                self.assertFalse(result["ready"])
                self.assertTrue(any(reason.startswith("sglang_version:") for reason in result["blockers"]))

    def test_bridge_requires_applied_patch_and_adaptive_protocol(self):
        for field, invalid in (("bridge_source_patch", {"state": "clean"}),
                               ("adaptive_protocol_matches", False),
                               ("launch_graph_fields_match", False)):
            with self.subTest(field=field):
                value = valid_probe()
                value["api_probe"][field] = invalid
                self.assertFalse(self.run_probe(value)["ready"])

    def test_target_does_not_require_adaptive_protocol_or_patch(self):
        value = valid_probe()
        value["api_probe"].update(adaptive_protocol_matches=False, bridge_source_patch={"state": "clean"})
        result = self.run_probe(value, mode="target", bridge=None)
        self.assertTrue(result["ready"])
        self.assertIsNone(result["bridge_mode"])

    def test_timeout_missing_executable_and_exit_failure_are_blocked(self):
        failures = (subprocess.TimeoutExpired("python3", 50), FileNotFoundError("python3"))
        for failure in failures:
            with self.subTest(failure=type(failure).__name__), \
                    patch("specpilot.cloud_preflight.subprocess.run", side_effect=failure):
                result = preflight(PROFILE, mode="target")
                self.assertFalse(result["ready"])
                self.assertIsNone(result["environment"])
        with patch("specpilot.cloud_preflight.subprocess.run", return_value=
                   subprocess.CompletedProcess([], 17, "private-output", "HF_TOKEN=secret-fixture")):
            result = preflight(PROFILE, mode="target")
            self.assertFalse(result["ready"])
            self.assertEqual(result["probe_exit_code"], 17)
            self.assertNotIn("secret-fixture", json.dumps(result))
            self.assertNotIn("private-output", json.dumps(result))

    def test_ambiguous_and_nonfinite_probe_results_are_blocked(self):
        payload = json.dumps(valid_probe())
        outputs = ("{}", PROBE_MARKER + "[]", PROBE_MARKER + "invalid-json",
                   PROBE_MARKER + payload + "\n" + PROBE_MARKER + payload,
                   PROBE_MARKER + '{"python_version": NaN}',
                   PROBE_MARKER + '{"python_version":[3,12,0],"python_executable":"a","python_executable":"b"}')
        for output in outputs:
            with self.subTest(output=output[:80]), patch("specpilot.cloud_preflight.subprocess.run",
                    return_value=subprocess.CompletedProcess([], 0, output, "")):
                result = preflight(PROFILE, mode="target")
                self.assertFalse(result["ready"])
                self.assertIsNone(result["environment"])

    def test_incomplete_diagnostics_cannot_be_ready(self):
        value = valid_probe()
        value.update(probe_error_type="ImportError", environment=None, api_probe=None)
        result = self.run_probe(value)
        self.assertFalse(result["ready"])
        self.assertTrue(any(reason.startswith("engine_interpreter_probe:") for reason in result["blockers"]))

    def test_invalid_inputs_fail_without_a_probe(self):
        with patch("specpilot.cloud_preflight.subprocess.run") as run:
            with self.assertRaises(ValueError):
                preflight(PROFILE, mode="other")
            with self.assertRaises(ValueError):
                preflight(PROFILE, mode="target", bridge_config_path=BRIDGE)
            with self.assertRaises(ValueError):
                preflight(PROFILE, mode="target", workdir="/nonexistent-cloud-preflight-fixture")
            run.assert_not_called()

    def test_pinned_revisions_remove_only_revision_warnings(self):
        with tempfile.TemporaryDirectory() as directory:
            config = load_engine_config(PROFILE)
            config.update(model_revision="a" * 40, draft_model_revision="b" * 64)
            path = Path(directory) / "engine.json"
            path.write_text(json.dumps(config))
            with patch("specpilot.cloud_preflight.subprocess.run", return_value=completed_probe(valid_probe())):
                result = preflight(str(path), mode="adaptive", bridge_config_path=BRIDGE)
            self.assertTrue(result["ready"])
            self.assertFalse(any("revision" in warning for warning in result["warnings"]))
            self.assertFalse(result["model_access_verified"])


if __name__ == "__main__":
    unittest.main()
