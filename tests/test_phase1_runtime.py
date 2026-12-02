"""CPU contracts for the modern adapter; fixtures never qualify GPU execution."""
import copy
import json
import os
from pathlib import Path
import signal
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

from specpilot.phase1_runtime import (
    _interrupts, _runtime_environment, build_target_command, preflight_target, run_target_server,
)
from specpilot.phase1_process import start_owned_process, stop_owned_process

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/phase1_compatibility_manifest.json"
PROFILE = json.loads(MANIFEST.read_text())
VERSIONS = PROFILE["packages"]
FAKE_GPU = {"torch": {"cuda_available": True, "gpus": [{
    "name": "NVIDIA GeForce RTX 5090 D", "compute_capability": [12, 0],
    "total_memory_bytes": 32_000_000_000}]}}


def stage_layout(model):
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "fixture", "architectures": ["Fixture"]}))
    (model / "tokenizer_config.json").write_text('{"tokenizer_class":"Fixture"}')
    (model / "tokenizer.json").write_text('{"model":{"type":"BPE"}}')
    (model / "model.safetensors").write_bytes(b"fixture layout, not weights")


class Phase1RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "model"
        stage_layout(self.model)

    def manifest(self, change):
        value = copy.deepcopy(PROFILE)
        change(value)
        path = self.root / "manifest.json"
        path.write_text(json.dumps(value))
        return str(path)

    def test_builds_bound_single_request_argv_with_explicit_dtypes_and_graphs(self):
        argv = build_target_command(str(MANIFEST), str(self.model), port=31001)
        self.assertEqual(argv[0], sys.executable)
        self.assertEqual(argv[1:3], ["-m", "sglang.launch_server"])
        self.assertIn("--trust-remote-code", argv)
        for flag, expected in {
            "--model-path": str(self.model), "--served-model-name": "specpilot-target-only",
            "--dtype": "bfloat16", "--kv-cache-dtype": "fp8_e4m3", "--mamba-ssm-dtype": "float32",
            "--max-running-requests": "1", "--cuda-graph-max-bs-decode": "1",
            "--cuda-graph-backend-decode": "full", "--cuda-graph-backend-prefill": "disabled",
            "--context-length": "4096", "--chunked-prefill-size": "512", "--port": "31001",
        }.items():
            self.assertEqual(argv[argv.index(flag) + 1], expected)
        self.assertNotIn("--speculative-algorithm", argv)

    def test_manifest_ssm_dtype_is_not_silently_ignored(self):
        manifest = self.manifest(lambda p: p["execution"].update(ssm_dtype="bfloat16"))
        argv = build_target_command(manifest, str(self.model))
        self.assertEqual(argv[argv.index("--mamba-ssm-dtype") + 1], "bfloat16")

    def test_refuses_remote_or_missing_model_directory(self):
        for path in ("nvidia/Qwen3.8-27B-NVFP4", str(self.root / "missing")):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "local directory"):
                build_target_command(str(MANIFEST), path)

    def test_only_explicit_ipv4_loopback_is_accepted(self):
        for host in ("localhost", "0.0.0.0", "::1", "example.com", "127.0.0.2", "127.0.0.1/path"):
            with self.subTest(host=host), self.assertRaisesRegex(ValueError, "127.0.0.1"):
                build_target_command(str(MANIFEST), str(self.model), host=host)

    def test_refuses_invalid_ports(self):
        for port in (0, 65536, True, "30000", 3.5):
            with self.subTest(port=port), self.assertRaisesRegex(ValueError, "port"):
                build_target_command(str(MANIFEST), str(self.model), port=port)

    def test_other_venv_symlink_to_same_binary_is_not_current_interpreter(self):
        other = self.root / "python"
        other.symlink_to(Path(sys.executable).resolve())
        with self.assertRaisesRegex(ValueError, "current interpreter"):
            build_target_command(str(MANIFEST), str(self.model), python_executable=str(other))
        with self.assertRaisesRegex(ValueError, "current interpreter"):
            preflight_target(str(MANIFEST), str(self.model), python_executable=str(other), probe_gpu=False)

    def test_unsupported_profile_identity_is_rejected(self):
        changes = [lambda p: p["engine"].update(revision="a" * 40),
                   lambda p: p["model"].update(revision="b" * 40),
                   lambda p: p["packages"].pop("flashinfer-python"),
                   lambda p: p["hardware"].update(gpu_name="unverified GPU"),
                   lambda p: p["execution"].update(dtype="float16"),
                   lambda p: p["execution"].update(cuda_graph=False, cuda_graph_max_bs_decode=0)]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_target_command(self.manifest(change), str(self.model))

    def test_mtp_stays_separate(self):
        with self.assertRaisesRegex(ValueError, "target_only"):
            build_target_command(str(ROOT / "configs/phase1_mtp_manifest.json"), str(self.model))

    def test_preflight_blocks_when_packages_do_not_match(self):
        with patch("specpilot.phase1_runtime._distribution_version", return_value=None):
            result = preflight_target(str(MANIFEST), str(self.model), probe_gpu=False)
        self.assertFalse(result["ready"])
        self.assertFalse(result["cpu_checks_passed"])
        self.assertFalse(result["model_execution_verified"])

    def test_nonempty_directory_with_empty_config_is_not_ready(self):
        (self.model / "config.json").write_text("{}")
        with patch("specpilot.phase1_runtime._distribution_version", side_effect=VERSIONS.get), \
             patch("specpilot.environment.diagnose", return_value=FAKE_GPU):
            result = preflight_target(str(MANIFEST), str(self.model))
        self.assertFalse(result["ready"])
        self.assertFalse(result["asset_layout_verified"])

    def test_skipping_gpu_can_only_pass_cpu_checks(self):
        with patch("specpilot.phase1_runtime._distribution_version", side_effect=VERSIONS.get), \
             patch("specpilot.environment.diagnose") as diagnose:
            result = preflight_target(str(MANIFEST), str(self.model), probe_gpu=False)
        diagnose.assert_not_called()
        self.assertTrue(result["cpu_checks_passed"])
        self.assertFalse(result["gpu_probe_performed"])
        self.assertFalse(result["ready"])
        self.assertEqual(result["status"], "blocked")

    def test_prerequisites_do_not_attest_source_model_or_gpu_execution(self):
        with patch("specpilot.phase1_runtime._distribution_version", side_effect=VERSIONS.get), \
             patch("specpilot.environment.diagnose", return_value=FAKE_GPU):
            result = preflight_target(str(MANIFEST), str(self.model))
        self.assertTrue(result["ready"])
        self.assertEqual(result["status"], "ready_for_smoke")
        for key in ("source_integrity_verified", "model_bytes_verified", "model_revision_verified",
                    "gpu_execution_verified", "model_execution_verified", "performance_claims_allowed"):
            self.assertFalse(result[key], key)

    def test_wrong_gpu_or_multiple_visible_gpus_block_preflight(self):
        for devices in ([], [FAKE_GPU["torch"]["gpus"][0]] * 2,
                        [{"name": "other", "compute_capability": [12, 0], "total_memory_bytes": 32_000_000_000}]):
            with self.subTest(devices=devices), \
                 patch("specpilot.phase1_runtime._distribution_version", side_effect=VERSIONS.get), \
                 patch("specpilot.environment.diagnose", return_value={"torch": {"cuda_available": True, "gpus": devices}}):
                self.assertFalse(preflight_target(str(MANIFEST), str(self.model))["ready"])

    def test_child_environment_blocks_ambient_engine_overrides_and_enforces_hf_offline(self):
        with patch.dict(os.environ, {"SGLANG_CONFIG": "secret", "SPECPILOT_BRIDGE_CONFIG": "secret",
                                     "HF_HUB_OFFLINE": "0", "CUDA_VISIBLE_DEVICES": "0"}):
            environment, evidence = _runtime_environment()
        self.assertNotIn("SGLANG_CONFIG", environment)
        self.assertNotIn("SPECPILOT_BRIDGE_CONFIG", environment)
        self.assertEqual(environment["HF_HUB_OFFLINE"], "1")
        self.assertEqual(environment["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "0")
        self.assertNotIn("secret", json.dumps(evidence))

    def test_invalid_timeout_does_not_create_output_or_launch(self):
        for value in (float("inf"), float("nan"), 0, -1, True, "1", 3601):
            with self.subTest(value=value), self.assertRaises(ValueError):
                run_target_server(str(MANIFEST), str(self.model), str(self.root / "run"), startup_timeout_s=value)
        self.assertFalse((self.root / "run").exists())

    def test_preflight_exception_retains_initial_evidence(self):
        output = self.root / "run"
        with patch("specpilot.phase1_runtime._preflight_profile", side_effect=PermissionError), \
             patch("specpilot.phase1_runtime.start_owned_process") as launch:
            result = run_target_server(str(MANIFEST), str(self.model), str(output))
        launch.assert_not_called()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error_type"], "PermissionError")
        self.assertEqual(json.loads((output / "run.json").read_text()), result)
        self.assertTrue((output / "profile.json").is_file())

    def test_invalid_manifest_retains_failed_run_evidence(self):
        invalid = self.root / "invalid.json"
        invalid.write_text("{}")
        output = self.root / "run"
        result = run_target_server(str(invalid), str(self.model), str(output))
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["passed"])
        self.assertEqual(json.loads((output / "run.json").read_text()), result)

    def test_existing_output_is_never_reused(self):
        output = self.root / "run"
        output.mkdir()
        (output / "keep.txt").write_text("old evidence")
        with self.assertRaises(FileExistsError):
            run_target_server(str(MANIFEST), str(self.model), str(output))
        self.assertEqual((output / "keep.txt").read_text(), "old evidence")

    def test_output_cannot_mutate_model_directory(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            run_target_server(str(MANIFEST), str(self.model), str(self.model / "run"))
        self.assertFalse((self.model / "run").exists())

    def test_sigterm_during_cleanup_is_deferred_and_handlers_restored(self):
        original = signal.getsignal(signal.SIGTERM)
        with _interrupts() as state:
            state["cleaning"] = True
            os.kill(os.getpid(), signal.SIGTERM)
            self.assertEqual(state["signal"], signal.SIGTERM)
        self.assertEqual(signal.getsignal(signal.SIGTERM), original)

    def test_sigterm_during_launch_handoff_cannot_orphan_the_new_process(self):
        launched = []

        def launch_then_interrupt(*args, **kwargs):
            child = start_owned_process(*args, **kwargs)
            launched.append(child)
            os.kill(os.getpid(), signal.SIGTERM)
            return child

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        try:
            with patch("specpilot.phase1_runtime._preflight_profile", return_value={"ready": True}), \
                 patch("specpilot.phase1_runtime._build_command", return_value=[sys.executable, "-c", "import time; time.sleep(10)"]), \
                 patch("specpilot.phase1_runtime.start_owned_process", side_effect=launch_then_interrupt):
                result = run_target_server(str(MANIFEST), str(self.model), str(self.root / "run"),
                                           port=port, shutdown_timeout_s=0.2)
            self.assertEqual(result["status"], "interrupted")
            self.assertEqual(result["exit_code"], 143)
            self.assertTrue(result["shutdown"]["clean"])
            self.assertIsNotNone(launched[0].poll())
        finally:
            for child in launched:
                stop_owned_process(child, 0.2)


if __name__ == "__main__":
    unittest.main()
