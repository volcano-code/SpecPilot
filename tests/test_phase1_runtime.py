"""CPU-only tests for the modern Target-only adapter; no model or GPU is launched."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.phase1_runtime import build_target_command, preflight_target

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/phase1_compatibility_manifest.json"


class Phase1RuntimeTests(unittest.TestCase):
    def test_builds_official_single_request_target_only_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            model.mkdir()
            argv = build_target_command(str(MANIFEST), str(model), port=31001)
            self.assertEqual(argv[1:3], ["-m", "sglang.launch_server"])
            self.assertIn("--trust-remote-code", argv)
            self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], "fp8_e4m3")
            self.assertEqual(argv[argv.index("--max-running-requests") + 1], "1")
            self.assertEqual(argv[argv.index("--cuda-graph-max-bs-decode") + 1], "1")
            self.assertEqual(argv[argv.index("--port") + 1], "31001")

    def test_refuses_remote_or_missing_model_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "local directory"):
                build_target_command(str(MANIFEST), "nvidia/Qwen3.8-27B-NVFP4")
            with self.assertRaisesRegex(ValueError, "local directory"):
                build_target_command(str(MANIFEST), str(Path(tmp) / "missing"))

    def test_refuses_invalid_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            model.mkdir()
            with self.assertRaisesRegex(ValueError, "port"):
                build_target_command(str(MANIFEST), str(model), port=0)

    def test_preflight_blocks_when_packages_do_not_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            with patch("specpilot.phase1_runtime._distribution_version", return_value=None):
                result = preflight_target(str(MANIFEST), str(model), probe_gpu=False)
            self.assertFalse(result["ready"])
            self.assertFalse(result["model_execution_verified"])
            self.assertFalse(result["performance_claims_allowed"])

    def test_preflight_can_pass_with_mocked_exact_host_evidence(self):
        fake_gpu = {"torch": {"cuda_available": True, "gpus": [{
            "name": "NVIDIA GeForce RTX 5090 D", "compute_capability": [12, 0],
            "total_memory_bytes": 32_000_000_000}]}}
        versions = {"sglang": "0.5.23", "torch": "2.14.1", "transformers": "5.19.0",
                    "tokenizers": "0.23.2", "flashinfer-python": "0.7.2",
                    "sglang-kernel": "0.4.10", "torchaudio": "2.11.0"}
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            with patch("specpilot.phase1_runtime._distribution_version",
                       side_effect=lambda name: versions.get(name)), \
                 patch("specpilot.environment.diagnose", return_value=fake_gpu):
                result = preflight_target(str(MANIFEST), str(model), probe_gpu=True)
            self.assertTrue(result["ready"])
            self.assertFalse(result["model_execution_verified"])
            self.assertFalse(result["performance_claims_allowed"])


if __name__ == "__main__":
    unittest.main()
