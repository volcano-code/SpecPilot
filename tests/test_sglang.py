from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from specpilot.integrations.sglang import (
    ConfigError, build_launch_command, load_engine_config, probe_installed_api,
    server_info, smoke_http, validate_request_budget,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/engine_5090.json"


class EngineConfigTests(unittest.TestCase):
    def make_profile(self, **changes):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        value = json.loads(PROFILE.read_text())
        value["adaptive_config"] = str(ROOT / "configs/adaptive_5090.json")
        value.update(changes)
        path = Path(directory.name) / "profile.json"
        path.write_text(json.dumps(value))
        return path

    def test_modes_have_real_versioned_flags_and_token_relationship(self):
        target = build_launch_command(PROFILE, "target")
        self.assertNotIn("--speculative-algorithm", target)
        for step in (1, 3, 5):
            command = build_launch_command(PROFILE, "static", step=step)
            self.assertEqual(command[command.index("--speculative-num-draft-tokens") + 1], str(step + 1))
            self.assertNotIn("--speculative-adaptive", command)
        adaptive = build_launch_command(PROFILE, "adaptive")
        self.assertIn("--speculative-adaptive", adaptive)
        self.assertIn("--cuda-graph-bs-decode", adaptive)
        self.assertNotIn("--cuda-graph-bs", adaptive)
        self.assertNotIn("--cuda-graph-max-bs", adaptive)
        self.assertTrue(Path(adaptive[-1]).is_absolute())

    def test_profile_bounds_are_not_silently_changed(self):
        changes = [
            {"max_input_tokens": 4096}, {"eagle_topk": 2},
            {"candidate_steps": [1, 3, 7]}, {"candidate_steps": [1.0, 3, 5]},
            {"max_running_requests": True}, {"mem_fraction_static": float("nan")},
            {"cuda_graph_bs": [1, 4, 2, 8]}, {"cuda_graph_max_bs": 16},
            {"sglang_version": "0.5.21"}, {"unrecognized_flag": True},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ConfigError):
                load_engine_config(self.make_profile(**change))

    def test_only_static_mode_accepts_explicit_candidate_step(self):
        for mode, step in (("cost", None), ("target", 3), ("adaptive", 1),
                           ("static", 2), ("static", True)):
            with self.subTest(mode=mode, step=step), self.assertRaises(ConfigError):
                build_launch_command(PROFILE, mode, step)

    def test_disabled_graph_profile_is_explicit(self):
        path = self.make_profile(cuda_graph_backend="disabled", cuda_graph_bs=[], cuda_graph_max_bs=0)
        command = build_launch_command(path, "adaptive")
        self.assertNotIn("--cuda-graph-bs-decode", command)
        self.assertEqual(command[command.index("--cuda-graph-backend-decode") + 1], "disabled")

    def test_adaptive_candidates_and_duplicate_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "adaptive.json"
            bad.write_text('{"1":{"candidate_steps":[1,3,7]}}')
            with self.assertRaises(ConfigError):
                load_engine_config(self.make_profile(adaptive_config=str(bad)))
            bad.write_text('{"schema_version":1,"schema_version":1}')
            with self.assertRaisesRegex(ConfigError, "Duplicate JSON key"):
                load_engine_config(bad)

    def test_resident_token_pool_and_context_are_separate_limits(self):
        config = load_engine_config(PROFILE)
        validate_request_budget(config, 1024, 512, 8)
        with self.assertRaisesRegex(ConfigError, "token pool"):
            validate_request_budget(config, 3072, 512, 8)
        with self.assertRaisesRegex(ConfigError, "profile limits"):
            validate_request_budget(config, 4096, 512, 1)


PROTOCOL = '''
class AdaptiveSpecPolicy:
    @property
    def candidate_steps(self): ...
    def set_cuda_graph_bs(self, cuda_graph_bs): ...
    def get_steps_for_batch(self, batch_size): ...
    def on_verify_complete(self, num_correct_drafts_per_req, batch_size): ...
    def cuda_graph_bs_for_step(self, step): ...
'''


class ApiProbeTests(unittest.TestCase):
    def test_uninstalled_is_a_report_not_an_import_error(self):
        with patch("specpilot.integrations.sglang.importlib.metadata.version",
                   side_effect=importlib.metadata.PackageNotFoundError("sglang")):
            result = probe_installed_api()
        self.assertFalse(result["installed"])
        self.assertFalse(result["profile_source_compatible"])
        self.assertFalse(result["custom_policy_runtime_integrated"])

    def test_installed_source_is_checked_without_importing_cuda(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            protocol = root / "srt/speculative/adaptive_runtime_state.py"
            protocol.parent.mkdir(parents=True)
            protocol.write_text(PROTOCOL)
            fields = root / "srt/arg_groups/fields/exec_.py"
            fields.parent.mkdir(parents=True)
            fields.write_text("class ExecGraph:\n    cuda_graph_backend_decode: str\n"
                              "    cuda_graph_bs_decode: list\n    cuda_graph_max_bs_decode: int\n")
            with patch("specpilot.integrations.sglang.importlib.metadata.version", return_value="0.5.22"), \
                 patch("specpilot.integrations.sglang.importlib.util.find_spec",
                       return_value=SimpleNamespace(origin=str(root / "__init__.py"))):
                good = probe_installed_api()
                self.assertTrue(good["profile_source_compatible"])
                self.assertFalse(good["gpu_execution_verified"])
                protocol.write_text(PROTOCOL.replace("self, batch_size", "self, different_arg"))
                bad = probe_installed_api()
        self.assertFalse(bad["adaptive_protocol_matches"])
        self.assertTrue(bad["signature_issues"])


class _FixtureHandler(BaseHTTPRequestHandler):
    last_payload = None

    def log_message(self, *_args):
        pass

    def send_json(self, value, code=200):
        body = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/server_info":
            self.send_json({"version": "0.5.22", "server_args": {
                "model_path": "fixture", "api_key": "fixture-secret-must-not-copy",
                "spec": {"speculative_algorithm": "EAGLE3", "speculative_adaptive": True}}})
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        type(self).last_payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/completions":
            self.send_json({"error": "not found"}, 404)
            return
        self.send_json({"id": "fixture-id", "model": "specpilot-8b",
                        "choices": [{"text": " Paris.", "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}})


class HttpSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _FixtureHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_real_http_completion_and_provenance_without_secrets(self):
        result = smoke_http(self.url, "specpilot-8b")
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(_FixtureHandler.last_payload["max_tokens"], 16)
        self.assertEqual(result["server_info"]["observed_mode"], "adaptive_engine_policy_unattested")
        self.assertEqual(result["runtime_config"]["speculative_algorithm"], "EAGLE3")
        self.assertNotIn("fixture-secret-must-not-copy", json.dumps(result))
        self.assertFalse(result["performance_benchmark"])
        self.assertFalse(result["custom_cost_policy_verified"])

    def test_model_mismatch_and_network_failure_do_not_pass(self):
        result = smoke_http(self.url, "wrong-served-name")
        self.assertFalse(result["ok"])
        self.assertTrue(any("model differs" in e for e in result["errors"]))
        with patch("specpilot.integrations.sglang._http_json", side_effect=OSError("connection refused")):
            failed = smoke_http("http://127.0.0.1:1", "specpilot-8b", timeout_s=1)
        self.assertFalse(failed["ok"])
        self.assertEqual(len(failed["errors"]), 2)

    def test_legacy_endpoint_fallback_only_on_404(self):
        missing = HTTPError("http://fixture/server_info", 404, "missing", {}, None)
        with patch("specpilot.integrations.sglang._http_json", side_effect=[
            missing, {"version": "0.5.22", "speculative_algorithm": None}]) as get:
            result = server_info("http://fixture")
        self.assertEqual(get.call_count, 2)
        self.assertEqual(result["endpoint"], "/get_server_info")
        self.assertEqual(result["observed_mode"], "target")

    def test_url_credentials_and_invalid_timeout_are_rejected(self):
        with self.assertRaises(ValueError):
            smoke_http("http://secret:password@localhost:30000", "specpilot-8b")
        with self.assertRaises(ValueError):
            smoke_http(self.url, "specpilot-8b", timeout_s=float("nan"))


if __name__ == "__main__":
    unittest.main()
