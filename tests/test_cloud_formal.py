"""Formal runner contracts on CPU protocol fixtures; never GPU evidence.

The HTTP integration path deliberately substitutes its launcher and process
ownership checks. Its source label says CPU fixture, and every artifact lives
in a temporary directory. The fixture-execution prohibition itself is tested
through the real formal preflight path, without overriding that gate.
"""

import hashlib
import json
from pathlib import Path
import socket
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import tempfile

from specpilot.bridge_config import load_bridge_config
from specpilot.cloud import _verify_formal_server, load_job, preflight_job, prepare_job, run_job
from specpilot.integrations.sglang import load_engine_config, server_info
from specpilot.io import read_json, write_json
from specpilot.observer import RoundObserver
from specpilot.trace import write_trace
from tests import test_cloud as cloud_fixtures
from tests.test_cloud import _server
from tests.test_cloud_preflight import completed_probe, valid_probe
from tests.test_observer import record


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/engine_5090_bridge_smoke.json"
BRIDGE = ROOT / "configs/bridge_collect_step3.json"
DATASET_HASH = "d" * 64
TOKENIZER_VERSIONS = {"transformers": "4.56.1-test-fixture", "tokenizers": "0.22.0-test-fixture"}


class CloudFormalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sequence = 0

    def execution(self, **updates):
        value = {"max_workers": 3, "slo": {"ttft_s": 1.75, "gap_s": 0.6},
                 "warmup_requests": 2, "timeout_s": 2.0, "expected_patch_state": "applied",
                 "dataset_manifest_sha256": DATASET_HASH,
                 "tokenizer_versions": dict(TOKENIZER_VERSIONS), "fixture": False}
        value.update(updates)
        return value

    def rows(self, count=3, *, split="test"):
        return [{"request_id": f"cpu-protocol-fixture-{index}", "arrival_s": 0.0,
                 "prompt": f"CPU protocol test prompt number {index}", "max_tokens": 8,
                 "temperature": 0.0, "split": split,
                 "metadata": {"source": "cpu_protocol_test_fixture", "test_fixture": True,
                              "input_tokens": 16, "dataset_manifest_sha256": DATASET_HASH}}
                for index in range(count)]

    def prepare(self, *, count=3, rows=None, execution=None, config_updates=None,
                mode="target", bridge=False, smoke=False):
        self.sequence += 1
        config = load_engine_config(PROFILE)
        config.update(model_revision="a" * 40, draft_model_revision="b" * 64)
        config.update(config_updates or {})
        config_path = self.root / f"engine-{self.sequence}.json"
        write_json(config_path, config)
        trace_path = self.root / f"trace-{self.sequence}.jsonl"
        write_trace(trace_path, rows if rows is not None else self.rows(count, split="train" if bridge else "test"))
        return Path(prepare_job(str(config_path), str(self.root / f"job-{self.sequence}"),
                                mode=mode, step=3 if mode == "static" else None,
                                bridge_config_path=str(BRIDGE) if bridge else None,
                                trace_path=str(trace_path),
                                execution=None if smoke else (execution if execution is not None else self.execution()))["job_path"])

    def available_port(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            return probe.getsockname()[1]

    def probe(self, job, *, patch_state="applied", versions=None):
        value = valid_probe()
        value["api_probe"]["bridge_source_patch"]["state"] = patch_state
        value["tokenizer_versions"] = dict(TOKENIZER_VERSIONS) if versions is None else versions
        with patch("specpilot.cloud_preflight.subprocess.run", return_value=completed_probe(value)):
            return preflight_job(job)

    def formal_info(self, config, mode="target", step=None):
        info = {key: config[key] for key in (
            "dtype", "kv_cache_dtype", "context_length", "max_total_tokens",
            "max_running_requests", "mem_fraction_static", "chunked_prefill_size", "disable_overlap_schedule")}
        info.update(version=config["sglang_version"], model_path=config["model_path"],
                    served_model_name=config["served_model_name"], revision=config["model_revision"],
                    speculative_draft_model_revision=config["draft_model_revision"],
                    attention_backend="cpu_protocol_fixture", speculative_adaptive=mode == "adaptive",
                    speculative_algorithm=None if mode == "target" else "EAGLE3",
                    speculative_draft_model_path=config["draft_model_path"],
                    speculative_num_steps=step if step is not None else config["initial_steps"],
                    cuda_graph_backend_decode=config["cuda_graph_backend"],
                    cuda_graph_bs_decode=config["cuda_graph_bs"],
                    cuda_graph_max_bs_decode=config["cuda_graph_max_bs"],
                    disable_cuda_graph_padding=False,
                    tp_size=config["tensor_parallel_size"])
        return info

    def formal_fake_launch(self, *, seen, change_info=None, incomplete=False, warmup_observations=None):
        def launch(config_path, mode, output_dir, *, step=None, bridge_config_path=None, supervisor=None):
            config = load_engine_config(config_path)
            info = self.formal_info(config, mode, step)
            bridge = load_bridge_config(bridge_config_path) if bridge_config_path else None
            observer = None
            count, acknowledged = 0, False
            observer_lock = threading.Lock()
            if bridge:
                observer = RoundObserver(bridge["output_dir"], {
                    "source": "engine", "test_fixture": True, "config": bridge,
                    "capabilities": {"load_format": "auto", "draft_load_format": "auto", "simulate_accept_length": 0}},
                    flush_every=1)

            def observe_stream():
                nonlocal count, acknowledged
                armed = bridge is not None and (Path(bridge["output_dir"]) / "START.json").exists()
                if warmup_observations is not None:
                    warmup_observations.append(armed)
                if not observer or not armed:
                    return
                marker = read_json(Path(bridge["output_dir"]) / "START.json")
                self.assertEqual(marker["run_id"], bridge["run_id"])
                if not acknowledged:
                    observer.audit({"event": "capture_started", "source": "engine", "run_id": bridge["run_id"]})
                    acknowledged = True
                observer.submit(record(count, source="engine", run_id=bridge["run_id"],
                                       step=bridge["fixed_step"], split=bridge["split"]))
                count += 1

            def on_stream():
                with observer_lock:
                    observe_stream()

            process = SimpleNamespace(pid=12004, returncode=None, poll=lambda: None)
            try:
                with _server(config["port"], info, seen=seen, change_info=change_info,
                             on_stream=on_stream, incomplete=incomplete):
                    supervisor(process)
            finally:
                if observer:
                    observer.audit({"event": "bridge_summary", "source": "engine", "disabled": False,
                                    "counters": {"rows_enqueued": count, "rows_excluded": 0,
                                                 "round_aborts": 0, "observer_errors": 0, "observer_drops": 0,
                                                 "decode_started": count, "decode_committed": count}})
                    observer.close()
                write_json(Path(output_dir) / "launch.json", {
                    "exit_code": 0, "log_relay_complete": True, "test_fixture": True,
                    "shutdown": {"method": "cpu_fixture_cleanup", "forced_group_kill": False,
                                 "graceful_requested": True}, "gpu_execution_verified": False})
            return 0
        return launch

    def run_cpu_protocol(self, *, bridge=False, change_info=None, incomplete=False):
        job = self.prepare(mode="adaptive" if bridge else "target", bridge=bridge,
                           config_updates={"port": self.available_port()})
        destination, seen, warmups = self.root / f"run-{self.sequence}", [], []
        with patch("specpilot.cloud.preflight_job", return_value={"ready": True, "test_fixture": True}), \
                patch("specpilot.cloud.assert_listener_owned", return_value={"verified": True, "test_fixture": True}), \
                patch("specpilot.cloud.launch_engine", side_effect=self.formal_fake_launch(
                    seen=seen, change_info=change_info, incomplete=incomplete, warmup_observations=warmups)):
            result = run_job(job, destination, startup_timeout_s=2, request_timeout_s=2)
        cloud_fixtures.CloudJobTests.assert_index(self, destination)
        self.assertFalse(result["gpu_model_execution_verified"])
        self.assertFalse(result["performance_speedup_measured"])
        return result, destination, seen, warmups

    def test_formal_accepts_257_requests_while_smoke_limit_is_unchanged(self):
        job = self.prepare(count=257)
        loaded = load_job(job)
        self.assertEqual(len(loaded["rows"]), 257)
        self.assertEqual(loaded["manifest"]["scope"], "formal_experiment")
        self.assertEqual(loaded["manifest"]["execution"], self.execution())
        with self.assertRaisesRegex(ValueError, "256 requests"):
            self.prepare(count=257, smoke=True)
        smoke = load_job(self.prepare(count=3, smoke=True))
        self.assertEqual(smoke["manifest"]["scope"], "functional_smoke")
        self.assertNotIn("execution", smoke["manifest"])

    def test_formal_arrival_horizon_is_distinct_from_smoke(self):
        rows = self.rows()
        rows[-1]["arrival_s"] = 301.0
        self.assertEqual(len(load_job(self.prepare(rows=rows))["rows"]), 3)
        with self.assertRaisesRegex(ValueError, "300 seconds"):
            self.prepare(rows=rows, smoke=True)
        rows[-1]["arrival_s"] = 3600.001
        with self.assertRaisesRegex(ValueError, "3600 seconds"):
            self.prepare(rows=rows)
        with self.assertRaisesRegex(ValueError, "10000 requests"):
            self.prepare(count=10001)

    def test_formal_requires_explicit_tokenized_trace(self):
        config = load_engine_config(PROFILE)
        config.update(model_revision="a" * 40, draft_model_revision="b" * 40)
        path = write_json(self.root / "source.json", config)
        with self.assertRaisesRegex(ValueError, "prepared, tokenized trace"):
            prepare_job(str(path), str(self.root / "no-trace"), mode="target", execution=self.execution())
        self.assertFalse((self.root / "no-trace").exists())

    def test_execution_schema_and_numerical_bounds_are_enforced(self):
        cases = [
            ("max_workers", 0), ("max_workers", 257), ("max_workers", True),
            ("warmup_requests", 0), ("warmup_requests", 257), ("warmup_requests", 1.5),
            ("timeout_s", 0), ("timeout_s", 601), ("timeout_s", True),
            ("expected_patch_state", "unknown"), ("dataset_manifest_sha256", "main"),
            ("fixture", "false"), ("tokenizer_versions", {}),
            ("tokenizer_versions", {"transformers": None, "tokenizers": "0.22"}),
            ("slo", {"ttft_s": -1, "gap_s": 0.2}),
            ("slo", {"ttft_s": 1, "gap_s": float("nan")}),
            ("slo", {"ttft_s": True, "gap_s": 0.2}),
            ("slo", {"ttft_s": 1}),
        ]
        for key, value in cases:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.prepare(execution=self.execution(**{key: value}))
        invalid = self.execution(extra_field=1)
        with self.assertRaisesRegex(ValueError, "schema"):
            self.prepare(execution=invalid)

    def test_immutable_target_and_draft_pins_and_nonoverlap_are_required(self):
        for key in ("model_revision", "draft_model_revision"):
            for invalid in (None, "main", "a" * 39, "A" * 40):
                with self.subTest(key=key, invalid=invalid), self.assertRaisesRegex(ValueError, "immutable"):
                    self.prepare(config_updates={key: invalid})
        with self.assertRaisesRegex(ValueError, "non-overlap"):
            self.prepare(config_updates={"disable_overlap_schedule": False})

    def test_input_tokens_output_budget_and_dataset_identity_are_checked(self):
        for tokens in (None, 0, True, 1025, 2.5):
            rows = self.rows()
            rows[0]["metadata"]["input_tokens"] = tokens
            with self.subTest(tokens=tokens), self.assertRaisesRegex(ValueError, "input_tokens"):
                self.prepare(rows=rows)
        rows = self.rows()
        rows[0]["metadata"]["dataset_manifest_sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "dataset identity"):
            self.prepare(rows=rows)
        rows = self.rows()
        rows[0]["max_tokens"] = 257
        with self.assertRaisesRegex(ValueError, "output budget"):
            self.prepare(rows=rows)
        rows = self.rows()
        rows[0]["temperature"] = 0.1
        with self.assertRaisesRegex(ValueError, "greedy"):
            self.prepare(rows=rows)

    def test_real_source_must_be_declared_and_nonempty(self):
        for source in (None, "fixture", "unspecified", "", "  "):
            rows = self.rows()
            rows[0]["metadata"]["source"] = source
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "sources"):
                self.prepare(rows=rows)

    def test_warmup_contract_cannot_silently_truncate(self):
        with self.assertRaisesRegex(ValueError, "warmup"):
            self.prepare(count=3, execution=self.execution(warmup_requests=4))

    def test_load_revalidates_formal_execution_instead_of_trusting_prepared_manifest(self):
        job = self.prepare()
        data = read_json(job)
        data["execution"]["max_workers"] = 0
        write_json(job, data)
        with self.assertRaisesRegex(ValueError, "max_workers"):
            load_job(job)

    def test_target_formal_source_state_and_tokenizer_versions_are_gated(self):
        job = self.prepare()
        self.assertTrue(self.probe(job)["ready"])
        wrong_state = self.probe(job, patch_state="clean")
        self.assertFalse(wrong_state["ready"])
        self.assertTrue(any(item.startswith("formal_source_state:") for item in wrong_state["blockers"]))
        wrong_tokens = self.probe(job, versions={"transformers": "different", "tokenizers": TOKENIZER_VERSIONS["tokenizers"]})
        self.assertFalse(wrong_tokens["ready"])
        self.assertTrue(any(item.startswith("formal_tokenizer:") for item in wrong_tokens["blockers"]))
        self.assertFalse(self.probe(job, versions={})["ready"])
        clean_job = self.prepare(execution=self.execution(expected_patch_state="clean"))
        self.assertTrue(self.probe(clean_job, patch_state="clean")["ready"])

    def test_formal_fixture_is_blocked_without_launch_even_if_cuda_probe_ready(self):
        rows = self.rows()
        for row in rows:
            row["metadata"]["source"] = "fixture"
        job = self.prepare(rows=rows, execution=self.execution(fixture=True))
        value = valid_probe()
        value["tokenizer_versions"] = TOKENIZER_VERSIONS
        destination = self.root / "fixture-must-not-execute"
        with patch("specpilot.cloud_preflight.subprocess.run", return_value=completed_probe(value)), \
                patch("specpilot.cloud.launch_engine") as launch:
            result = run_job(job, destination, request_timeout_s=2)
        launch.assert_not_called()
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(result["engine_process_started"])
        self.assertTrue(any(item.startswith("formal_dataset:") for item in read_json(destination / "preflight.json")["blockers"]))
        cloud_fixtures.CloudJobTests.assert_index(self, destination)

    def test_frozen_request_timeout_is_not_overridden_by_run_flag(self):
        job = self.prepare()
        destination = self.root / "timeout-mismatch"
        with patch("specpilot.cloud.preflight_job") as preflight, patch("specpilot.cloud.launch_engine") as launch:
            with self.assertRaisesRegex(ValueError, "frozen job contract"):
                run_job(job, destination, request_timeout_s=3)
            preflight.assert_not_called()
            launch.assert_not_called()
        self.assertFalse(destination.exists())

    def test_http_integration_uses_frozen_workers_slo_and_representative_warmup(self):
        result, destination, seen, _ = self.run_cpu_protocol()
        self.assertEqual(result["status"], "passed", result["error"])
        self.assertEqual(result["scope"], "single_host_formal_experiment")
        warmup = read_json(destination / "warmup_requests/metadata.json")
        measured = read_json(destination / "requests/metadata.json")
        self.assertEqual(warmup["offered"], 2)
        self.assertEqual(measured["offered"], 3)
        for metadata in (warmup, measured):
            self.assertEqual(metadata["max_workers"], 3)
            self.assertEqual(metadata["slo"], self.execution()["slo"])
            self.assertEqual(metadata["timeout_s"], 2)
        streams = [body for method, _, body in seen if method == "POST" and body.get("stream")]
        self.assertEqual(len(streams), 5)
        self.assertEqual({body["prompt"] for body in streams[:2]}, {row["prompt"] for row in self.rows()[:2]})
        expected_hash = hashlib.sha256((destination / "job/trace.jsonl").read_bytes()).hexdigest()
        self.assertEqual(measured["trace_sha256"], expected_hash)
        self.assertNotEqual(warmup["trace_sha256"], expected_hash)

    def test_capture_is_armed_only_after_all_representative_warmup(self):
        result, destination, _, warmups = self.run_cpu_protocol(bridge=True)
        self.assertEqual(result["status"], "passed", result["error"])
        self.assertEqual(warmups, [False, False, True, True, True])
        audit = read_json(destination / "capture_audit.json")
        self.assertEqual(audit["complete_rows"], 3)
        self.assertTrue(audit["valid"])

    def test_incomplete_representative_warmup_prevents_measurement(self):
        result, destination, _, _ = self.run_cpu_protocol(incomplete=True)
        self.assertEqual(result["status"], "failed")
        self.assertIn("warmup was incomplete", result["error"])
        self.assertTrue((destination / "warmup_requests/requests.jsonl").exists())
        self.assertFalse((destination / "requests").exists())

    def test_runtime_profile_mismatch_is_rejected_before_any_inference(self):
        for field, bad in (("revision", "c" * 40), ("context_length", 2047), ("attention_backend", None)):
            def change(info, count, field=field, bad=bad):
                info[field] = bad
            with self.subTest(field=field):
                result, _, seen, _ = self.run_cpu_protocol(change_info=change)
                self.assertEqual(result["status"], "failed")
                self.assertFalse(any(method == "POST" for method, _, _ in seen))

    def test_runtime_profile_drift_during_smoke_is_rejected(self):
        def change(info, count):
            if count >= 2:
                info["revision"] = "c" * 40
        result, destination, _, _ = self.run_cpu_protocol(change_info=change)
        self.assertEqual(result["status"], "failed")
        self.assertIn("runtime profile", result["error"])
        self.assertFalse((destination / "warmup_requests").exists())
        self.assertFalse((destination / "requests").exists())

    def test_runtime_profile_drift_after_representative_warmup_is_rejected(self):
        def change(info, count):
            if count >= 3:
                info["context_length"] = 2047
        result, destination, _, _ = self.run_cpu_protocol(change_info=change)
        self.assertEqual(result["status"], "failed")
        self.assertIn("runtime profile", result["error"])
        self.assertTrue((destination / "warmup_requests").exists())
        self.assertFalse((destination / "requests").exists())

    def test_formal_graph_and_tensor_parallel_evidence_must_match_profile(self):
        config = load_engine_config(PROFILE)
        config.update(model_revision="a" * 40, draft_model_revision="b" * 40)
        _verify_formal_server({"configuration": self.formal_info(config)}, config, "target")
        for field, value in (("cuda_graph_backend_decode", "disabled"),
                             ("cuda_graph_bs_decode", [1, 2]),
                             ("cuda_graph_max_bs_decode", 2), ("tp_size", 2),
                             ("disable_cuda_graph_padding", True)):
            with self.subTest(field=field):
                info = self.formal_info(config)
                info[field] = value
                with self.assertRaisesRegex(RuntimeError, field):
                    _verify_formal_server({"configuration": info}, config, "target")
                info.pop(field)
                with self.assertRaisesRegex(RuntimeError, field):
                    _verify_formal_server({"configuration": info}, config, "target")
        disabled = dict(config, cuda_graph_backend="disabled", cuda_graph_bs=[], cuda_graph_max_bs=0)
        _verify_formal_server({"configuration": self.formal_info(disabled)}, disabled, "target")

    def test_unresolved_attention_backend_is_not_accepted_as_runtime_identity(self):
        config = load_engine_config(PROFILE)
        config.update(model_revision="a" * 40, draft_model_revision="b" * 40)
        for value in (None, "", "  ", "auto", "default", "unknown", "unresolved", " Auto "):
            with self.subTest(backend=value):
                info = self.formal_info(config)
                info["attention_backend"] = value
                with self.assertRaisesRegex(RuntimeError, "resolved attention backend"):
                    _verify_formal_server({"configuration": info}, config, "target")

    def test_disabled_graph_explicit_null_buckets_normalize_but_absent_evidence_fails(self):
        config = load_engine_config(PROFILE)
        config.update(model_revision="a" * 40, draft_model_revision="b" * 40,
                      cuda_graph_backend="disabled", cuda_graph_bs=[], cuda_graph_max_bs=0)
        info = self.formal_info(config)
        info.update(cuda_graph_bs_decode=None, cuda_graph_max_bs_decode=None)
        _verify_formal_server({"configuration": info}, config, "target")
        for field in ("cuda_graph_bs_decode", "cuda_graph_max_bs_decode"):
            with self.subTest(missing=field):
                missing = dict(info)
                missing.pop(field)
                with self.assertRaisesRegex(RuntimeError, field):
                    _verify_formal_server({"configuration": missing}, config, "target")

    def test_graph_or_unresolved_backend_drift_after_warmup_prevents_measurement(self):
        for field, value in (("cuda_graph_bs_decode", [1, 2]), ("attention_backend", "auto")):
            def change(info, count, field=field, value=value):
                if count >= 3:
                    info[field] = value
            with self.subTest(field=field):
                result, destination, _, _ = self.run_cpu_protocol(change_info=change)
                self.assertEqual(result["status"], "failed")
                self.assertTrue((destination / "warmup_requests").exists())
                self.assertFalse((destination / "requests").exists())

    def test_server_info_preserves_formal_evidence_without_credentials(self):
        fields = {"revision": "a" * 40, "speculative_draft_model_revision": "b" * 40,
                  "attention_backend": "cpu_fixture", "chunked_prefill_size": 512,
                  "disable_overlap_schedule": True, "disable_cuda_graph_padding": False,
                  "cuda_graph_backend_decode": "full", "cuda_graph_bs_decode": [1],
                  "cuda_graph_max_bs_decode": 1, "tp_size": 1}
        raw = {"version": "0.5.22", "server_args": {**fields, "speculative_algorithm": None,
                                                       "api_key": "not-for-report"}}
        with patch("specpilot.integrations.sglang._http_json", return_value=raw):
            result = server_info("http://127.0.0.1:30000")
        for name, value in fields.items():
            self.assertEqual(result["configuration"][name], value)
        self.assertNotIn("not-for-report", json.dumps(result))
        self.assertEqual(result["observed_mode"], "target")


if __name__ == "__main__":
    unittest.main()
