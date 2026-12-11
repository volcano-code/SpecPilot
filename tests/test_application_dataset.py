"""Source-to-request contracts, frozen sampling, private labels and real HTTP use."""
import asyncio
from copy import deepcopy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

from specpilot.application_dataset import (dataset_messages, prepare_application_dataset,
                                          validate_application_dataset)
from specpilot.application_sources import read_application_sources
from specpilot.application_workload import load_application_plan, public_plan
from tests.test_application_sources import human, hotpot


def make_recipe(root, *, hotpot_records=None):
    rows = [human(f"HumanEval/{index}", f"def private_function_{index}(x):\n    # task {index}\n")
            for index in range(24)]
    for row in rows:
        row["canonical_solution"] = "LABEL_ONLY_CANARY_return_value"
        row["test"] = "raise RuntimeError('LABEL_TEST_MUST_NEVER_EXECUTE')"
    source = root / "human.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def declaration(path, identifier, adapter):
        return {"id": identifier, "adapter": adapter, "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source_url": "https://example.org/fixture/" + path.name, "revision": None,
                "license": "MIT", "sha256_origin": "fixture"}

    sources = [declaration(source, "private-coding-source", "humanevalplus")]
    if hotpot_records is not None:
        path = root / "hotpot.json"
        path.write_text(json.dumps(hotpot_records))
        sources.append(declaration(path, "private-rag-source", "hotpotqa"))
    return {"schema_version": 1, "sources": sources,
        "tokenizer": {"backend": "fixture_utf8", "model_id": "fixture/chat", "revision": "a" * 40},
        "model": "private-model", "split": {"seed": 15, "tune_percent": 1},
        "selection": {"split": "evaluation", "max_requests": 8},
        "request": {"tenant": "private-tenant", "arrival_interval_s": 0,
                    "max_tokens": 32, "deadline_s": 5,
                    "slo": {"ttft_s": 4, "gap_s": 4, "e2e_s": 5}},
        "budgets": {"context_tokens": 4096, "max_input_tokens": 4000, "max_request_bytes": 1048576},
        "max_concurrency": 2}


class ApplicationDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = make_recipe(self.root)

    def prepare(self, name="prepared", config=None):
        path = self.root / (name + "-recipe.json")
        path.write_text(json.dumps(self.config if config is None else config))
        destination = self.root / name
        report = prepare_application_dataset(path, destination, allow_fixture=True)
        return destination, report

    def audit(self, destination):
        return [json.loads(line) for line in (destination / "records.jsonl").read_text().split("\n") if line]

    def reseal(self, destination, filename):
        path = destination / "manifest.json"
        manifest = json.loads(path.read_text())
        raw = (destination / filename).read_bytes()
        manifest["files"][filename] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        path.write_text(json.dumps(manifest))

    def test_real_plan_mapping_and_private_reports(self):
        destination, report = self.prepare()
        plan = load_application_plan(destination / "plan.json")
        labels = json.loads((destination / "labels.json").read_text())["records"]
        self.assertEqual(len(plan["requests"]), 8)
        self.assertEqual([entry["request_id"] for entry in labels], [f"r{i:06d}" for i in range(1, 9)])
        self.assertNotIn("LABEL_ONLY_CANARY", (destination / "plan.json").read_text())
        self.assertNotIn("LABEL_TEST_MUST_NEVER_EXECUTE", (destination / "plan.json").read_text())
        self.assertIn("LABEL_ONLY_CANARY", (destination / "labels.json").read_text())
        public = json.dumps(report)
        for private in ("private-function", "private-coding-source", "private-tenant", "private-model",
                        "LABEL_ONLY_CANARY", "sha256", "example.org"):
            self.assertNotIn(private, public)
        self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o700)
        for file in destination.iterdir():
            self.assertEqual(stat.S_IMODE(file.stat().st_mode), 0o600)
        checked = validate_application_dataset(destination, allow_fixture=True)
        self.assertEqual(checked["counts"], report["counts"])
        self.assertFalse(checked["token_counts_recomputed"])
        self.assertTrue(report["token_counts_recomputed"])
        self.assertFalse(report["performance_claims_allowed"])

    def test_repeated_preparation_is_byte_identical_and_existing_outputs_are_preserved(self):
        first, _ = self.prepare("first")
        second, _ = self.prepare("second")
        for file in first.iterdir():
            self.assertEqual(file.read_bytes(), (second / file.name).read_bytes())
        before = {file.name: file.read_bytes() for file in first.iterdir()}
        with self.assertRaisesRegex(ValueError, "new"):
            self.prepare("first")
        self.assertEqual(before, {file.name: file.read_bytes() for file in first.iterdir()})

    def test_source_round_robin_is_fixed_before_budget_filter_without_replacement(self):
        initial, _ = self.prepare("normal")
        proposed = {row["record_id"] for row in self.audit(initial) if row["status"] == "selected"}
        self.config["budgets"]["max_input_tokens"] = 1
        destination, report = self.prepare("all-too-long")
        rows = self.audit(destination)
        self.assertEqual({row["record_id"] for row in rows if row["status"] == "input_tokens_limit"}, proposed)
        self.assertEqual(report["counts"]["status_counts"]["input_tokens_limit"], 8)
        self.assertFalse(report["plan_ready"])
        self.assertFalse((destination / "plan.json").exists())
        self.assertEqual(json.loads((destination / "labels.json").read_text())["records"], [])
        self.assertFalse(validate_application_dataset(destination, allow_fixture=True)["plan_ready"])

    def test_token_context_boundary_is_inclusive_and_preserves_output_reserve(self):
        self.config["selection"]["max_requests"] = 1
        destination, _ = self.prepare("measure")
        token_count = next(row["input_tokens"] for row in self.audit(destination) if row["status"] == "selected")
        self.config["budgets"].update(context_tokens=token_count + 32, max_input_tokens=token_count + 32)
        _, report = self.prepare("exact")
        self.assertTrue(report["plan_ready"])
        self.config["budgets"]["context_tokens"] -= 1
        self.config["budgets"]["max_input_tokens"] -= 1
        _, report = self.prepare("below")
        self.assertFalse(report["plan_ready"])
        self.assertEqual(report["counts"]["status_counts"]["context_tokens_limit"], 1)

    def test_wire_budget_counts_json_framing_and_records_byte_exclusion_before_tokenizing(self):
        self.config["selection"]["max_requests"] = 1
        destination, _ = self.prepare("measure")
        size = next(row["request_bytes"] for row in self.audit(destination) if row["status"] == "selected")
        self.config["budgets"]["max_request_bytes"] = size
        _, report = self.prepare("exact")
        self.assertTrue(report["plan_ready"])
        self.config["budgets"]["max_request_bytes"] -= 1
        destination, report = self.prepare("below")
        row = next(row for row in self.audit(destination) if row["status"] == "request_bytes_limit")
        self.assertIsNone(row["input_tokens"])
        self.assertFalse(report["plan_ready"])

    def test_hotpot_keeps_question_local_distractors_and_sentence_boundaries(self):
        source = hotpot("q1", title="Shared library", sentences=["private paragraph sentence", "second sentence"])
        source["answer"] = "GOLD_ANSWER_ONLY_CANARY"
        source["context"].append(["Private distractor", ["distractor remains in request"]])
        self.config = make_recipe(self.root, hotpot_records=[source])
        # A complete context is input; changing gold labels cannot change it.
        records, _ = read_application_sources(self.config["sources"], self.root, allow_fixture=True)
        record = next(row for row in records if row["adapter"] == "hotpotqa")
        messages = dataset_messages(record)
        changed = deepcopy(record)
        changed["labels"] = {"answer": "different", "supporting_facts": [["Private distractor", 0]]}
        self.assertEqual(dataset_messages(changed), messages)
        payload = json.loads(messages[1]["content"])
        self.assertEqual([document["title"] for document in payload["documents"]], ["Shared library", "Private distractor"])
        self.assertEqual(payload["documents"][0]["sentences"], source["context"][0][1])
        self.assertNotIn("GOLD_ANSWER_ONLY_CANARY", json.dumps(messages))

    def test_groups_are_assigned_before_sampling_and_split_evidence_is_disjoint(self):
        self.config["split"]["tune_percent"] = 50
        evaluation, _ = self.prepare("evaluation")
        self.config["selection"]["split"] = "tune"
        tune, _ = self.prepare("tune")
        e_rows, t_rows = self.audit(evaluation), self.audit(tune)
        self.assertEqual([(row["record_id"], row["group_id"], row["split"]) for row in e_rows],
                         [(row["record_id"], row["group_id"], row["split"]) for row in t_rows])
        selected_e = {row["group_id"] for row in e_rows if row["status"] == "selected"}
        selected_t = {row["group_id"] for row in t_rows if row["status"] == "selected"}
        self.assertTrue(selected_e and selected_t)
        self.assertFalse(selected_e & selected_t)

    def test_source_byte_change_or_unknown_recipe_fails_before_output(self):
        config = self.root / "invalid.json"
        for change in ("digest", "unknown", "boolean", "oversized_schedule"):
            source = deepcopy(self.config)
            if change == "digest": source["sources"][0]["sha256"] = "0" * 64
            if change == "unknown": source["private-input-canary"] = "must-not-echo"
            if change == "boolean": source["selection"]["max_requests"] = True
            if change == "oversized_schedule": source["request"]["arrival_interval_s"] = 3600
            config.write_text(json.dumps(source))
            with self.subTest(change=change), self.assertRaises(ValueError):
                prepare_application_dataset(config, self.root / "absent", allow_fixture=True)
            self.assertFalse((self.root / "absent").exists())

    def test_fixture_requires_opt_in_for_both_prepare_and_validate(self):
        path = self.root / "config.json"
        path.write_text(json.dumps(self.config))
        with self.assertRaises(ValueError):
            prepare_application_dataset(path, self.root / "absent")
        destination, _ = self.prepare()
        with self.assertRaises(ValueError):
            validate_application_dataset(destination)

    def test_hash_tamper_unknown_files_and_public_permissions_are_rejected(self):
        for change in ("bytes", "extra_file", "permissions", "link"):
            destination, _ = self.prepare(change)
            path = destination / "labels.json"
            if change == "bytes": path.write_bytes(path.read_bytes() + b" ")
            if change == "extra_file": (destination / "unexpected.json").write_text("{}")
            if change == "permissions": path.chmod(0o644)
            if change == "link":
                saved = self.root / "saved.json"
                path.rename(saved)
                path.symlink_to(saved)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_application_dataset(destination, allow_fixture=True)

    def test_resealed_label_swap_is_detected_by_record_binding(self):
        destination, _ = self.prepare()
        path = destination / "labels.json"
        labels = json.loads(path.read_text())
        labels["records"][0], labels["records"][1] = labels["records"][1], labels["records"][0]
        path.write_text(json.dumps(labels))
        self.reseal(destination, "labels.json")
        with self.assertRaisesRegex(ValueError, "labels"):
            validate_application_dataset(destination, allow_fixture=True)

    def test_resealed_split_or_budget_claim_is_recomputed(self):
        for change in ("split", "tokens"):
            destination, _ = self.prepare(change)
            rows = self.audit(destination)
            selected = next(row for row in rows if row["status"] == "selected")
            if change == "split": selected["split"] = "tune"
            else: selected["input_tokens"] = self.config["budgets"]["context_tokens"] + 1
            (destination / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.reseal(destination, "records.jsonl")
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_application_dataset(destination, allow_fixture=True)

    def test_tokenizer_identity_scope_and_boolean_count_tampering_fail(self):
        for change in ("identity", "scope", "numeric_type"):
            destination, _ = self.prepare(change)
            path = destination / "manifest.json"
            manifest = json.loads(path.read_text())
            if change == "identity": manifest["tokenizer"]["model_id"] = "unrelated/model"
            if change == "scope": manifest["tokenizer"]["count_scope"] = "PRIVATE_SCOPE_CANARY"
            if change == "numeric_type": manifest["counts"]["sources"] = True
            path.write_text(json.dumps(manifest))
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_application_dataset(destination, allow_fixture=True)

    def test_source_receipt_total_budget_is_rechecked(self):
        original = deepcopy(self.config["sources"][0])
        self.config["sources"] = [{**original, "id": f"source-{i}"} for i in range(3)]
        destination, _ = self.prepare()
        path = destination / "manifest.json"
        manifest = json.loads(path.read_text())
        for receipt in manifest["sources"]:
            receipt["bytes"] = 64 * 1024 * 1024
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "byte budget"):
            validate_application_dataset(destination, allow_fixture=True)

    def test_failed_atomic_publication_preserves_appearing_destination(self):
        from specpilot.assets import _AssetFailure
        target = self.root / "raced"

        def competitor(source, destination):
            destination.mkdir()
            (destination / "owner.txt").write_text("preserve me")
            raise _AssetFailure("destination_already_exists")

        with patch("specpilot.assets._publish", side_effect=competitor), self.assertRaises(ValueError):
            self.prepare("raced")
        self.assertEqual((target / "owner.txt").read_text(), "preserve me")
        self.assertFalse((target / "plan.json").exists())
        self.assertFalse(list(self.root.glob(".application-data-*")))

    def test_tokenizer_failure_leaves_no_successful_bundle(self):
        def failure(messages):
            raise ValueError("Tokenizer chat counting failed")
        from specpilot.application_tokenizer import load_chat_tokenizer
        _, metadata = load_chat_tokenizer(self.config["tokenizer"], self.root, allow_fixture=True)
        with patch("specpilot.application_dataset.load_chat_tokenizer", return_value=(failure, metadata)):
            with self.assertRaises(ValueError): self.prepare("failed")
        self.assertFalse((self.root / "failed").exists())

    def test_prepared_plan_runs_over_real_http_without_sending_labels(self):
        from specpilot.application import run_application, replay_application_run
        self.config["selection"]["max_requests"] = 2
        destination, _ = self.prepare()
        plan = load_application_plan(destination / "plan.json")
        received = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append(payload)
                def frame(choices, usage=None):
                    result = {"id": "fixture", "object": "chat.completion.chunk", "model": payload["model"],
                              "choices": choices}
                    if usage is not None: result["usage"] = usage
                    return "data: " + json.dumps(result) + "\n\n"
                body = (frame([{"index": 0, "delta": {"content": "fixture answer"}, "finish_reason": None}])
                      + frame([{"index": 0, "delta": {}, "finish_reason": "stop"}])
                      + frame([], {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12})
                      + "data: [DONE]\n\n").encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            report = asyncio.run(run_application(plan, base_url=f"http://127.0.0.1:{server.server_port}",
                credentials={"private-tenant": "private_dataset_key_123456789"}, output_dir=self.root / "run"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        self.assertEqual((report["offered"], report["complete"]), (2, 2))
        self.assertTrue(report["accounting_complete"])
        self.assertEqual(report, replay_application_run(self.root / "run"))
        self.assertNotIn("LABEL_ONLY_CANARY", json.dumps(received))
        self.assertCountEqual([payload["messages"] for payload in received], [row["messages"] for row in plan["requests"]])
        retained = b"".join(file.read_bytes() for file in (self.root / "run").rglob("*") if file.is_file())
        for private in (b"LABEL_ONLY_CANARY", b"private_function_", b"private-model", b"private-tenant"):
            self.assertNotIn(private, retained)


if __name__ == "__main__":
    unittest.main()
