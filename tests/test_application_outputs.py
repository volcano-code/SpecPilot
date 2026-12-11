"""Private collection, offline replay and command output over real HTTP/SSE."""
import asyncio
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from specpilot import application_dataset
from specpilot.application_dataset import prepare_application_dataset, validate_application_dataset
from specpilot.application_outputs import (collect_application_outputs, load_application_outputs,
                                          replay_application_outputs, report_application_quality)
from tests.test_application_dataset import make_recipe
from tests.test_application_sources import hotpot


ROOT = Path(__file__).resolve().parents[1]
TOKEN = "private_capture_key_123456789"
TEXT = "PRIVATE_RESPONSE_CANARY_中文"


class ApplicationOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = make_recipe(self.root)
        self.config["selection"]["max_requests"] = 1
        self.recipe = self.root / "recipe.json"
        self.recipe.write_text(json.dumps(self.config))
        self.dataset = self.root / "dataset"
        prepare_application_dataset(self.recipe, self.dataset, allow_fixture=True)
        self.received = []
        self.mode = "stop"
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.received.append(payload)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                frame = {"id": "private-upstream-id", "model": payload["model"],
                    "object": "chat.completion.chunk", "choices": [{"index": 0,
                        "delta": {"role": "assistant", "content": TEXT},
                        "finish_reason": "unexpected_private_finish" if owner.mode == "bad_same_frame" else "stop"}]}
                self.wfile.write(("data: " + json.dumps(frame) + "\n\n").encode())
                if owner.mode != "bad_same_frame":
                    frame["choices"] = []
                    frame["usage"] = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
                    self.wfile.write(("data: " + json.dumps(frame) + "\n\ndata: [DONE]\n\n").encode())
                self.wfile.flush()
                self.close_connection = True

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.credentials = self.root / "credentials.json"
        self.credentials.write_text(json.dumps({"private-tenant": TOKEN}))
        self.credentials.chmod(0o600)

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def collect(self, name="captured"):
        return asyncio.run(collect_application_outputs(self.dataset, base_url=self.url,
            credentials={"private-tenant": TOKEN}, output_dir=self.root / name, allow_fixture=True))

    def invoke(self, *args, no_site=True):
        return subprocess.run([sys.executable, *(["-S"] if no_site else []), "-m", "specpilot",
                               "application", *map(str, args)], cwd=ROOT,
                              text=True, capture_output=True, timeout=20)

    def test_capture_replay_private_score_and_public_privacy(self):
        captured = self.root / "captured"
        report = self.collect()
        self.assertEqual(report, replay_application_outputs(captured, allow_fixture=True))
        self.assertEqual((report["offered"], report["captured_complete"]), (1, 1))
        loaded = load_application_outputs(captured, allow_fixture=True)
        self.assertEqual(loaded["responses"][0]["text"], TEXT)
        self.assertEqual(loaded["responses"][0]["retained_bytes"], len(TEXT.encode()))
        private_report = self.root / "private-quality.json"
        quality = report_application_quality(captured, allow_fixture=True, private_output=private_report)
        self.assertIsNone(quality["humanevalplus"]["pass_at_1"])
        self.assertIsNone(quality["hotpotqa"]["metrics"]["em"])
        self.assertEqual(json.loads(private_report.read_text())["capture_sha256"], loaded["capture_sha256"])
        self.assertEqual(stat.S_IMODE(private_report.stat().st_mode), 0o600)
        with self.assertRaises(FileExistsError):
            report_application_quality(captured, allow_fixture=True, private_output=private_report)
        with self.assertRaises(ValueError):
            report_application_quality(captured, allow_fixture=True, private_output=captured / "score.json")
        for path in captured.rglob("*"):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700 if path.is_dir() else 0o600)
        public = json.dumps([report, quality])
        for private in (TOKEN, TEXT, "private-model", "private-tenant", "LABEL_ONLY_CANARY",
                        "private-coding-source", loaded["capture_sha256"]):
            self.assertNotIn(private, public)
        self.assertNotIn("LABEL_ONLY_CANARY", json.dumps(self.received))
        self.assertNotIn("LABEL_TEST_MUST_NEVER_EXECUTE", json.dumps(self.received))

    def test_protocol_failure_can_observe_a_fragment_without_delivering_it_to_sink(self):
        self.mode = "bad_same_frame"
        self.collect()
        loaded = load_application_outputs(self.root / "captured", allow_fixture=True)
        row = loaded["responses"][0]
        self.assertEqual(row["outcome"], "protocol_error")
        self.assertGreater(row["observed_bytes"], 0)
        self.assertEqual(row["retained_bytes"], 0)
        self.assertFalse(row["limit_exceeded"])
        self.assertFalse(row["capture_complete"])
        self.assertFalse(report_application_quality(self.root / "captured", allow_fixture=True)
                         ["humanevalplus"]["quality_evaluated"])

    def test_cli_collection_and_offline_reports_work_with_correct_exit_scopes(self):
        for group, action in (("outputs", "collect"), ("outputs", "report"), ("quality", "report")):
            help_result = self.invoke(group, action, "--help")
            self.assertEqual(help_result.returncode, 0, help_result.stderr)
        captured = self.root / "captured"
        collect = self.invoke("outputs", "collect", "--dataset", self.dataset, "--base-url", self.url,
            "--credentials-file", self.credentials, "--output-dir", captured, "--allow-fixture", no_site=False)
        self.assertEqual(collect.returncode, 0, collect.stderr)
        for group in ("outputs", "quality"):
            result = self.invoke(group, "report", "--run-dir", captured, "--allow-fixture")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIsInstance(json.loads(result.stdout), dict)
            for private in (TOKEN, TEXT, "LABEL_ONLY_CANARY", "private-model", str(self.root)):
                self.assertNotIn(private, result.stdout + result.stderr)
        unallowed = self.invoke("outputs", "report", "--run-dir", captured)
        self.assertEqual(unallowed.returncode, 2)

    def test_cli_invalid_private_paths_and_unknown_content_never_echo_input(self):
        private = "PRIVATE_PATH_CREDENTIAL_CANARY"
        result = self.invoke("outputs", "report", "--run-dir", self.root / private)
        self.assertEqual(result.returncode, 2)
        self.assertNotIn(private, result.stdout + result.stderr)
        self.assertNotIn(str(self.root), result.stdout + result.stderr)

    def test_legacy_builder_stays_readable_but_hotpot_collection_requires_repreparation(self):
        self.config = make_recipe(self.root, hotpot_records=[hotpot("legacy-q")])
        self.config["sources"] = [self.config["sources"][1]]
        self.config["selection"]["max_requests"] = 1
        self.config["budgets"].update(context_tokens=10000, max_input_tokens=9900)
        self.recipe.write_text(json.dumps(self.config))
        old = self.root / "legacy"
        with patch.object(application_dataset, "_BUILDER", application_dataset._BUILDER_V1), \
             patch.object(application_dataset, "_RAG_SYSTEM", application_dataset._RAG_SYSTEM_V1):
            prepare_application_dataset(self.recipe, old, allow_fixture=True)
        self.assertTrue(validate_application_dataset(old, allow_fixture=True)["plan_ready"])
        with self.assertRaisesRegex(ValueError, "unsupported_hotpot_prompt_protocol"):
            asyncio.run(collect_application_outputs(old, base_url=self.url,
                credentials={"private-tenant": TOKEN}, output_dir=self.root / "old-output", allow_fixture=True))
        self.assertEqual(self.received, [])
        new = self.root / "new"
        prepare_application_dataset(self.recipe, new, allow_fixture=True)
        self.assertEqual(json.loads((new / "manifest.json").read_text())["prompt_builder"]["version"], 2)
        old_row = next(json.loads(line) for line in (old / "records.jsonl").read_text().splitlines()
                       if json.loads(line)["status"] == "selected")
        new_row = next(json.loads(line) for line in (new / "records.jsonl").read_text().splitlines()
                       if json.loads(line)["status"] == "selected")
        self.assertGreater(new_row["input_tokens"], old_row["input_tokens"])
        self.assertNotEqual(new_row["messages_sha256"], old_row["messages_sha256"])


if __name__ == "__main__":
    unittest.main()
