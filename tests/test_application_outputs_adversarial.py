"""Independent failure and snapshot tests against a real loopback SSE peer."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from specpilot.application_dataset import prepare_application_dataset
from specpilot.application_outputs import (
    collect_application_outputs, load_application_outputs, replay_application_outputs,
)
from specpilot.application_workload import public_plan
from tests.test_application_dataset import make_recipe


_TOKEN = "private_output_review_credential_12345678"
_TEXT = "private-output-review-response-短"


class OutputCaptureAdversarialTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.mode = "stop"
        self.fragments = [_TEXT]
        self.received = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.tasks, self.writers = set(), set()
        self.server = await asyncio.start_server(self.handle, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()
        for writer in list(self.writers):
            writer.close()
        for task in list(self.tasks):
            task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)

    async def handle(self, reader, writer):
        task = asyncio.current_task()
        self.tasks.add(task)
        self.writers.add(writer)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            headers = dict(line.split(b":", 1) for line in head.split(b"\r\n")[1:] if b":" in line)
            size = int(next(value for key, value in headers.items() if key.lower() == b"content-length"))
            payload = json.loads(await reader.readexactly(size))
            self.received.append(payload)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")

            def frame(content=None, finish=None, *, usage=False):
                value = {"id": "private-review-peer-id", "object": "chat.completion.chunk",
                         "model": payload["model"], "choices": [] if usage else [{
                             "index": 0, "delta": {"role": "assistant", "content": content},
                             "finish_reason": finish}]}
                if usage:
                    value["usage"] = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
                return ("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode()

            for fragment in self.fragments:
                writer.write(frame(fragment))
            await writer.drain()
            self.started.set()
            if self.mode == "hold":
                await reader.read()
                return
            if self.mode == "pause":
                await self.release.wait()
            if self.mode == "partial":
                return
            if self.mode == "invalid_finish_frame":
                writer.write(frame("rejected-frame-text", finish="tool_calls"))
                await writer.drain()
                return
            writer.write(frame(finish="length" if self.mode == "length" else "stop")
                         + frame(usage=True) + b"data: [DONE]\n\n")
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass
            self.tasks.discard(task)
            self.writers.discard(writer)

    def dataset(self, name="dataset", *, count=1, interval=0, label=None):
        recipe = make_recipe(self.root)
        recipe["selection"]["max_requests"] = count
        recipe["request"].update(arrival_interval_s=interval, deadline_s=5)
        recipe["max_concurrency"] = 1
        if label is not None:
            source = self.root / "human.jsonl"
            records = [json.loads(line) for line in source.read_text().splitlines()]
            for record in records:
                record["canonical_solution"] = label
            source.write_text("".join(json.dumps(record) + "\n" for record in records))
            recipe["sources"][0]["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        config = self.root / (name + ".json")
        config.write_text(json.dumps(recipe))
        output = self.root / name
        prepare_application_dataset(config, output, allow_fixture=True)
        return output

    async def capture(self, dataset, *, name="run", limits=None):
        return await collect_application_outputs(dataset, base_url=self.url,
            credentials={"private-tenant": _TOKEN}, output_dir=self.root / name,
            limits=limits, allow_fixture=True)

    def load(self, name="run"):
        return load_application_outputs(self.root / name, allow_fixture=True)

    def rewrite_responses(self, root, mutate):
        path = root / "responses.json"
        value = json.loads(path.read_text())
        mutate(value["records"])
        path.write_text(json.dumps(value, ensure_ascii=False))
        self.refresh_file_digest(root, "responses.json")

    def refresh_file_digest(self, root, relative):
        path = root / "capture.json"
        seal = json.loads(path.read_text())
        raw = (root / relative).read_bytes()
        seal["files"][relative] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        path.write_text(json.dumps(seal))

    async def test_first_http_uses_frozen_snapshot_when_original_dataset_is_replaced(self):
        dataset = self.dataset(label="FIRST_REFERENCE_LABEL_CANARY")
        original = {path.name: path.read_bytes() for path in dataset.iterdir()}
        self.mode = "pause"
        running = asyncio.create_task(self.capture(dataset))
        await asyncio.wait_for(self.started.wait(), 2)
        # The caller can move/remove its input after the first HTTP begins.
        # The retained capture must remain bound to the pre-network snapshot.
        shutil.rmtree(dataset)
        replacement = self.dataset(name="replacement", label="SECOND_REFERENCE_LABEL_CANARY")
        shutil.move(replacement, dataset)
        self.release.set()
        await running
        snapshot = self.root / "run/dataset"
        self.assertEqual(original, {path.name: path.read_bytes() for path in snapshot.iterdir()})
        loaded = self.load()
        self.assertEqual(loaded["responses"][0]["text"], _TEXT)
        self.assertEqual(loaded["labels"][0]["labels"]["canonical_solution"], "FIRST_REFERENCE_LABEL_CANARY")
        wire = json.dumps(self.received)
        self.assertNotIn("FIRST_REFERENCE_LABEL_CANARY", wire)
        self.assertNotIn("SECOND_REFERENCE_LABEL_CANARY", wire)

    async def test_same_schedule_label_swap_cannot_escape_original_dataset_anchor(self):
        first = self.dataset(label="FIRST_REFERENCE_LABEL_CANARY")
        second = self.dataset(name="second", label="SECOND_REFERENCE_LABEL_CANARY")
        first_plan = json.loads((first / "plan.json").read_text())
        second_plan = json.loads((second / "plan.json").read_text())
        self.assertEqual(public_plan(first_plan), public_plan(second_plan))
        self.assertEqual(first_plan, second_plan)
        await self.capture(first)
        run = self.root / "run"
        for path in second.iterdir():
            relative = "dataset/" + path.name
            (run / relative).write_bytes(path.read_bytes())
            self.refresh_file_digest(run, relative)
        # File hashes were refreshed, but the independent pre-run dataset
        # manifest anchor was deliberately retained. This is consistency
        # checking, not a claim to detect rewriting every unsigned seal.
        with self.assertRaises(ValueError):
            replay_application_outputs(run, allow_fixture=True)

    async def test_length_finish_retains_its_distinct_terminal_despite_complete_capture(self):
        self.mode = "length"
        await self.capture(self.dataset())
        row = self.load()["responses"][0]
        self.assertEqual(row["outcome"], "completed")
        self.assertEqual(row["finish_reason"], "length")
        self.assertTrue(row["done_received"])
        self.assertTrue(row["capture_complete"])
        self.assertEqual(row["text"], _TEXT)
        self.assertEqual(row["retained_bytes"], len(_TEXT.encode()))

    async def test_partial_text_without_done_is_retained_but_ineligible(self):
        self.mode = "partial"
        await self.capture(self.dataset())
        row = self.load()["responses"][0]
        self.assertEqual(row["outcome"], "incomplete_stream")
        self.assertEqual(row["text"], _TEXT)
        self.assertFalse(row["capture_complete"])
        self.assertFalse(row["done_received"])

    async def test_invalid_finish_frame_is_observed_before_its_text_reaches_private_sink(self):
        self.mode = "invalid_finish_frame"
        await self.capture(self.dataset())
        row = self.load()["responses"][0]
        self.assertEqual(row["outcome"], "protocol_error")
        self.assertEqual(row["text"], _TEXT)
        self.assertEqual(row["retained_bytes"], len(_TEXT.encode()))
        self.assertEqual(row["observed_bytes"], len(_TEXT.encode()) + len("rejected-frame-text"))
        self.assertFalse(row["capture_complete"])
        self.assertFalse(row["limit_exceeded"])

    async def test_overflow_keeps_observed_and_stored_prefix_counts_distinct(self):
        self.fragments = ["短", "x" * 64]
        await self.capture(self.dataset(), limits={"max_response_bytes": 32,
                                                   "max_total_response_bytes": 32})
        row = self.load()["responses"][0]
        self.assertTrue(row["limit_exceeded"])
        self.assertFalse(row["capture_complete"])
        self.assertEqual(row["outcome"], "internal_error")
        self.assertEqual(row["observed_bytes"], 67)
        self.assertEqual(row["retained_bytes"], len(row["text"].encode()))
        self.assertLess(row["retained_bytes"], row["observed_bytes"])
        self.assertLessEqual(row["retained_bytes"], 32)
        self.assertTrue(row["text"].startswith("短"))

    async def test_cancelled_capture_keeps_future_offered_request_without_invented_attempt(self):
        self.mode = "hold"
        running = asyncio.create_task(self.capture(self.dataset(count=2, interval=10)))
        await asyncio.wait_for(self.started.wait(), 2)
        running.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await running
        loaded = self.load()
        self.assertEqual(len(loaded["responses"]), 2)
        first, future = loaded["responses"]
        self.assertEqual(first["outcome"], "cancelled")
        self.assertFalse(first["capture_complete"])
        self.assertEqual(future["outcome"], "not_started")
        self.assertFalse(future["attempted"])
        self.assertFalse(future["capture_complete"])
        self.assertEqual(future["text"], "")
        self.assertEqual(len(self.received), 1)
        self.assertFalse(loaded["summary"]["run_completed"])
        self.assertFalse(loaded["summary"]["accounting_complete"])

    async def test_resealed_boolean_counts_duplicate_ids_and_prefix_substitution_are_rejected(self):
        await self.capture(self.dataset(count=2))
        changes = {
            "boolean_observed": lambda rows: rows[0].update(observed_bytes=True),
            "boolean_retained": lambda rows: rows[0].update(retained_bytes=True),
            "duplicate_identity": lambda rows: rows[1].update(request_id=rows[0]["request_id"]),
            "unknown_identity": lambda rows: rows[0].update(request_id="r999999"),
            "missing_row": lambda rows: rows.pop(),
            "stored_prefix": lambda rows: rows[0].update(text="x", retained_bytes=1),
            "invented_finish": lambda rows: rows[0].update(finish_reason="length"),
        }
        for name, change in changes.items():
            with self.subTest(name=name):
                clone = self.root / name
                shutil.copytree(self.root / "run", clone)
                self.rewrite_responses(clone, change)
                with self.assertRaises(ValueError):
                    replay_application_outputs(clone, allow_fixture=True)

    async def test_extra_nested_files_and_loosened_permissions_are_rejected(self):
        await self.capture(self.dataset())
        for name, relative in (("extra_root", "unlisted.txt"),
                               ("extra_transport", "transport/unlisted.txt"),
                               ("extra_dataset", "dataset/unlisted.txt")):
            with self.subTest(name=name):
                clone = self.root / name
                shutil.copytree(self.root / "run", clone)
                (clone / relative).write_text("private-content-must-not-be-uploaded")
                (clone / relative).chmod(0o600)
                with self.assertRaises(ValueError):
                    replay_application_outputs(clone, allow_fixture=True)
        if os.name == "posix":
            for relative in ("responses.json", "capture.json", "dataset", "transport"):
                with self.subTest(permission=relative):
                    clone = self.root / ("permissions_" + relative.replace(".", "_"))
                    shutil.copytree(self.root / "run", clone)
                    target = clone / relative
                    target.chmod(0o755 if target.is_dir() else 0o644)
                    with self.assertRaises(ValueError):
                        replay_application_outputs(clone, allow_fixture=True)

    async def test_total_budget_is_reserved_before_any_network_request(self):
        dataset = self.dataset(count=2)
        with self.assertRaises(ValueError):
            await self.capture(dataset, limits={"max_response_bytes": 32,
                                                 "max_total_response_bytes": 63})
        self.assertEqual(self.received, [])


if __name__ == "__main__":
    unittest.main()
