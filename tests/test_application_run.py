"""Actual application-client scheduling, cancellation, privacy and evidence binding."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from specpilot import application
from specpilot.application import run_application, replay_application_run


TOKEN_A, TOKEN_B = "private_application_key_123456789", "private_application_key_987654321"
RESPONSE = "private-application-answer-canary"


def plan(rows=None, concurrency=2):
    rows = rows or [("private-tenant-a", "coding", "success", 0, 3)]
    return {"schema_version": 1, "model": "private-model", "max_concurrency": concurrency,
        "requests": [{"tenant": tenant, "workload": workload, "arrival_s": arrival,
            "deadline_s": deadline, "max_tokens": 16,
            "slo": {"ttft_s": 2, "gap_s": 2, "e2e_s": 3},
            "messages": [{"role": "user", "content": mode}]}
            for tenant, workload, mode, arrival, deadline in rows]}


class ApplicationRunTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.tasks, self.writers = set(), set()
        self.received = []
        self.content_started = asyncio.Event()
        self.closed = asyncio.Event()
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
            header = await reader.readuntil(b"\r\n\r\n")
            headers = dict(line.split(b":", 1) for line in header.split(b"\r\n")[1:] if b":" in line)
            size = int(next(value for key, value in headers.items() if key.lower() == b"content-length"))
            payload = json.loads(await reader.readexactly(size))
            mode = payload["messages"][0]["content"]
            ordinal = len(self.received) + 1
            self.received.append({"payload": payload, "headers": headers, "at": time.monotonic()})
            gateway_id = f"{ordinal:032x}"
            writer.write(("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                          "Connection: close\r\nx-specpilot-request-id: " + gateway_id + "\r\n\r\n").encode())

            def chunk(content=None, finish=None, **extra):
                return {"id": "private-server-id", "object": "chat.completion.chunk", "model": "private-model",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": content},
                                 "finish_reason": finish}], **extra}

            def frame(value):
                return ("data: " + json.dumps(value) + "\n\n").encode()

            writer.write(frame(chunk(RESPONSE)))
            await writer.drain()
            self.content_started.set()
            if mode == "hold":
                await reader.read()
                self.closed.set()
                return
            if mode == "partial":
                return
            writer.write(frame(chunk(finish="stop")) + frame(chunk(choices=[],
                usage={"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}))
                         + b"data: [DONE]\n\n")
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            self.closed.set()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass
            self.tasks.discard(task)
            self.writers.discard(writer)

    async def execute(self, value, *, name="run", on_content=None):
        credentials = {row["tenant"]: TOKEN_A if row["tenant"] == "private-tenant-a" else TOKEN_B
                       for row in value["requests"]}
        return await run_application(value, base_url=self.url, credentials=credentials,
            output_dir=self.root / name, on_content=on_content)

    async def test_real_two_tenant_calls_stream_to_caller_but_retain_no_private_bodies(self):
        texts = []

        async def sink(request_id, text):
            texts.append((request_id, text))

        value = plan([("private-tenant-a", "coding", "private-code-prompt", 0, 3),
                      ("private-tenant-b", "rag", "private-retrieved-document", .05, 3)])
        report = await self.execute(value, on_content=sink)
        self.assertTrue(report["evidence_valid"])
        self.assertTrue(report["accounting_complete"])
        self.assertTrue(report["all_requests_slo_passed"])
        self.assertEqual((report["offered"], report["complete"], report["good_requests"]), (2, 2, 2))
        self.assertEqual(texts, [("r000001", RESPONSE), ("r000002", RESPONSE)])
        self.assertEqual(report, replay_application_run(self.root / "run"))
        self.assertEqual(len({row["gateway_request_id"] for row in report["deliveries"]}), 2)
        self.assertGreater(self.received[1]["at"] - self.received[0]["at"], .02)
        retained = b"".join(path.read_bytes() for path in (self.root / "run").rglob("*") if path.is_file())
        for canary in (TOKEN_A, TOKEN_B, RESPONSE, "private-code-prompt", "private-retrieved-document",
                       "private-model", "private-server-id", "private-tenant-a", "private-tenant-b"):
            self.assertNotIn(canary.encode(), retained)

    async def test_client_queue_deadline_never_becomes_an_http_attempt_or_disappears(self):
        value = plan([("private-tenant-a", "coding", "hold", 0, .3),
                      ("private-tenant-a", "coding", "must-not-send", 0, .05),
                      ("private-tenant-b", "rag", "success", .4, 3)], concurrency=1)
        report = await self.execute(value)
        self.assertTrue(report["accounting_complete"])
        self.assertEqual(report["offered"], 3)
        self.assertEqual(report["complete"], 1)
        self.assertEqual(report["status_counts"], {"client_queue_timeout": 1, "completed": 1, "timeout": 1})
        self.assertFalse(report["all_requests_slo_passed"])
        self.assertEqual([row["payload"]["messages"][0]["content"] for row in self.received], ["hold", "success"])
        queued = report["deliveries"][1]
        self.assertFalse(queued["attempted"])
        self.assertIsNone(queued["attempt_id"])
        await asyncio.wait_for(self.closed.wait(), 1)

    async def test_partial_content_stays_failure_and_future_recovery_is_independent(self):
        value = plan([("private-tenant-a", "coding", "partial", 0, 3),
                      ("private-tenant-b", "rag", "success", .05, 3)])
        report = await self.execute(value)
        self.assertTrue(report["capture_complete"])
        self.assertEqual(report["status_counts"], {"completed": 1, "incomplete_stream": 1})
        self.assertEqual(report["slo_attainment_offered"], .5)

    async def test_cancelled_run_closes_transport_and_keeps_future_arrivals_missing(self):
        received = asyncio.Event()

        async def sink(request_id, text):
            received.set()

        value = plan([("private-tenant-a", "coding", "hold", 0, 5),
                      ("private-tenant-b", "rag", "never-arrived", 10, 5)])
        running = asyncio.create_task(self.execute(value, on_content=sink))
        await asyncio.wait_for(received.wait(), 2)
        running.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await running
        await asyncio.wait_for(self.closed.wait(), 1)
        report = replay_application_run(self.root / "run")
        self.assertFalse(report["capture_complete"])
        self.assertFalse(report["accounting_complete"])
        self.assertEqual(report["offered"], 2)
        self.assertEqual(report["missing_outcomes"], 1)
        self.assertEqual(len(self.received), 1)
        self.assertLess(report["duration_s"], 5)
        self.assertFalse(report["all_requests_slo_passed"])

    async def test_slow_caller_sink_uses_the_same_absolute_deadline(self):
        async def sink(request_id, text):
            await asyncio.sleep(5)

        report = await self.execute(plan([("private-tenant-a", "coding", "success", 0, .15)]), on_content=sink)
        self.assertEqual(report["status_counts"], {"timeout": 1})
        self.assertLess(report["duration_s"], 2)

    async def test_missing_credentials_and_existing_output_fail_without_network_or_overwrite(self):
        with self.assertRaises(ValueError):
            await run_application(plan(), base_url=self.url, credentials={}, output_dir=self.root / "invalid")
        self.assertFalse((self.root / "invalid").exists())
        self.assertFalse(self.received)
        output = self.root / "existing"
        output.mkdir()
        marker = output / "keep.txt"
        marker.write_text("keep")
        with self.assertRaises(FileExistsError):
            await self.execute(plan(), name="existing")
        self.assertEqual(marker.read_text(), "keep")
        self.assertFalse(self.received)

    async def test_hash_binding_rejects_a_changed_schedule_before_recomputing_metrics(self):
        await self.execute(plan())
        path = self.root / "run/plan.json"
        value = json.loads(path.read_text())
        value["requests"][0]["arrival_s"] = .01
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "changed"):
            replay_application_run(self.root / "run")

    async def test_delivery_must_match_actual_attempt_and_outcome_even_after_resealing(self):
        await self.execute(plan())
        root = self.root / "run"
        path = root / "delivery.json"
        value = json.loads(path.read_text())
        value["requests"][0]["attempt_id"] = "0" * 32
        path.write_text(json.dumps(value))
        manifest = json.loads((root / "run.json").read_text())
        for record in manifest["files"]:
            if record["path"] == "delivery.json":
                record.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (root / "run.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "disagree"):
            replay_application_run(root)

    async def test_replay_ignores_untrusted_saved_report_and_recomputes(self):
        actual = await self.execute(plan())
        (self.root / "run/report.json").write_text('{"all_requests_slo_passed":false}')
        self.assertEqual(replay_application_run(self.root / "run"), actual)

    async def test_symbolic_linked_evidence_is_rejected(self):
        await self.execute(plan())
        path = self.root / "run/delivery.json"
        elsewhere = self.root / "moved.json"
        path.rename(elsewhere)
        path.symlink_to(elsewhere)
        with self.assertRaises(ValueError):
            replay_application_run(self.root / "run")

    async def test_schedule_change_after_hash_cannot_relax_a_failed_slo(self):
        value = plan()
        value["requests"][0]["slo"]["ttft_s"] = 0
        actual = await self.execute(value)
        self.assertFalse(actual["all_requests_slo_passed"])
        original_read = application._read_regular

        def replace_policy_after_read(path, maximum, *, retain=True):
            result = original_read(path, maximum, retain=retain)
            if Path(path).name == "plan.json":
                changed = json.loads(Path(path).read_text())
                changed["requests"][0]["slo"]["ttft_s"] = 2
                Path(path).write_text(json.dumps(changed))
            return result

        with mock.patch.object(application, "_read_regular", replace_policy_after_read):
            with self.assertRaisesRegex(ValueError, "changed"):
                replay_application_run(self.root / "run")

    async def test_valid_changed_journal_cannot_escape_the_outer_run_manifest(self):
        await self.execute(plan())
        original_replay = application.replay_observations

        def change_valid_observation_times(directory, **limits):
            events_path = Path(directory) / "events.jsonl"
            events = [json.loads(line) for line in events_path.read_text().splitlines()]
            for event in events:
                event["observed_ns"] *= 2
            raw = b"".join((json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n").encode()
                           for event in events)
            events_path.write_bytes(raw)
            manifest_path = Path(directory) / "journal.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["end_ns"] *= 2
            manifest["events"].update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            manifest_path.write_text(json.dumps(manifest))
            changed = original_replay(directory, **limits)
            # The altered capture remains valid in isolation; only the outer
            # run binding can reject it as different from the sealed evidence.
            self.assertTrue(changed["passed"], changed)
            return changed

        with mock.patch.object(application, "replay_observations", change_valid_observation_times):
            with self.assertRaisesRegex(ValueError, "changed"):
                replay_application_run(self.root / "run")

    async def test_file_manifest_rejects_noninteger_counts_and_unknown_fields(self):
        await self.execute(plan())
        path = self.root / "run/run.json"
        original = json.loads(path.read_text())
        for kind in ("float", "boolean", "unknown", "order"):
            with self.subTest(kind=kind):
                changed = copy.deepcopy(original)
                record = changed["files"][0]
                if kind == "float":
                    record["bytes"] = float(record["bytes"])
                elif kind == "boolean":
                    record["bytes"] = True
                elif kind == "unknown":
                    record["private-field"] = "private-value"
                else:
                    changed["files"].reverse()
                path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, "file manifest"):
                    replay_application_run(self.root / "run")

    async def test_delivery_boolean_and_missing_terminal_mapping_cannot_pass(self):
        await self.execute(plan())
        root = self.root / "run"
        path = root / "delivery.json"
        original = json.loads(path.read_text())
        for kind in ("boolean", "missing"):
            with self.subTest(kind=kind):
                changed = copy.deepcopy(original)
                if kind == "boolean":
                    changed["requests"][0]["attempted"] = 1
                else:
                    changed["requests"] = []
                path.write_text(json.dumps(changed))
                manifest = json.loads((root / "run.json").read_text())
                for record in manifest["files"]:
                    if record["path"] == "delivery.json":
                        record.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                (root / "run.json").write_text(json.dumps(manifest))
                if kind == "boolean":
                    with self.assertRaisesRegex(ValueError, "delivery outcome"):
                        replay_application_run(root)
                else:
                    report = replay_application_run(root)
                    self.assertFalse(report["evidence_valid"])
                    self.assertFalse(report["delivery_accounting_complete"])
                    self.assertFalse(report["all_requests_slo_passed"])
