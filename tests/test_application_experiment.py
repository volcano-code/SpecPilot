"""Predeclared orchestration and adversarial sealed-evidence replay boundaries.

Numerical journals in these tests are deterministic fixtures, never runtime
measurements. Actual fresh gateway processes are tested in comparison acceptance.
"""
import asyncio
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot import application_experiment as experiment
from specpilot.application import _file_record, replay_application_run
from specpilot.application_comparison import DEFAULT_GATE
from specpilot.application_workload import public_plan
from tests import test_application_comparison as fixtures
from tests.test_application_workload import plan as private_plan


TOKEN = "private_experiment_credential_canary_1234567890123456789"


def protocol():
    def arm(queue):
        return {"max_active_requests": 2, "max_queued_requests": queue * 2,
            "tenants": [{"tenant_id": f"t{index:03d}", "max_active_requests": 1,
                "max_queued_requests": queue, "requests_per_minute": 6000, "burst": 6000}
                for index in (1, 2)]}
    return {"schema_version": 1, "pairs": 5, "seed": 13,
        "arms": {"baseline": arm(1), "candidate": arm(3)},
        "gate": {**DEFAULT_GATE, "family_confidence": .8, "bootstrap_samples": 500}}


def connections():
    return {arm: {"base_url": "http://127.0.0.1:18080", "admin_base_url": "http://127.0.0.1:18080",
        "credentials": {"private-team-a": TOKEN, "private-team-b": TOKEN + "b"},
        "admin_token": TOKEN + "admin", "ca_file": None} for arm in ("baseline", "candidate")}


class ProtocolTests(unittest.TestCase):
    def test_plan_snapshots_treatment_and_balances_fixed_pair_order(self):
        value = protocol()
        frozen = experiment.validate_application_protocol(value, public_plan(private_plan(4)))
        first = experiment.application_experiment_slots(value)
        self.assertEqual(first, experiment.application_experiment_slots(value))
        self.assertEqual(len(first), 10)
        counts = Counter(row["arm"] for row in first if row["position"] == 0)
        self.assertEqual(sorted(counts.values()), [2, 3])
        value["arms"]["candidate"]["tenants"][0]["burst"] = 1
        self.assertNotEqual(value, frozen)
        for index in range(0, len(first), 2):
            self.assertEqual({row["arm"] for row in first[index:index + 2]}, {"baseline", "candidate"})

    def test_unknown_nonfinite_boolean_and_unresolvable_protocols_fail_before_run(self):
        bad = []
        for key, value in (("pairs", True), ("pairs", 4), ("pairs", 21), ("seed", -1), ("seed", True)):
            item = protocol(); item[key] = value; bad.append(item)
        item = protocol(); item["private_metadata"] = TOKEN; bad.append(item)
        item = protocol(); item["arms"]["baseline"]["tenants"][0]["tenant_id"] = "private"; bad.append(item)
        item = protocol(); item["arms"]["candidate"] = copy.deepcopy(item["arms"]["baseline"]); bad.append(item)
        item = protocol(); item["gate"]["min_pairs"] = 6; bad.append(item)
        item = protocol(); item["gate"]["bootstrap_samples"] = 100; bad.append(item)
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                experiment.validate_application_protocol(item, public_plan(private_plan(4)))

    def test_request_budget_and_tenant_policy_match_are_required(self):
        with self.assertRaises(ValueError):
            experiment.validate_application_protocol(protocol(), public_plan(private_plan(129)))
        with self.assertRaises(ValueError):
            experiment.validate_application_protocol(protocol(), public_plan(private_plan(1)))

    def test_private_connection_loader_rejects_permissions_symlinks_and_unknown_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "connections.json"
            path.write_text(json.dumps(connections()))
            path.chmod(0o600)
            self.assertEqual(experiment.load_experiment_connections(path), connections())
            path.chmod(0o644)
            with self.assertRaises(ValueError):
                experiment.load_experiment_connections(path)
            path.chmod(0o600)
            link = root / "link.json"; link.symlink_to(path)
            with self.assertRaises(ValueError):
                experiment.load_experiment_connections(link)
            value = connections(); value["baseline"]["shell"] = "never execute"
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                experiment.load_experiment_connections(path)

    def test_connections_reject_external_plaintext_and_embedded_credentials(self):
        for url in ("http://example.com", "https://token@example.com", "https://example.com?token=private"):
            value = connections(); value["baseline"]["admin_base_url"] = url
            with self.subTest(url=url), self.assertRaises(ValueError):
                experiment._connections(value)


class ExperimentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.fixture = fixtures.ApplicationComparisonTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.plan, self.protocol = private_plan(4), protocol()
        self.slots = experiment.application_experiment_slots(self.protocol)
        self.status_calls, self.run_calls = 0, 0
        self.last_report = None
        self.received_plans = []
        self.reuse_runtime = False
        self.bad_tenant_counts = False

    async def observe(self, connection, aliases):
        index, after = divmod(self.status_calls, 2)
        self.status_calls += 1
        slot = self.slots[index]
        result = {"runtime_id": f"{1 if self.reuse_runtime else index + 1:032x}", "running": True,
            "policy": copy.deepcopy(self.protocol["arms"][slot["arm"]]),
            "active": 0, "queued": 0, "live_tickets": 0,
            "requests_seen": 0, "requests_completed": 0, "requests_failed": 0,
            "tenant_credentials_verified": True,
            "tenant_counters": {tenant: {"requests_seen": 0, "requests_completed": 0, "requests_failed": 0}
                                for tenant in ("t001", "t002")}}
        if after:
            report = self.last_report
            result.update(requests_seen=report["offered"], requests_completed=report["complete"],
                          requests_failed=report["error"])
            for tenant, group in report["per_tenant"].items():
                result["tenant_counters"][tenant].update(requests_seen=group["offered"],
                    requests_completed=group["complete"], requests_failed=group["error"])
            if self.bad_tenant_counts:
                result["tenant_counters"]["t001"]["requests_completed"] += 1
        return result

    async def capture(self, plan, *, output_dir, **kwargs):
        index = self.run_calls
        self.run_calls += 1
        self.received_plans.append(copy.deepcopy(plan))
        report = self.fixture.capture(public_plan(plan), failures=(0, 1)
            if self.slots[index]["arm"] == "baseline" else ())
        source = self.fixture.root / str(self.fixture.counter)
        deliveries = json.loads((source / "delivery.json").read_text())
        for offset, row in enumerate(deliveries["requests"], 1):
            row["gateway_request_id"] = f"{self.fixture.counter * 100 + offset:032x}"
        (source / "delivery.json").write_text(json.dumps(deliveries))
        manifest = json.loads((source / "run.json").read_text())
        manifest["files"] = [_file_record(source, row["path"]) for row in manifest["files"]]
        (source / "run.json").write_text(json.dumps(manifest))
        source.rename(output_dir)
        self.last_report = replay_application_run(output_dir)
        (Path(output_dir) / "report.json").write_text(json.dumps(self.last_report))
        return self.last_report

    async def run_experiment(self, **kwargs):
        with patch.object(experiment, "_observe_status", self.observe), patch.object(experiment, "run_application", self.capture):
            return await experiment.run_application_experiment(self.plan, self.protocol,
                connections=connections(), output_dir=self.root / "campaign", **kwargs)

    def reseal(self):
        root = self.root / "campaign"
        value = json.loads((root / "experiment_run.json").read_text())
        value["files"] = experiment._records(root, self.slots)
        (root / "experiment_run.json").write_text(json.dumps(value))

    async def test_fixed_private_snapshot_reused_all_slots_and_replay_is_exact(self):
        initial = copy.deepcopy(self.plan)
        calls = []

        async def before(slot):
            root = self.root / "campaign"
            self.assertEqual(json.loads((root / "experiment.json").read_text())["slots"], self.slots)
            calls.append(slot["slot_id"])
            self.plan["requests"][0]["messages"][0]["content"] = "mutated outside runner"
            slot["arm"] = "malicious callback mutation"

        result = await self.run_experiment(before_run=before)
        self.assertEqual(result["decision"], "pass")
        self.assertEqual(calls, [row["slot_id"] for row in self.slots])
        self.assertEqual(self.received_plans, [initial] * 10)
        self.assertEqual(result, experiment.replay_application_experiment(self.root / "campaign"))
        retained = b"".join(path.read_bytes() for path in (self.root / "campaign").rglob("*") if path.is_file())
        for secret in (TOKEN, "private-team-a", "private-team-b", "private-model-name", "private-prompt-text", "127.0.0.1"):
            self.assertNotIn(secret.encode(), retained)
        self.assertFalse(result["full_deployment_configuration_attested"])
        self.assertFalse(result["private_payloads_independently_attested"])
        self.assertFalse(result["deployment_action_taken"])

    async def test_reused_runtime_remains_descriptive_without_promotion(self):
        self.reuse_runtime = True
        result = await self.run_experiment()
        self.assertEqual(result["observed_runs"], 10)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertFalse(result["passed"])

    async def test_tenant_counter_disagreement_cannot_pass_aggregate_control_check(self):
        self.bad_tenant_counts = True
        result = await self.run_experiment()
        self.assertEqual(result["decision"], "inconclusive")
        self.assertFalse(result["passed"])

    async def test_hook_failure_keeps_all_unstarted_planned_slots(self):
        calls = []

        async def before(slot):
            calls.append(slot["slot_id"])
            if len(calls) == 3:
                raise RuntimeError(TOKEN)

        result = await self.run_experiment(before_run=before)
        self.assertEqual([row["status"] for row in result["execution"]], ["finished"] * 2 + ["failed"] + ["missing"] * 7)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertEqual(result["planned_runs"], 10)
        self.assertNotIn(TOKEN, json.dumps(result))

    async def test_cancellation_is_reraised_after_sealing_every_missing_slot(self):
        async def before(slot):
            if slot["slot_id"] == "s003":
                raise asyncio.CancelledError

        with self.assertRaises(asyncio.CancelledError):
            await self.run_experiment(before_run=before)
        result = experiment.replay_application_experiment(self.root / "campaign")
        self.assertEqual([row["status"] for row in result["execution"]], ["finished"] * 2 + ["interrupted"] + ["missing"] * 7)
        self.assertEqual(result["decision"], "inconclusive")

    async def test_after_hook_failure_revokes_slot_and_stops_new_runs(self):
        async def after(slot, report):
            self.assertIsNotNone(report)
            raise RuntimeError(TOKEN)

        result = await self.run_experiment(after_run=after)
        self.assertEqual(self.run_calls, 1)
        self.assertEqual(result["execution"][0]["error_code"], "after_hook_failed")
        self.assertEqual(result["execution"][1]["status"], "missing")
        self.assertFalse(result["passed"])

    async def test_outer_hash_mutation_and_undeclared_files_are_rejected(self):
        await self.run_experiment()
        root = self.root / "campaign"
        extra = root / "unplanned.txt"; extra.write_text("unplanned")
        with self.assertRaises(ValueError):
            experiment.replay_application_experiment(root)
        extra.unlink()
        path = root / "runs" / "s001" / "delivery.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            experiment.replay_application_experiment(root)

    async def test_resealed_copied_run_identity_cannot_create_a_second_replicate(self):
        await self.run_experiment()
        root = self.root / "campaign"
        import shutil
        shutil.rmtree(root / "runs" / "s002")
        shutil.copytree(root / "runs" / "s001", root / "runs" / "s002")
        self.reseal()
        with self.assertRaisesRegex(ValueError, "reused a client"):
            experiment.replay_application_experiment(root)

    async def test_resealed_order_change_is_rejected_against_seeded_plan(self):
        await self.run_experiment()
        path = self.root / "campaign" / "experiment.json"
        value = json.loads(path.read_text())
        value["slots"][0]["arm"], value["slots"][1]["arm"] = value["slots"][1]["arm"], value["slots"][0]["arm"]
        path.write_text(json.dumps(value)); self.reseal()
        with self.assertRaisesRegex(ValueError, "pair order changed"):
            experiment.replay_application_experiment(path.parent)

    async def test_directory_swap_during_inner_replay_cannot_substitute_other_evidence(self):
        expected = await self.run_experiment()
        root = self.root / "campaign"
        source = root / "runs" / "s001"
        backup = self.root / "original"
        replaced = False
        real_replay = experiment.replay_application_run

        def replace_during_replay(path):
            nonlocal replaced
            if not replaced:
                replaced = True
                source.rename(backup)
                source.mkdir()
                (source / "run.json").write_text('{"malicious":true}')
                try:
                    # The coordinator must supply its private hash-verified
                    # snapshot, not the mutable original directory.
                    result = real_replay(path)
                finally:
                    (source / "run.json").unlink(); source.rmdir(); backup.rename(source)
                return result
            return real_replay(path)

        with patch.object(experiment, "replay_application_run", side_effect=replace_during_replay):
            # Directory modification itself is detected even though its source
            # inode returns. The snapshot also prevents reading the replacement.
            with self.assertRaisesRegex(ValueError, "changed"):
                experiment.replay_application_experiment(root)
        self.assertTrue(replaced)
        self.assertEqual(expected, experiment.replay_application_experiment(root))

    async def test_unplanned_seal_path_is_rejected_before_reading_that_path(self):
        await self.run_experiment()
        root = self.root / "campaign"
        path = root / "experiment_run.json"
        value = json.loads(path.read_text())
        value["files"].append({"path": "../secret.json", "bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()})
        value["files"].sort(key=lambda row: row["path"])
        path.write_text(json.dumps(value))
        real_read = experiment._read_regular
        visited = []

        def audited_read(path, *args, **kwargs):
            visited.append(Path(path))
            self.assertNotIn("..", Path(path).parts)
            return real_read(path, *args, **kwargs)

        with patch.object(experiment, "_read_regular", side_effect=audited_read), self.assertRaisesRegex(ValueError, "unplanned"):
            experiment.replay_application_experiment(root)
        self.assertEqual(len(visited), 2)

    async def test_derived_root_summary_is_not_a_source_of_decisions(self):
        expected = await self.run_experiment()
        path = self.root / "campaign" / "report.json"
        path.write_text(json.dumps({"passed": False, "arbitrary": TOKEN}))
        self.assertEqual(expected, experiment.replay_application_experiment(path.parent))


class StatusObservationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.mode = "valid"
        self.received = 0
        self.tasks, self.writers = set(), set()
        self.server = await asyncio.start_server(self.handle, "127.0.0.1", 0)
        self.connection = connections()["baseline"]
        self.connection["admin_base_url"] = "http://127.0.0.1:" + str(self.server.sockets[0].getsockname()[1])
        self.aliases = {"private-team-a": "t001", "private-team-b": "t002"}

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
        self.tasks.add(task); self.writers.add(writer)
        try:
            request = await reader.readuntil(b"\r\n\r\n")
            self.received += 1
            self.assertIn(b"Accept-Encoding: identity", request)
            status, headers = "200 OK", "Content-Type: application/json\r\n"
            if self.mode == "redirect":
                status, body = "302 Found", b""
                headers += "Location: /other\r\n"
            elif self.mode == "oversized":
                body = b" " * 262145
            elif self.mode == "encoded":
                headers += "Content-Encoding: gzip\r\n"
                body = b"not compressed; must be rejected before decoding"
            else:
                policy = protocol()["arms"]["baseline"]
                names = ("private-runtime-tenant-a", "private-runtime-tenant-b")
                if ("Bearer " + self.connection["admin_token"] + "\r\n").encode() in request:
                    counts = {"requests_seen": 0, "requests_completed": 0, "requests_failed": 0}
                    body = json.dumps({"status": "running", "run_id": "1" * 32,
                        "counters": counts, "tenant_counters": {name: counts for name in names},
                        "admission": {"max_active": policy["max_active_requests"],
                            "max_queued": policy["max_queued_requests"], "active": 0, "queued": 0,
                            "live_tickets": 0, "tenants": {name: {
                                "max_active": row["max_active_requests"], "max_queued": row["max_queued_requests"],
                                "requests_per_minute": row["requests_per_minute"], "burst": row["burst"]}
                                for name, row in zip(names, policy["tenants"])}}}).encode()
                else:
                    name = names[0] if ("Bearer " + TOKEN + "\r\n").encode() in request else names[1]
                    if self.mode == "duplicate_tenant":
                        name = names[0]
                    body = json.dumps({"status": "running", "tenant_id": name}).encode()
            writer.write(("HTTP/1.1 " + status + "\r\n" + headers + "Connection: close\r\nContent-Length: "
                          + str(len(body)) + "\r\n\r\n").encode() + body)
            await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass
            self.tasks.discard(task); self.writers.discard(writer)

    async def test_actual_status_projection_authenticates_and_discards_private_identifiers(self):
        result = await experiment._observe_status(self.connection, self.aliases)
        self.assertEqual(result["policy"], protocol()["arms"]["baseline"])
        self.assertEqual(self.received, 3)
        self.assertTrue(result["tenant_credentials_verified"])
        self.assertEqual(set(result["tenant_counters"]), {"t001", "t002"})
        serialized = json.dumps(result)
        for private in (TOKEN, "private-runtime-tenant", "private-team", "127.0.0.1"):
            self.assertNotIn(private, serialized)

    async def test_compressed_status_is_rejected_without_decoding(self):
        self.mode = "encoded"
        with self.assertRaises(ValueError):
            await experiment._observe_status(self.connection, self.aliases)
        self.assertEqual(self.received, 1)

    async def test_status_body_limit_and_redirect_do_not_create_extra_attempts(self):
        for mode in ("oversized", "redirect"):
            self.mode = mode
            before = self.received
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                await experiment._observe_status(self.connection, self.aliases)
            self.assertEqual(self.received - before, 1)

    async def test_two_private_credentials_cannot_masquerade_as_distinct_tenants(self):
        self.mode = "duplicate_tenant"
        with self.assertRaises(ValueError):
            await experiment._observe_status(self.connection, self.aliases)
        self.assertEqual(self.received, 2)
