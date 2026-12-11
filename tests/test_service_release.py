"""Release binding, fail-closed recovery and sealed canary replay contracts.

Synthetic sealed journals exercise decisions, not measured inference. Actual
HTTP/TLS/container execution belongs to the separate rollout acceptance suite.
"""
import asyncio
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from specpilot import service_release as release
from specpilot.application import _file_record, replay_application_run
from specpilot.application_workload import public_plan
from tests import test_application_experiment as experiment_fixtures
from tests.test_application_workload import plan as private_plan


SOURCE = {"git_commit": "1" * 40, "git_tree": "2" * 40}
IMAGE = "sha256:" + "3" * 64


class ServiceReleaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fixture = experiment_fixtures.ExperimentTests()
        await self.fixture.asyncSetUp()
        self.addCleanup(self.fixture.temporary.cleanup)
        self.addCleanup(self.fixture.fixture.temporary.cleanup)
        comparison = await self.fixture.run_experiment()
        self.assertTrue(comparison["passed"])
        self.root = self.fixture.root
        self.comparison = self.root / "campaign"
        self.prepared = self.root / "prepared"
        self.private = self.root / "private"
        self.configs = {}
        self.connection = experiment_fixtures.connections()["baseline"]
        self.plan = private_plan(2)
        self.plan["max_concurrency"] = 2
        for arm in ("baseline", "candidate"):
            policy = self.fixture.protocol["arms"][arm]
            tenants = []
            for index, (alias, token) in enumerate(self.connection["credentials"].items()):
                tenants.append({**policy["tenants"][index], "tenant_id": alias,
                    "token_sha256": [hashlib.sha256(token.encode()).hexdigest()],
                    "request_timeout_s": 2, "max_request_bytes": 262144, "max_output_tokens": 64})
            value = {"upstream_base_url": "http://127.0.0.1:19001", "model": self.plan["model"],
                "max_active_requests": policy["max_active_requests"], "max_queued_requests": policy["max_queued_requests"],
                "request_timeout_s": 2, "max_output_tokens": 64,
                "access": {"mode": "bearer", "tenants": tenants,
                    "admin_token_sha256": [hashlib.sha256(self.connection["admin_token"].encode()).hexdigest()]},
                "operational_log": {"max_bytes": 1024, "backup_count": 2}}
            path = self.root / (arm + "-input.json")
            path.write_text(json.dumps(value)); path.chmod(0o400)
            self.configs[arm] = path
        self.deployments = [{"slot_id": slot["slot_id"], "runtime_id": row["before"]["runtime_id"],
            "container_id": f"{index:064x}", "image_id": IMAGE, "config_path": self.configs[slot["arm"]],
            "config_readonly": True, "running": True}
            for index, (slot, row) in enumerate(zip(comparison["planned_slots"], comparison["execution"]), 1)]
        self.active_arm, self.current_stage, self.lifetime = "baseline", None, 100
        self.report, self.observations, self.actions, self.finished_hooks = None, 0, [], []
        self.fail_stages, self.bad_idle_stages = set(), set()

    def prepare(self, **kwargs):
        options = dict(private_dir=self.private, configs=self.configs, source=SOURCE,
                       image_id=IMAGE, deployments=self.deployments)
        options.update(kwargs)
        return release.prepare_service_release(self.comparison, self.prepared, **options)

    async def activate(self, arm, config_path):
        self.assertEqual(config_path, self.private / (arm + ".json"))
        self.actions.append(arm)
        self.active_arm = arm; self.lifetime += 1

    async def inspect(self, arm, config_path):
        return {"container_id": f"{self.lifetime:064x}", "image_id": IMAGE,
            "config_path": self.private / (self.active_arm + ".json"), "config_readonly": True, "running": True}

    async def before(self, arm, stage, output_dir):
        self.current_stage = stage; self.observations = 0; self.report = None

    async def after(self, arm, stage, report):
        self.finished_hooks.append((stage, report["complete"]))

    async def observe(self, connection, aliases):
        after = self.observations > 0
        self.observations += 1
        policy = copy.deepcopy(self.fixture.protocol["arms"][self.active_arm])
        state = {"runtime_id": f"{self.lifetime:032x}", "running": True, "policy": policy,
            "tenant_credentials_verified": True, "active": 0, "queued": 0, "live_tickets": 0,
            "requests_seen": 0, "requests_completed": 0, "requests_failed": 0,
            "tenant_counters": {row["tenant_id"]: {"requests_seen": 0, "requests_completed": 0, "requests_failed": 0}
                                for row in policy["tenants"]}}
        if after and self.report is not None:
            state.update(requests_seen=self.report["offered"], requests_completed=self.report["complete"],
                         requests_failed=self.report["offered"] - self.report["complete"])
            for tenant, group in self.report["per_tenant"].items():
                state["tenant_counters"][tenant].update(requests_seen=group["offered"],
                    requests_completed=group["complete"], requests_failed=group["offered"] - group["complete"])
        if after and self.current_stage in self.bad_idle_stages:
            state["active"] = 1
        return state

    async def ready(self, connection):
        return True

    async def capture(self, plan, *, output_dir, **kwargs):
        fixture = self.fixture.fixture
        fixture.capture(public_plan(plan), failures=(0, 1) if self.current_stage in self.fail_stages else ())
        source = fixture.root / str(fixture.counter)
        deliveries = json.loads((source / "delivery.json").read_text())
        for index, row in enumerate(deliveries["requests"], 1):
            row["gateway_request_id"] = f"{fixture.counter * 100 + index:032x}"
        (source / "delivery.json").write_text(json.dumps(deliveries))
        seal = json.loads((source / "run.json").read_text())
        seal["files"] = [_file_record(source, row["path"]) for row in seal["files"]]
        (source / "run.json").write_text(json.dumps(seal))
        source.rename(output_dir)
        self.report = replay_application_run(output_dir)
        (Path(output_dir) / "report.json").write_text(json.dumps(self.report))
        return self.report

    async def run_release(self, **kwargs):
        options = dict(private_dir=self.private, plan=self.plan, connection=self.connection,
            output_dir=self.root / "rollout", activate=self.activate, inspect_deployment=self.inspect,
            before_probe=self.before, after_probe=self.after)
        options.update(kwargs)
        with patch.object(release, "_observe_status", self.observe), patch.object(release, "_readiness", self.ready), \
                patch.object(release, "run_application", self.capture):
            return await release.run_service_release(self.prepared, self.comparison, **options)

    def reseal(self):
        root = self.root / "rollout"
        (root / "release_run.json").unlink()
        release._seal(root)

    def mutate_execution(self, mutation):
        path = self.root / "rollout" / "execution.json"
        value = json.loads(path.read_text()); mutation(value)
        path.write_text(json.dumps(value)); self.reseal()

    async def test_candidate_snapshots_are_private_and_only_treatment_is_public(self):
        candidate = self.prepare()
        result = release.validate_service_release(self.prepared, self.comparison, private_dir=self.private)
        self.assertTrue(result["eligible"]); self.assertTrue(result["private_bindings_verified"])
        self.assertEqual(candidate, result["candidate"])
        raw = (self.prepared / "candidate.json").read_text()
        for value in ("private-team", "private-model", "127.0.0.1", "config_path", "token_sha256"):
            self.assertNotIn(value, raw)
        for arm, path in self.configs.items():
            self.assertEqual((self.private / (arm + ".json")).read_bytes(), path.read_bytes())
            self.assertNotIn(hashlib.sha256(path.read_bytes()).hexdigest(), raw)
        self.assertFalse(result["source_image_link_attested"])

    async def test_success_uses_actual_sealed_canaries_and_replay_matches(self):
        self.prepare()
        result = await self.run_release()
        self.assertEqual(result["outcome"], "promoted")
        self.assertTrue(result["passed"]); self.assertFalse(result["recovery_verified"])
        self.assertEqual(self.actions, ["candidate"])
        self.assertEqual((result["canary_offered"], result["canary_completed"]), (4, 4))
        self.assertEqual(result, release.replay_service_release(self.root / "rollout"))
        raw = b"".join(path.read_bytes() for path in (self.root / "rollout").rglob("*") if path.is_file())
        for secret in ("private-team", "private-model", "private-prompt", "127.0.0.1", self.connection["admin_token"]):
            self.assertNotIn(secret.encode(), raw)

    async def test_failed_canary_restores_once_and_retains_failure_denominator(self):
        self.prepare(); self.fail_stages.add("candidate")
        result = await self.run_release()
        self.assertEqual(result["outcome"], "restored")
        self.assertFalse(result["passed"]); self.assertTrue(result["recovery_verified"])
        self.assertEqual(self.actions, ["candidate", "baseline"])
        self.assertEqual(self.finished_hooks, [("baseline", 2), ("candidate", 0), ("restore", 2)])
        self.assertEqual((result["canary_offered"], result["canary_completed"]), (6, 4))

    async def test_baseline_canary_failure_blocks_without_a_mutation(self):
        self.prepare(); self.fail_stages.add("baseline")
        result = await self.run_release()
        self.assertEqual(result["outcome"], "blocked")
        self.assertEqual(self.actions, []); self.assertFalse(result["deployment_action_taken"])

    async def test_failed_restore_is_unresolved_not_recovery_success(self):
        self.prepare(); self.fail_stages.update(("candidate", "restore"))
        result = await self.run_release()
        self.assertEqual(result["outcome"], "unresolved")
        self.assertFalse(result["recovery_verified"])
        self.assertEqual(self.actions, ["candidate", "baseline"])

    async def test_nonidle_candidate_after_canaries_is_restored(self):
        self.prepare(); self.bad_idle_stages.add("candidate")
        result = await self.run_release()
        self.assertEqual(result["outcome"], "restored")
        self.assertEqual(result["execution"]["stages"][1]["error_code"], "canary_failed")

    async def test_unsettled_activation_failure_does_not_race_a_restore(self):
        self.prepare()
        async def uncertain(arm, path):
            self.actions.append(arm)
            raise RuntimeError("private failed command canary")
        result = await self.run_release(activate=uncertain)
        self.assertEqual(result["outcome"], "unresolved")
        self.assertEqual(self.actions, ["candidate"])
        self.assertFalse(result["restore_attempted"])
        self.assertNotIn("private failed command", json.dumps(result))

    async def test_explicit_settled_activation_failure_allows_one_restore(self):
        self.prepare()
        async def settled(arm, path):
            await self.activate(arm, path)
            if arm == "candidate":
                raise release.SettledActivationError()
        result = await self.run_release(activate=settled)
        self.assertEqual(result["outcome"], "restored")
        self.assertTrue(result["execution"]["stages"][1]["activation_settled"])

    async def test_candidate_probe_cancellation_restores_and_reraises(self):
        self.prepare()
        async def before(arm, stage, destination):
            await self.before(arm, stage, destination)
            if stage == "candidate":
                raise asyncio.CancelledError
        with self.assertRaises(asyncio.CancelledError):
            await self.run_release(before_probe=before)
        report = release.replay_service_release(self.root / "rollout")
        self.assertEqual(report["outcome"], "restored")
        self.assertTrue(report["cancelled"])

    async def test_failure_before_candidate_probe_retains_all_planned_canaries(self):
        self.prepare()
        async def before(arm, stage, destination):
            await self.before(arm, stage, destination)
            if stage == "candidate":
                raise RuntimeError("private fixture initialization failed")
        report = await self.run_release(before_probe=before)
        self.assertEqual(report["outcome"], "restored")
        self.assertFalse(report["passed"])
        self.assertEqual({key: report[key] for key in ("canary_planned", "canary_offered",
            "canary_observed_offered", "canary_missing", "canary_completed")},
            {"canary_planned": 6, "canary_offered": 6, "canary_observed_offered": 4,
             "canary_missing": 2, "canary_completed": 4})
        self.assertIsNone(report["probes"]["candidate"])
        self.assertEqual(self.actions, ["candidate", "baseline"])

    async def test_cancelled_owned_subprocess_finishes_before_restore_mutation(self):
        self.prepare()
        started = asyncio.Event()
        path = self.root / "mutation-order.txt"
        async def activate(arm, config_path):
            if arm == "candidate":
                process = await asyncio.create_subprocess_exec(sys.executable, "-c",
                    "import pathlib,sys,time; time.sleep(.15); pathlib.Path(sys.argv[1]).write_text('candidate_done\\n')", str(path))
                started.set()
                try:
                    await asyncio.wait_for(process.wait(), 2)
                except asyncio.CancelledError:
                    await asyncio.wait_for(process.wait(), 2)
                    self.assertEqual(process.returncode, 0)
                    await self.activate(arm, config_path)
                    raise release.SettledActivationError(cancelled=True)
            else:
                with path.open("a") as stream:
                    stream.write("restore_done\n")
            await self.activate(arm, config_path)
        task = asyncio.create_task(self.run_release(activate=activate))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(path.read_text().splitlines(), ["candidate_done", "restore_done"])
        self.assertEqual(release.replay_service_release(self.root / "rollout")["outcome"], "restored")

    async def test_activation_timeout_is_unresolved_and_has_no_restore(self):
        limits = {**release.DEFAULT_RELEASE_LIMITS, "activation_timeout_s": 1}
        self.prepare(limits=limits)
        async def activate(arm, config_path):
            self.actions.append(arm)
            await asyncio.sleep(2)
        result = await self.run_release(activate=activate)
        self.assertEqual(result["outcome"], "unresolved")
        self.assertEqual(self.actions, ["candidate"])
        self.assertEqual(result["execution"]["stages"][1]["error_code"], "timeout")

    async def test_source_image_and_receipt_identity_must_be_immutable_and_complete(self):
        for kwargs in ({"image_id": "latest"}, {"source": {"git_commit": "main", "git_tree": "2" * 40}},
                       {"deployments": self.deployments[:-1]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.prepare(**kwargs)
        bad = copy.deepcopy(self.deployments); bad[0]["runtime_id"] = "f" * 32
        with self.assertRaises(ValueError):
            self.prepare(deployments=bad)
        self.assertFalse(self.prepared.exists()); self.assertFalse(self.private.exists())

    async def test_non_treatment_model_endpoint_or_credentials_change_is_rejected(self):
        path = self.configs["candidate"]
        original = path.read_text()
        for mutation in (lambda x: x.update(model="another-model"),
                         lambda x: x.update(upstream_base_url="http://127.0.0.1:19002"),
                         lambda x: x["access"].update(admin_token_sha256=["f" * 64]),
                         lambda x: x.update(request_timeout_s=3)):
            value = json.loads(original); mutation(value)
            path.chmod(0o600); path.write_text(json.dumps(value)); path.chmod(0o400)
            with self.assertRaises(ValueError):
                self.prepare()
        self.assertFalse(self.prepared.exists())

    async def test_private_snapshot_mutation_and_public_manifest_swap_block_run(self):
        self.prepare()
        path = self.private / "candidate.json"
        path.chmod(0o600); path.write_bytes(path.read_bytes() + b" "); path.chmod(0o400)
        with self.assertRaises(ValueError):
            await self.run_release()
        self.assertFalse((self.root / "rollout").exists())

    async def test_stale_candidate_is_not_eligible_or_executable(self):
        candidate = self.prepare()
        with patch.object(release.time, "time_ns", return_value=candidate["expires_at_ns"]):
            self.assertFalse(release.validate_service_release(self.prepared, self.comparison)["eligible"])
            with self.assertRaises(ValueError):
                await self.run_release()

    async def test_input_symlink_writable_config_and_nested_private_output_are_rejected(self):
        path = self.configs["baseline"]
        path.chmod(0o600)
        with self.assertRaises(ValueError):
            self.prepare()
        path.chmod(0o400)
        link = self.root / "config-link"; link.symlink_to(path)
        with self.assertRaises(ValueError):
            self.prepare(configs={**self.configs, "baseline": link})
        with self.assertRaises(ValueError):
            self.prepare(private_dir=self.prepared)

    async def test_existing_candidate_and_rollout_destinations_are_never_replaced(self):
        self.prepare()
        with self.assertRaises(ValueError):
            self.prepare()
        await self.run_release()
        with self.assertRaises(FileExistsError):
            await self.run_release()

    async def test_prepare_never_writes_into_or_around_accepted_comparison(self):
        before = {path.relative_to(self.comparison).as_posix(): path.read_bytes()
                  for path in self.comparison.rglob("*") if path.is_file()}
        original = self.prepared
        for destination, private in ((self.comparison / "candidate", self.private),
                                     (self.prepared, self.comparison / "private"),
                                     (self.comparison.parent, self.private),
                                     (self.prepared, self.comparison.parent)):
            self.prepared = destination
            with self.subTest(destination=destination, private=private), self.assertRaises(ValueError):
                self.prepare(private_dir=private)
            after = {path.relative_to(self.comparison).as_posix(): path.read_bytes()
                     for path in self.comparison.rglob("*") if path.is_file()}
            self.assertEqual(before, after)
            self.assertFalse((self.comparison / "candidate").exists())
            self.assertFalse((self.comparison / "private").exists())
        self.prepared = original
        self.assertFalse(self.prepared.exists()); self.assertFalse(self.private.exists())

    async def test_exclusive_owner_lock_prevents_any_canary_or_switch(self):
        self.prepare()
        with release._lock(self.private):
            with self.assertRaisesRegex(ValueError, "active rollout"):
                await self.run_release()
        self.assertFalse((self.root / "rollout").exists())

    async def test_saved_comparison_report_is_not_the_qualification_source(self):
        self.prepare()
        (self.comparison / "report.json").write_text('{"passed":false}')
        self.assertTrue(release.validate_service_release(self.prepared, self.comparison)["eligible"])
        path = self.comparison / "execution.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            release.validate_service_release(self.prepared, self.comparison)

    async def test_unsealed_changes_and_unknown_files_are_rejected(self):
        self.prepare(); await self.run_release()
        root = self.root / "rollout"
        path = root / "execution.json"; raw = path.read_bytes()
        path.write_bytes(raw + b" ")
        with self.assertRaises(ValueError):
            release.replay_service_release(root)
        path.write_bytes(raw)
        extra = root / "unplanned.json"; extra.write_text("{}")
        with self.assertRaises(ValueError):
            release.replay_service_release(root)

    async def test_resealed_success_without_activation_is_rejected(self):
        self.prepare(); await self.run_release()
        def change(value):
            stage = value["stages"][1]
            stage.update(activation_started=False, activation_completed=False, activation_settled=False)
            value["events"] = [row for row in value["events"] if row["event"] != "candidate_switch_started"]
            for index, row in enumerate(value["events"], 1):
                row["sequence"] = index
        self.mutate_execution(change)
        with self.assertRaises(ValueError):
            release.replay_service_release(self.root / "rollout")

    async def test_resealed_false_restore_success_without_completed_canary_is_rejected(self):
        self.prepare(); self.fail_stages.update(("candidate", "restore")); await self.run_release()
        def change(value):
            value["stages"][2].update(finished=True, error_code=None)
            value["events"][-1]["event"] = "restore_verified"
        self.mutate_execution(change)
        with self.assertRaises(ValueError):
            release.replay_service_release(self.root / "rollout")

    async def test_resealed_partial_evidence_for_unattempted_restore_is_rejected(self):
        self.prepare(); await self.run_release()
        root = self.root / "rollout"
        (root / "probes" / "restore").mkdir()
        (root / "probes" / "restore" / "plan.json").write_text('{}')
        self.reseal()
        with self.assertRaises(ValueError):
            release.replay_service_release(root)

    async def test_reordered_transition_log_cannot_be_resealed_into_success(self):
        self.prepare(); await self.run_release()
        self.mutate_execution(lambda value: value["events"].reverse())
        with self.assertRaises(ValueError):
            release.replay_service_release(self.root / "rollout")

    async def test_canary_must_cover_every_compared_tenant_once_within_deadline(self):
        self.prepare()
        for plan in (private_plan(1), private_plan(3)):
            with self.assertRaises(ValueError):
                await self.run_release(plan=plan)
        plan = copy.deepcopy(self.plan); plan["requests"][0]["deadline_s"] = 46
        with self.assertRaises(ValueError):
            await self.run_release(plan=plan)

    async def test_inspector_image_or_private_config_mismatch_triggers_observed_restore(self):
        self.prepare()
        async def inspect(arm, path):
            value = await self.inspect(arm, path)
            if arm == "candidate":
                value["image_id"] = "sha256:" + "f" * 64
            return value
        result = await self.run_release(inspect_deployment=inspect)
        self.assertEqual(result["outcome"], "restored")
        self.assertEqual(result["execution"]["stages"][1]["error_code"], "inspect_failed")


if __name__ == "__main__":
    unittest.main()
