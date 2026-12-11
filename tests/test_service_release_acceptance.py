"""Release fixture bounds, upload gates and real local lifecycle regressions."""
import asyncio
import copy
import http.client
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from scripts.validate_application import ApplicationUpstream, INPUT_CANARY, application_upstream
from scripts.validate_service_deployment import seal_artifacts
from scripts.validate_service_release import (
    ADAPTER_COMMAND_BUDGET_S, MAX_ARTIFACT_BYTES, MAX_ARTIFACT_FILES,
    MAX_BACKEND_REQUESTS, PROBE_REQUESTS, SUMMARY, ServiceReleaseAcceptance,
    UnsettledDeploymentMutation, release_probe_plan, settled_adapter_call, verify_artifacts,
)
from tests.test_application_comparison_acceptance import LocalComparison


class ReleaseFixtureBoundaryTests(unittest.TestCase):
    def test_fixture_capacity_is_explicit_bounded_and_rejects_invalid_values(self):
        for value in (0, -1, 129, True, 64.0, "96", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ApplicationUpstream(max_requests=value)
        for value in (1, 64, MAX_BACKEND_REQUESTS, 128):
            with self.subTest(value=value), application_upstream(max_requests=value) as server:
                self.assertEqual(server.max_requests, value)

    def test_live_fixture_rejects_extra_history_without_resetting_prior_records(self):
        plan = release_probe_plan()
        with application_upstream(max_requests=1) as server:
            server.configure(plan, ["success"] * PROBE_REQUESTS)
            for index, request in enumerate(plan["requests"]):
                payload = {key: request[key] for key in ("messages", "max_tokens")}
                payload.update(model=plan["model"], stream=True,
                    stream_options={"include_usage": True}, temperature=0, n=1)
                connection = http.client.HTTPConnection(*server.server_address, timeout=2)
                try:
                    connection.request("POST", "/v1/chat/completions", json.dumps(payload),
                                       {"Content-Type": "application/json"})
                    if index == 0:
                        response = connection.getresponse()
                        self.assertEqual(response.status, 200)
                        self.assertIn(b"[DONE]", response.read())
                    else:
                        with self.assertRaises(http.client.RemoteDisconnected):
                            connection.getresponse()
                finally:
                    connection.close()
            records = server.snapshot()
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["request_id"], "r000001")
            self.assertTrue(records[0]["valid"])
            self.assertEqual(len(server.header_records), 1)

    def test_probe_is_fixed_one_request_per_tenant_and_not_the_overload_campaign(self):
        from specpilot.application_workload import public_plan, validate_application_plan
        plan = validate_application_plan(release_probe_plan())
        self.assertEqual(len(plan["requests"]), PROBE_REQUESTS)
        self.assertEqual({row["tenant"] for row in plan["requests"]}, {"t001", "t002"})
        self.assertEqual({row["workload"] for row in plan["requests"]}, {"coding", "rag"})
        self.assertEqual(plan["max_concurrency"], PROBE_REQUESTS)
        public = json.dumps(public_plan(plan))
        self.assertNotIn(INPUT_CANARY, public)
        self.assertNotIn("messages", public)
        self.assertNotIn("model", public)

    def test_cancelled_adapter_drains_before_any_restore_can_start(self):
        async def scenario():
            lock = asyncio.Lock()
            started, release = threading.Event(), threading.Event()
            order = []

            def candidate():
                started.set()
                if not release.wait(timeout=2):
                    raise TimeoutError("Test did not release the owned adapter")
                order.append("candidate_settled")

            def restore():
                order.append("restore_started")

            first = asyncio.create_task(settled_adapter_call(lock, candidate))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 1))
                first.cancel()
                second = asyncio.create_task(settled_adapter_call(lock, restore))
                await asyncio.sleep(.02)
                self.assertEqual(order, [])
                self.assertFalse(first.done())
                self.assertFalse(second.done())
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await first
                await second
                self.assertEqual(order, ["candidate_settled", "restore_started"])
            finally:
                release.set()
                await asyncio.gather(first, return_exceptions=True)

        asyncio.run(scenario())

    def test_unknown_docker_settlement_blocks_subsequent_automatic_mutations(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = ServiceReleaseAcceptance(Path(temporary), "unused-image")
            try:
                with patch.object(acceptance, "_activate_release",
                    side_effect=subprocess.TimeoutExpired(["docker", "compose", "up"], 1)) as mutation:
                    with self.assertRaises(UnsettledDeploymentMutation):
                        acceptance.activate_release("candidate", Path("private"))
                    with self.assertRaises(UnsettledDeploymentMutation):
                        acceptance.activate_release("baseline", Path("private"))
                    self.assertEqual(mutation.call_count, 1)
                self.assertTrue(acceptance.mutation_settlement_unknown)
                self.assertTrue(acceptance.report["deployment_mutation_settlement_unknown"])
                self.assertIsNone(acceptance._adapter_deadline)
                self.assertEqual(ADAPTER_COMMAND_BUDGET_S, 90)
            finally:
                acceptance.private.cleanup()


class ReleaseUploadTests(unittest.TestCase):
    def evidence(self, root):
        (root / SUMMARY).write_text(json.dumps({"passed": False, "safe_to_upload": True,
            "privacy": {"scan_complete": True, "secrets_included": False}}))
        (root / "facts.json").write_text('{"observed":true}\n')
        seal_artifacts(root)

    def test_changed_or_new_unscanned_files_block_upload(self):
        for mutate in (lambda root: (root / "facts.json").write_text("changed"),
                       lambda root: (root / "new.txt").write_text("unscanned")):
            with self.subTest(mutate=mutate), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                self.evidence(root)
                self.assertTrue(verify_artifacts(root))
                mutate(root)
                with self.assertRaises(ValueError):
                    verify_artifacts(root)

    def test_completed_privacy_scan_and_regular_files_are_mandatory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.evidence(root)
            report = json.loads((root / SUMMARY).read_text())
            report["privacy"]["scan_complete"] = False
            (root / SUMMARY).write_text(json.dumps(report))
            seal_artifacts(root)
            with self.assertRaises(ValueError):
                verify_artifacts(root)
            report["privacy"]["scan_complete"] = True
            (root / SUMMARY).write_text(json.dumps(report))
            (root / "private-link").symlink_to(root / "facts.json")
            seal_artifacts(root)
            with self.assertRaises(ValueError):
                verify_artifacts(root)

    def test_byte_and_file_budgets_independently_block_upload(self):
        for count, size in ((1, MAX_ARTIFACT_BYTES), (MAX_ARTIFACT_FILES, 1)):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                self.evidence(root)
                for index in range(count):
                    (root / f"extra-{index}.bin").write_bytes(b"x" * size)
                seal_artifacts(root)
                with self.assertRaises(ValueError):
                    verify_artifacts(root)

    def test_sanitized_failure_revokes_release_and_recovery_claims(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            acceptance = ServiceReleaseAcceptance(root, "unused-image")
            for name in ("promotion_verified", "failed_candidate_observed", "baseline_restoration_verified",
                         "release_execution_verified", "release_binding_verified", "release_protocol_complete"):
                acceptance.report[name] = True
            (root / "leak.txt").write_text(INPUT_CANARY)
            acceptance.cleanup()
            self.assertEqual(acceptance.finish(), 1)
            self.assertTrue(verify_artifacts(root))
            report = json.loads((root / SUMMARY).read_text())
            self.assertFalse(report["passed"])
            for name in ("promotion_verified", "baseline_restoration_verified", "release_execution_verified",
                         "container_execution_verified", "tls_execution_verified", "two_hour_soak_completed"):
                self.assertIs(report[name], False)
            self.assertEqual(report["privacy"]["files_requiring_redaction"], 1)

    def test_owned_cleanup_failure_revokes_a_completed_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            acceptance = ServiceReleaseAcceptance(root, "unused-image")
            for name in ("comparison_protocol_complete", "comparison_execution_verified", "regression_gate_verified",
                "application_execution_verified", "offered_accounting_verified", "container_execution_verified",
                "tls_execution_verified", "prometheus_execution_verified", "grafana_execution_verified",
                "release_execution_verified", "release_binding_verified", "promotion_verified",
                "failed_candidate_observed", "baseline_restoration_verified", "release_protocol_complete"):
                acceptance.report[name] = True
            acceptance.report["checks"].append({"name": "owned_cleanup", "passed": False})
            acceptance.cleanup()
            self.assertEqual(acceptance.finish(), 1)
            report = json.loads((root / SUMMARY).read_text())
            self.assertIs(report["release_execution_verified"], False)
            self.assertIs(report["baseline_restoration_verified"], False)


class LocalReleaseAcceptance(LocalComparison, ServiceReleaseAcceptance):
    """Real local processes with explicitly synthetic deployment receipt fields.

    Docker image/container/source bindings here are test inputs, not attestations.
    Only the hosted runner is allowed to claim Docker, TLS and monitoring evidence.
    """

    def __init__(self, output, upstream):
        super().__init__(output, upstream)
        self.image_id = "sha256:" + "f" * 64
        self.report["source_context"] = {"git_head": "1" * 40, "git_tree": "2" * 40}
        for path in self.config_paths.values():
            path.chmod(0o400)

    def activate_slot(self, slot):
        super().activate_slot(slot)
        identifier = f"{self.process.pid:064x}"
        self.gateway_container_ids.add(identifier)
        self.compose_ids["gateway"] = identifier
        self.report.setdefault("deployments", []).append({**slot,
            "gateway_run_id": self.current_gateway_run_id, "container_id": identifier,
            "container_image_id": self.image_id, "config_mount_readonly": True,
            "fixture_receipt_not_container_attestation": True})

    def inspect_release_deployment(self, arm, config_path):
        arguments = self.process.args
        actual = Path(arguments[arguments.index("--config") + 1])
        return {"container_id": f"{self.process.pid:064x}", "image_id": self.image_id,
            "config_path": str(actual), "config_readonly": actual.stat().st_mode & 0o222 == 0,
            "running": self.process.poll() is None}


class ActualLocalReleaseTests(unittest.TestCase):
    def test_actual_process_promotion_restoration_and_failed_restoration_are_distinct(self):
        from specpilot.service_release import replay_service_release
        with tempfile.TemporaryDirectory() as temporary, application_upstream(max_requests=MAX_BACKEND_REQUESTS) as upstream:
            output = Path(temporary) / "evidence"
            output.mkdir()
            acceptance = LocalReleaseAcceptance(output, upstream)
            try:
                compared = asyncio.run(acceptance.dispatch_comparison(upstream))
                self.assertTrue(compared["passed"])
                self.assertEqual(len(acceptance.gateway_ids), 10)
                acceptance.prepare_release()
                original_paths = copy.copy(acceptance.config_paths)
                healthy = asyncio.run(acceptance.dispatch_release_scenario("healthy", upstream))
                self.assertEqual(healthy["outcome"], "promoted")
                self.assertTrue(healthy["passed"])
                restored = asyncio.run(acceptance.dispatch_release_scenario("restored", upstream,
                    fault_stages=("candidate",)))
                self.assertEqual(restored["outcome"], "restored")
                self.assertFalse(restored["passed"])
                self.assertTrue(restored["recovery_verified"])
                acceptance.close_release_lifetime()
                self.assertEqual(len(acceptance.release_executions), 5)
                self.assertEqual(len(upstream.snapshot()), 70)
                failed = asyncio.run(acceptance.dispatch_release_scenario("restore-failed", upstream,
                    fault_stages=("candidate", "restore")))
                self.assertEqual(failed["outcome"], "unresolved")
                self.assertFalse(failed["passed"])
                self.assertFalse(failed["recovery_verified"])
                acceptance.close_release_lifetime()
                self.assertEqual(len(acceptance.release_executions), 8)
                self.assertEqual(len(acceptance.gateway_ids), 18)
                self.assertEqual(len(acceptance.run_directories()), 18)
                self.assertEqual(len(upstream.snapshot()), 76)
                original_before_probe = acceptance.before_release_probe

                async def fail_before_candidate_probe(arm, stage, directory):
                    if stage == "candidate":
                        raise RuntimeError("Injected pre-probe failure after the actual candidate switch")
                    await original_before_probe(arm, stage, directory)

                with patch.object(acceptance, "before_release_probe", fail_before_candidate_probe):
                    partial = asyncio.run(acceptance.dispatch_release_scenario("candidate-before-probe-failed", upstream))
                self.assertEqual(partial["outcome"], "restored")
                self.assertTrue(partial["recovery_verified"])
                self.assertFalse(partial["passed"])
                acceptance.close_release_lifetime()
                self.assertEqual(len(acceptance.release_executions), 11)
                self.assertEqual(len(acceptance.gateway_ids), 21)
                self.assertEqual(len(acceptance.run_directories()), 21)
                self.assertEqual(len(upstream.snapshot()), 80)
                partial_rows = acceptance.report["partial_release_lifetimes"]
                self.assertEqual(len(partial_rows), 1)
                self.assertEqual(partial_rows[0]["stage"], "candidate")
                self.assertEqual(partial_rows[0]["gateway_registered"], 0)
                self.assertIsNone(partial_rows[0]["good_requests"])
                self.assertIsNone(partial_rows[0]["missing_canary_outcomes"])
                self.assertFalse(partial_rows[0]["canary_evidence_complete"])
                self.assertTrue(partial_rows[0]["owned_shutdown_completed"])
                self.assertTrue(all(row["valid"] and row["finished"] for row in upstream.snapshot()))
                self.assertTrue(all(not any(row.values()) for row in upstream.header_records))
                self.assertEqual(acceptance.config_paths, original_paths)
                for row in acceptance.release_scenarios:
                    self.assertEqual(replay_service_release(row["directory"]), row["result"])
                self.assertTrue(all(row["passed"] for row in acceptance.report["checks"]))
                for name in ("container_execution_verified", "tls_execution_verified",
                             "prometheus_execution_verified", "grafana_execution_verified",
                             "two_hour_soak_completed", "performance_claims_allowed"):
                    self.assertIs(acceptance.report[name], False)
                for path in output.rglob("*"):
                    if path.is_file():
                        self.assertTrue(all(secret.encode() not in path.read_bytes()
                                            for secret in acceptance.canaries), path.name)
            finally:
                acceptance.close()


if __name__ == "__main__":
    unittest.main()
