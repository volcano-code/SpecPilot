"""Actual local paired-policy protocol and bounded hosted artifact contracts."""
import asyncio
from collections import Counter
import copy
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from specpilot.application_workload import public_plan, validate_application_plan
from scripts.validate_application import INPUT_CANARY, TENANTS, application_upstream
from scripts.validate_application_comparison import (
    ApplicationComparisonAcceptance, MAX_ARTIFACT_BYTES, MAX_ARTIFACT_FILES,
    OFFERED_PER_RUN, PAIRS, SUMMARY, TOTAL_BACKEND, TOTAL_OFFERED,
    apply_fixture_policy, fixture_plan, fixture_protocol, verify_artifacts,
)
from scripts.validate_service import wait_for
from scripts.validate_service_deployment import LOG_BACKUPS, LOG_MAX_BYTES, seal_artifacts
from scripts.validate_tenancy import TenantGateway


class PairedFixtureTests(unittest.TestCase):
    def test_fixed_private_workload_and_numeric_policy_have_no_arm_dependent_inputs(self):
        from specpilot.application_experiment import application_experiment_slots
        plan = validate_application_plan(fixture_plan())
        protocol = fixture_protocol()
        self.assertEqual(len(plan["requests"]), OFFERED_PER_RUN)
        self.assertEqual(Counter(row["workload"] for row in plan["requests"]), {"coding": 4, "rag": 4})
        schedule = public_plan(plan)
        encoded = json.dumps(schedule)
        self.assertNotIn(INPUT_CANARY, encoded)
        self.assertNotIn("model", encoded)
        self.assertNotIn("messages", encoded)
        self.assertNotIn("sha256", encoded)
        slots = application_experiment_slots(protocol)
        self.assertEqual(len(slots), PAIRS * 2)
        self.assertEqual(len({row["slot_id"] for row in slots}), PAIRS * 2)
        self.assertEqual(Counter(row["arm"] for row in slots), {"baseline": PAIRS, "candidate": PAIRS})
        self.assertEqual(protocol["arms"]["baseline"]["max_queued_requests"], 2)
        self.assertEqual(protocol["arms"]["candidate"]["max_queued_requests"], 6)
        first_arms = [row["arm"] for row in slots if row["position"] == 0]
        self.assertLessEqual(abs(first_arms.count("baseline") - first_arms.count("candidate")), 1)

    def test_private_policy_construction_snapshots_and_rejects_wrong_tenant_order(self):
        original = {"access": {"tenants": [{"tenant_id": tenant, "token_sha256": ["private"]}
                                          for tenant in TENANTS]},
                    "model": "private-model", "upstream_base_url": "http://127.0.0.1:1234"}
        snapshot = copy.deepcopy(original)
        policy = fixture_protocol()["arms"]["candidate"]
        result = apply_fixture_policy(original, policy)
        self.assertEqual(original, snapshot)
        self.assertEqual(result["model"], original["model"])
        self.assertEqual(result["access"]["tenants"][0]["max_queued_requests"], 3)
        wrong = copy.deepcopy(original)
        wrong["access"]["tenants"].reverse()
        with self.assertRaises(ValueError):
            apply_fixture_policy(wrong, policy)


class ComparisonUploadTests(unittest.TestCase):
    def evidence(self, root):
        (root / SUMMARY).write_text(json.dumps({"passed": False, "safe_to_upload": True,
            "privacy": {"scan_complete": True, "secrets_included": False}}))
        (root / "facts.json").write_text('{"observed":true}\n')
        seal_artifacts(root)

    def test_changed_or_new_unscanned_evidence_blocks_upload(self):
        for change in (lambda root: (root / "facts.json").write_text("changed"),
                       lambda root: (root / "new.txt").write_text("unscanned")):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                self.evidence(root)
                self.assertTrue(verify_artifacts(root))
                change(root)
                with self.assertRaises(ValueError):
                    verify_artifacts(root)

    def test_scan_completion_and_symlinks_cannot_be_overridden_by_a_new_seal(self):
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

    def test_sanitized_failure_cannot_claim_comparison_acceptance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            acceptance = ApplicationComparisonAcceptance(root, "unused-fixture-image")
            (root / "leak.txt").write_text(INPUT_CANARY)
            acceptance.cleanup()
            self.assertEqual(acceptance.finish(), 1)
            self.assertTrue(verify_artifacts(root))
            report = json.loads((root / SUMMARY).read_text())
            self.assertIs(report["passed"], False)
            for key in ("comparison_execution_verified", "regression_gate_verified",
                        "application_execution_verified", "container_execution_verified",
                        "tls_execution_verified", "two_hour_soak_completed"):
                self.assertIs(report[key], False)
            self.assertEqual(report["privacy"]["files_requiring_redaction"], 1)

    def test_cleanup_failure_revokes_completed_protocol_claim(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            acceptance = ApplicationComparisonAcceptance(root, "unused-fixture-image")
            for key in ("comparison_protocol_complete", "comparison_execution_verified", "regression_gate_verified",
                        "application_execution_verified", "offered_accounting_verified", "container_execution_verified",
                        "tls_execution_verified", "prometheus_execution_verified", "grafana_execution_verified"):
                acceptance.report[key] = True
            acceptance.report["checks"].append({"name": "owned_cleanup", "passed": False})
            acceptance.cleanup()
            self.assertEqual(acceptance.finish(), 1)
            report = json.loads((root / SUMMARY).read_text())
            self.assertIs(report["comparison_execution_verified"], False)
            self.assertIs(report["regression_gate_verified"], False)


class LocalComparison(ApplicationComparisonAcceptance):
    """Run actual managed Uvicorn processes; never assert Docker or TLS."""

    def __init__(self, output, upstream):
        super().__init__(output, "unused-local-protocol-image")
        self.process = None
        self.logs = []
        self.uid, self.gid = os.getuid(), os.getgid()
        if os.getuid() == 0:
            os.chown(self.state, self.uid, self.gid)
        template = TenantGateway(self.private_root, upstream)
        template.config.update(request_timeout_s=10, max_request_bytes=32768, max_output_tokens=64,
            operational_log={"max_bytes": LOG_MAX_BYTES, "backup_count": LOG_BACKUPS})
        for tenant, alias in zip(template.config["access"]["tenants"], TENANTS, strict=True):
            tenant.update(tenant_id=alias, request_timeout_s=10, max_request_bytes=32768, max_output_tokens=64)
        self.keys = {"admin": template.keys["admin"], "tenant": template.keys["a"],
                     "secondary": template.keys["b"]}
        self.canaries.extend(template.canaries)
        self.local_fixture_canaries = list(template.canaries)
        for arm, policy in self.protocol_value["arms"].items():
            value = apply_fixture_policy(template.config, policy)
            self.config_values[arm] = value
            path = self.private_root / (arm + ".json")
            self.private_file(path, json.dumps(value).encode())
            self.config_paths[arm] = path
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            self.port = reservation.getsockname()[1]

    def connections(self):
        endpoint = f"http://127.0.0.1:{self.port}"
        return {arm: {"base_url": endpoint, "admin_base_url": endpoint,
            "credentials": {TENANTS[0]: self.keys["tenant"], TENANTS[1]: self.keys["secondary"]},
            "admin_token": self.keys["admin"], "ca_file": None} for arm in self.protocol_value["arms"]}

    def get(self, path, role=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=.75)
        headers = {"Connection": "close"}
        if role is not None:
            headers["Authorization"] = "Bearer " + self.keys[role]
        try:
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            return response.status, response.read(), dict(response.getheaders())
        finally:
            connection.close()

    def activate_slot(self, slot):
        if self.process is not None:
            raise AssertionError("Prior local gateway was not reaped")
        self.active_arm = slot["arm"]
        self.logs = [(self.private_root / (slot["slot_id"] + suffix)).open("xb")
                     for suffix in ("-stdout.log", "-stderr.log")]
        self.process = subprocess.Popen([sys.executable, "-m", "specpilot", "service", "managed",
            "--config", str(self.config_paths[slot["arm"]]), "--state-dir", str(self.state),
            "--port", str(self.port)], cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ, PYTHONUNBUFFERED="1"), start_new_session=True,
            stdout=self.logs[0], stderr=self.logs[1])

        def ready():
            if self.process.poll() is not None:
                raise AssertionError("Local managed gateway exited before readiness")
            try:
                return self.get("/readyz")[0] == 200
            except (OSError, http.client.HTTPException):
                return False

        wait_for(ready, label="local paired gateway readiness")
        state = self.status()
        self.require(slot["slot_id"] + "_actual_fresh_managed_gateway",
            state["run_id"] not in self.gateway_ids and state["counters"]["requests_seen"] == 0)
        self.current_gateway_run_id = state["run_id"]
        self.gateway_ids.add(state["run_id"])
        self.compose_ids["gateway"] = slot["slot_id"]

    def monitoring(self, *, completed=None):
        self.require("local_observed_completion_counter", self.status()["counters"]["requests_completed"] == completed)

    def audit_gateway_logs(self, slot):
        streams = [(self.private_root / (slot["slot_id"] + suffix)).read_bytes()
                   for suffix in ("-stdout.log", "-stderr.log")]
        self.require(slot["slot_id"] + "_local_gateway_logs_have_no_private_canaries",
                     all(secret.encode() not in stream for stream in streams for secret in self.canaries))

    def stop(self, name, label):
        if self.process is None:
            return
        try:
            self.process.terminate()
            self.process.wait(timeout=8)
            self.require(label + "_local_process_terminated_cleanly", self.process.returncode in (0, -signal.SIGTERM))
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=3)
            self.process = None
            for stream in self.logs:
                stream.close()
            self.logs = []

    def close(self):
        try:
            self.stop("local", "cleanup")
        finally:
            self.private.cleanup()


class ActualLocalPairedProtocolTests(unittest.TestCase):
    def test_five_pairs_use_actual_fresh_processes_and_complete_offered_accounting(self):
        from specpilot.application_experiment import replay_application_experiment
        with tempfile.TemporaryDirectory() as temporary, application_upstream() as upstream:
            evidence = Path(temporary) / "evidence"
            evidence.mkdir()
            acceptance = LocalComparison(evidence, upstream)
            try:
                result = asyncio.run(acceptance.dispatch_comparison(upstream))
                self.assertEqual(result["decision"], "pass")
                self.assertIs(result["passed"], True)
                self.assertIs(result["coverage_complete"], True)
                self.assertEqual(result["planned_pairs"], PAIRS)
                self.assertEqual(replay_application_experiment(acceptance.comparison_directory), result)
                cli = subprocess.run([sys.executable, "-m", "specpilot", "application", "experiment", "report",
                    "--run-dir", str(acceptance.comparison_directory)], cwd=Path(__file__).resolve().parents[1],
                    capture_output=True, timeout=30, check=False)
                self.assertEqual(cli.returncode, 0, cli.stderr.decode())
                self.assertEqual(json.loads(cli.stdout), result)
                acceptance.diagnostic_gate_reevaluations(result)
                self.assertEqual(acceptance.report["diagnostic_reevaluations"]["reversed_arms_decision"], "regression")
                self.assertEqual(acceptance.report["diagnostic_reevaluations"]["missing_slot_decision"], "inconclusive")
                self.assertEqual(acceptance.report["diagnostic_reevaluations"]["additional_runs_executed"], 0)
                self.assertEqual(len(acceptance.executions), PAIRS * 2)
                self.assertEqual(len(acceptance.gateway_ids), PAIRS * 2)
                self.assertEqual(len(acceptance.run_directories()), PAIRS * 2)
                self.assertEqual(sum(row["result"]["offered"] for row in acceptance.executions), TOTAL_OFFERED)
                self.assertEqual(sum(row["result"]["good_requests"] for row in acceptance.executions), TOTAL_BACKEND)
                self.assertEqual(len(set().union(*(row["gateway_ids"] for row in acceptance.executions))), TOTAL_OFFERED)
                self.assertEqual(len(upstream.snapshot()), TOTAL_BACKEND)
                self.assertTrue(all(row["valid"] and row["finished"] and not row["disconnected"]
                                    for row in upstream.snapshot()))
                self.assertTrue(all(not any(row.values()) for row in upstream.header_records))
                self.assertTrue(all(row["passed"] for row in acceptance.report["checks"]))
                for name in ("container_execution_verified", "tls_execution_verified",
                             "prometheus_execution_verified", "grafana_execution_verified",
                             "two_hour_soak_completed", "performance_claims_allowed"):
                    self.assertIs(acceptance.report[name], False)
                for path in evidence.rglob("*"):
                    if path.is_file():
                        self.assertTrue(all(secret.encode() not in path.read_bytes()
                                            for secret in acceptance.canaries))
            finally:
                acceptance.close()


if __name__ == "__main__":
    unittest.main()
