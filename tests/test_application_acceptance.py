"""Actual local application protocol plus boundaries of the Docker validator."""
from collections import Counter
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.application_workload import public_plan, validate_application_plan
from specpilot.observability import replay_observations
from scripts.validate_application import (
    ApplicationAcceptance, ApplicationUpstream, INPUT_CANARY, MAX_ARTIFACT_BYTES,
    MAX_ARTIFACT_FILES, SUMMARY, TENANTS, application_upstream, fixture_plan,
    payload_key, verify_artifacts,
)
from scripts.validate_service_deployment import seal_artifacts
from scripts.validate_service_stack import StackAcceptance
from scripts.validate_tenancy import TenantGateway


class ApplicationFixturePlanTests(unittest.TestCase):
    def test_fixed_plan_covers_all_offered_requests_and_private_inputs_stay_private(self):
        counts = []
        for name in ("balanced", "tenant-burst", "stream-gap", "client-queue",
                     "partial-failure", "recovery", "wrong-ca"):
            with self.subTest(case=name):
                plan, modes = fixture_plan(name)
                validated = validate_application_plan(plan)
                counts.append(len(validated["requests"]))
                self.assertEqual(len(modes), len(validated["requests"]))
                self.assertTrue(all(set(row) == {"tenant", "workload", "arrival_s", "messages",
                    "max_tokens", "deadline_s", "slo"} for row in validated["requests"]))
                public = public_plan(validated)
                encoded = json.dumps(public)
                self.assertNotIn(INPUT_CANARY, encoded)
                self.assertNotIn("messages", encoded)
                self.assertNotIn("sha256", encoded)
                self.assertEqual([row["request_id"] for row in public["requests"]],
                                 [f"r{index + 1:06d}" for index in range(len(modes))])
        self.assertEqual(counts, [8, 8, 2, 3, 2, 2, 2])
        self.assertEqual(sum(counts), 27)

    def test_fixture_dispatch_map_rejects_duplicate_payloads_and_unknown_modes(self):
        upstream = ApplicationUpstream()
        try:
            plan, modes = fixture_plan("recovery")
            upstream.configure(plan, modes)
            duplicate = copy.deepcopy(plan)
            duplicate["requests"][1] = copy.deepcopy(duplicate["requests"][0])
            for value, behaviors in ((duplicate, modes), (plan, ["success"]),
                                      (plan, ["success", "unbounded"])):
                with self.subTest(behaviors=behaviors), self.assertRaises(ValueError):
                    upstream.configure(value, behaviors)
        finally:
            upstream.server_close()

    def test_payload_binding_includes_exact_messages_model_and_output_limit(self):
        plan, _ = fixture_plan("recovery")
        original = {"model": plan["model"], **plan["requests"][0]}
        key = payload_key(original)
        for change in ({"model": "other"}, {"max_tokens": 16},
                       {"messages": [{"role": "user", "content": "different private text"}]}):
            self.assertNotEqual(key, payload_key(original | change))
        self.assertEqual(key, payload_key(original | {"temperature": 0, "stream": True}))


class ApplicationUploadTests(unittest.TestCase):
    def evidence(self, root):
        (root / SUMMARY).write_text(json.dumps({"passed": False, "safe_to_upload": True,
            "privacy": {"scan_complete": True, "secrets_included": False}}))
        (root / "facts.json").write_text('{"observed":true}\n')
        seal_artifacts(root)

    def test_hash_mutation_and_new_unscanned_file_block_upload(self):
        for mutation in (lambda root: (root / "facts.json").write_text("changed"),
                         lambda root: (root / "new.txt").write_text("unscanned")):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                self.evidence(root)
                self.assertTrue(verify_artifacts(root))
                mutation(root)
                with self.assertRaises(ValueError):
                    verify_artifacts(root)

    def test_incomplete_scan_or_symlink_blocks_upload_even_with_new_hash_seal(self):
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

    def test_file_count_and_byte_budgets_are_independent_upload_requirements(self):
        for count, size in ((1, MAX_ARTIFACT_BYTES), (MAX_ARTIFACT_FILES, 1)):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                self.evidence(root)
                for index in range(count):
                    (root / f"extra-{index}.bin").write_bytes(b"x" * size)
                seal_artifacts(root)
                with self.assertRaises(ValueError):
                    verify_artifacts(root)

    def test_sanitized_failure_cannot_claim_application_or_container_acceptance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            acceptance = ApplicationAcceptance(root, "unused-fixture-image")
            (root / "leak.txt").write_text(INPUT_CANARY)
            acceptance.cleanup()
            self.assertEqual(acceptance.finish(), 1)
            self.assertTrue(verify_artifacts(root))
            report = json.loads((root / SUMMARY).read_text())
            self.assertFalse(report["passed"])
            for name in ("application_execution_verified", "offered_accounting_verified",
                         "container_execution_verified", "tls_execution_verified",
                         "two_hour_soak_completed", "semantic_quality_verified"):
                self.assertIs(report[name], False)
            self.assertEqual(report["privacy"]["files_requiring_redaction"], 1)
            self.assertNotIn(INPUT_CANARY, (root / "leak.txt").read_text())

    def test_completed_protocol_cannot_override_later_cleanup_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            acceptance = ApplicationAcceptance(root, "unused-fixture-image")
            for key in ("application_execution_verified", "offered_accounting_verified",
                        "application_protocol_complete", "container_execution_verified",
                        "tls_execution_verified", "prometheus_execution_verified", "grafana_execution_verified"):
                acceptance.report[key] = True
            acceptance.report["checks"].append({"name": "owned_cleanup", "passed": False})
            acceptance.cleanup()
            self.assertEqual(acceptance.finish(), 1)
            report = json.loads((root / SUMMARY).read_text())
            self.assertIs(report["application_execution_verified"], False)
            self.assertIs(report["offered_accounting_verified"], False)


class MonitoringExpectedCounterTests(unittest.TestCase):
    def test_invalid_expected_count_fails_before_external_api_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = StackAcceptance(Path(temporary), "unused-fixture-image")
            try:
                with patch.object(acceptance, "poll_api", side_effect=AssertionError("must not call network")):
                    for value in (True, -1, 1.5, "18", float("inf")):
                        with self.subTest(value=value), self.assertRaises(ValueError):
                            acceptance.monitoring(completed=value)
            finally:
                acceptance.private.cleanup()


class ActualLocalApplicationProtocolTests(unittest.TestCase):
    def test_six_application_cases_through_real_uvicorn_before_docker_gate(self):
        """Local HTTP checks counts/lifecycle; it never asserts Docker or TLS."""
        with tempfile.TemporaryDirectory() as temporary, application_upstream() as upstream:
            root = Path(temporary)
            gateway_dir, evidence = root / "gateway-process", root / "evidence"
            gateway_dir.mkdir()
            evidence.mkdir()
            gateway = TenantGateway(gateway_dir, upstream)
            gateway.config.update(request_timeout_s=10, max_request_bytes=32768, max_output_tokens=64)
            for policy, tenant in zip(gateway.config["access"]["tenants"], TENANTS):
                policy.update(tenant_id=tenant, request_timeout_s=10, max_request_bytes=32768, max_output_tokens=64)
            acceptance = ApplicationAcceptance(evidence, "unused-local-protocol-image")
            acceptance.keys = {"admin": gateway.keys["admin"], "tenant": gateway.keys["a"],
                               "secondary": gateway.keys["b"]}
            acceptance.canaries.extend(gateway.canaries)

            def get(path, role=None):
                key = {"admin": "admin", "tenant": "a", "secondary": "b"}.get(role)
                status, value = gateway.get(path, key=key)
                return status, json.dumps(value).encode(), {}

            try:
                with gateway, patch.object(acceptance, "get", side_effect=get), \
                     patch.object(acceptance, "application_endpoint", return_value={
                         "base_url": f"http://127.0.0.1:{gateway.port}", "ca_file": None}):
                    for case in ("balanced", "tenant-burst", "stream-gap", "client-queue", "partial-failure", "recovery"):
                        acceptance.run_case(case, upstream)
                    state = acceptance.status()
                    self.assertEqual(state["counters"]["requests_seen"], 24)
                    self.assertEqual(state["counters"]["requests_completed"], 18)
                    self.assertEqual(state["counters"]["requests_failed"], 6)
                capture = replay_observations(gateway_dir / "gateway/observations")
                self.assertTrue(capture["capture_complete"])
                self.assertEqual(capture["counts"]["requests_registered"], 24)
                self.assertEqual(capture["counts"]["attempts_started"], 20)
                gateway_ids = {row["request_id"] for row in capture["requests"]}
                deliveries = [delivery for execution in acceptance.executions
                    for delivery in json.loads((execution["directory"] / "delivery.json").read_text())["requests"]]
                self.assertEqual(len(deliveries), 25)
                joined = [row["gateway_request_id"] for row in deliveries if row["gateway_request_id"]]
                self.assertEqual(len(joined), len(set(joined)))
                self.assertEqual(set(joined), gateway_ids)
                self.assertEqual(sum(row["attempted"] for row in deliveries), 24)
                self.assertEqual(Counter(row["outcome"] for row in deliveries), {
                    "completed": 18, "http_error": 4, "client_queue_timeout": 1, "timeout": 1, "protocol_error": 1})
                self.assertEqual(len(upstream.snapshot()), 20)
                self.assertTrue(all(row["valid"] and row["finished"] and not row.get("fixture_wait_expired")
                                    for row in upstream.snapshot()))
                self.assertTrue(all(not any(row.values()) for row in upstream.header_records))
                self.assertIs(acceptance.report["container_execution_verified"], False)
                self.assertIs(acceptance.report["tls_execution_verified"], False)
                for path in evidence.rglob("*"):
                    if path.is_file():
                        self.assertTrue(all(secret.encode() not in path.read_bytes()
                                            for secret in acceptance.canaries))
            finally:
                acceptance.private.cleanup()


if __name__ == "__main__":
    unittest.main()
