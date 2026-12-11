"""Unit boundaries for the real-container validator; no simulated Docker pass."""
import copy
import json
from pathlib import Path
import secrets
import subprocess
import tempfile
import unittest
from unittest.mock import call, patch

from scripts.validate_service_deployment import context_files, seal_artifacts
from scripts.validate_service_stack import (ROOT, SUMMARY, UPLOAD_MANIFEST, StackAcceptance,
                                           diagnostic_excerpt, grafana_value, vector_value, verify_artifacts)


class PrometheusVectorEvidenceTests(unittest.TestCase):
    def vector(self):
        return {"status": "success", "data": {"resultType": "vector", "result": [
            {"metric": {"job": "specpilot-service", "instance": "127.0.0.1:18080"},
             "value": [1800000000.25, "6"]}]}}

    def test_query_evidence_requires_exactly_one_expected_job(self):
        self.assertEqual(vector_value(self.vector(), labels={"job": "specpilot-service"}), 6)
        wrong = self.vector()
        wrong["data"]["result"][0]["metric"]["job"] = "other-service"
        multiple = self.vector()
        multiple["data"]["result"].append(copy.deepcopy(multiple["data"]["result"][0]))
        for value in (wrong, multiple, {"status": "success", "data": {"resultType": "vector", "result": []}}):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    vector_value(value, labels={"job": "specpilot-service"})

    def test_nonfinite_or_malformed_samples_cannot_attest_counter_equality(self):
        for sample in ([1, "NaN"], [1, "+Inf"], [1, "-1"], [True, "6"],
                       [float("inf"), "6"], [1, 6], [1], [0, "6"]):
            value = self.vector()
            value["data"]["result"][0]["value"] = sample
            with self.subTest(sample=sample):
                with self.assertRaises(ValueError):
                    vector_value(value, labels={"job": "specpilot-service"})
        with self.assertRaises(ValueError):
            vector_value({"status": "error"}, labels={"job": "specpilot-service"})


class GrafanaBackendEvidenceTests(unittest.TestCase):
    def response(self):
        return {"results": {"A": {"status": 200, "frames": [{"schema": {"refId": "A", "fields": [
            {"name": "Time", "type": "time"}, {"name": "Value", "type": "number"}]},
            "data": {"values": [[1800000000250], [6]]}}]}}}

    def test_backend_frame_value_does_not_confuse_time_with_metric(self):
        value = self.response()
        self.assertEqual(grafana_value(value), 6)
        del value["results"]["A"]["status"]  # Optional in the documented success body.
        self.assertEqual(grafana_value(value), 6)

    def test_missing_ambiguous_or_nonfinite_backend_samples_are_rejected(self):
        for samples in ([], [None], [True], ["6"], [float("nan")], [float("inf")], [-1], [6, 6]):
            value = self.response()
            value["results"]["A"]["frames"][0]["data"]["values"][1] = samples
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                grafana_value(value)
        for mutate in (lambda result: result.update(status=500),
                       lambda result: result.update(error="backend unavailable"),
                       lambda result: result["frames"].append(copy.deepcopy(result["frames"][0])),
                       lambda result: result["frames"][0]["schema"].update(refId="B"),
                       lambda result: result["frames"][0]["schema"]["fields"][1].update(type="time")):
            value = self.response()
            mutate(value["results"]["A"])
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                grafana_value(value)


class PromtoolDiagnosticsTests(unittest.TestCase):
    def test_diagnostic_redaction_precedes_truncation(self):
        secret = "private-credential-prefix-" + secrets.token_urlsafe(32)
        raw = b"x" * 8180 + secret.encode() + b" trailing diagnostics"
        result = diagnostic_excerpt(raw, [secret])
        self.assertTrue(result["canary_present"])
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["text"]), 8192)
        self.assertNotIn("private-credential", result["text"])

    def test_failed_promtool_retains_bounded_sanitized_details_and_privacy_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = StackAcceptance(Path(temporary), "unused-fixture-image")
            secret = secrets.token_urlsafe(48)
            acceptance.canaries.append(secret)
            acceptance.promtool_output(("test", "rules", "/public/rules.yml"),
                                       ("rule mismatch " + secret).encode(), b"x" * 20000, 1)
            acceptance.cleanup()
            details = json.loads((Path(temporary) / "promtool-test-diagnostics.json").read_text())
            self.assertNotIn(secret, json.dumps(details))
            self.assertIn("rule mismatch", details["stdout"]["text"])
            self.assertEqual(len(details["stderr"]["text"]), 8192)
            self.assertTrue(details["stderr"]["truncated"])
            checks = {row["name"]: row["passed"] for row in acceptance.report["checks"]}
            self.assertIs(checks["promtool_output_has_no_credentials_or_body_canaries"], False)


class StackUploadBoundaryTests(unittest.TestCase):
    def artifacts(self, root):
        (root / SUMMARY).write_text(json.dumps({"passed": False, "safe_to_upload": True,
            "privacy": {"scan_complete": True, "secrets_included": False}}))
        (root / "evidence.json").write_text('{"observed":true}\n')
        seal_artifacts(root)

    def test_sanitized_failure_is_retained_without_claiming_a_runtime_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            acceptance = StackAcceptance(root, "unused-fixture-image")
            secret = secrets.token_urlsafe(48)
            acceptance.canaries.append(secret)
            (root / "unexpected.txt").write_text(secret)
            acceptance.cleanup()
            self.assertEqual(acceptance.finish(), 1)
            self.assertTrue(verify_artifacts(root))
            report = json.loads((root / SUMMARY).read_text())
            self.assertFalse(report["passed"])
            for key in ("container_execution_verified", "tls_execution_verified",
                        "prometheus_execution_verified", "grafana_execution_verified",
                        "two_hour_soak_completed"):
                self.assertIs(report[key], False)
            self.assertEqual(report["privacy"]["files_requiring_redaction"], 1)
            self.assertTrue(all(secret not in path.read_text() for path in root.iterdir() if path.is_file()))

    def test_evidence_mutation_or_added_nested_manifest_blocks_upload(self):
        for mutate in (lambda root: (root / "evidence.json").write_text("changed"),
                       lambda root: (root / "nested" / UPLOAD_MANIFEST).write_text("unscanned")):
            with self.subTest(mutate=mutate), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / "nested").mkdir()
                self.artifacts(root)
                self.assertTrue(verify_artifacts(root))
                mutate(root)
                with self.assertRaises(ValueError):
                    verify_artifacts(root)

    def test_hash_seal_does_not_authorize_an_unfinished_scan(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.artifacts(root)
            report = json.loads((root / SUMMARY).read_text())
            report["privacy"]["scan_complete"] = False
            (root / SUMMARY).write_text(json.dumps(report))
            seal_artifacts(root)
            with self.assertRaises(ValueError):
                verify_artifacts(root)

    def test_symlink_cannot_smuggle_a_private_input_into_an_artifact(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            root = parent / "artifact"
            root.mkdir()
            self.artifacts(root)
            private = parent / "private-key"
            private.write_text("private TLS material")
            (root / "leak").symlink_to(private)
            with self.assertRaises(ValueError):
                verify_artifacts(root)


class StackCleanupTests(unittest.TestCase):
    def test_every_one_off_is_named_labelled_and_removed_after_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = StackAcceptance(Path(temporary), "unused-fixture-image")
            completed = subprocess.CompletedProcess([], 0, b"observed result", b"")
            with patch("scripts.validate_service_stack.DeploymentAcceptance.docker", return_value=completed) as docker:
                result = acceptance.docker("run", "--rm", "--network", "none", "fixture-image", "probe", timeout=2)
            self.assertEqual(result.stdout, b"observed result")
            name = next(iter(acceptance.one_offs))
            self.assertEqual(docker.call_args_list, [
                call("run", "--name", name, "--label", acceptance.owner_label,
                     "--rm", "--network", "none", "fixture-image", "probe", timeout=2),
                call("rm", "--force", name, required=False, timeout=15)])
            acceptance.private.cleanup()

    def test_timed_out_one_off_is_swept_before_any_compose_start(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = StackAcceptance(Path(temporary), "unused-fixture-image")
            with patch("scripts.validate_service_stack.DeploymentAcceptance.docker", side_effect=[
                    subprocess.TimeoutExpired("docker run", 1), subprocess.TimeoutExpired("docker rm", 1)]) as docker:
                with self.assertRaises(subprocess.TimeoutExpired):
                    acceptance.docker("run", "--rm", "fixture-image", "promtool", timeout=1)
            name = next(iter(acceptance.one_offs))
            self.assertEqual(docker.call_args_list[-1], call("rm", "--force", name, required=False, timeout=15))
            self.assertFalse(acceptance.compose_started)
            empty = subprocess.CompletedProcess([], 0, b"", b"")
            leftover = subprocess.CompletedProcess([], 0, b"owned-oneoff-id\n", b"")
            with patch("scripts.validate_service_stack.shutil.which", return_value="docker"), \
                 patch.object(acceptance, "compose", side_effect=AssertionError("Compose was never started")), \
                 patch.object(acceptance, "docker", side_effect=[empty, leftover, empty, empty]) as docker:
                acceptance.cleanup()
            scope = "label=" + acceptance.owner_label
            self.assertEqual(docker.call_args_list, [
                call("rm", "--force", name, required=False, timeout=15),
                call("ps", "--all", "--quiet", "--filter", scope),
                call("rm", "--force", "owned-oneoff-id", timeout=15),
                call("ps", "--all", "--quiet", "--filter", scope)])
            checks = {row["name"]: row["passed"] for row in acceptance.report["checks"]}
            self.assertIs(checks["owned_one_off_containers_absent"], True)
            self.assertFalse(acceptance.private_root.exists())

    def test_log_timeout_does_not_skip_owned_compose_teardown(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = StackAcceptance(Path(temporary), "unused-fixture-image")
            acceptance.compose_started = True
            empty = subprocess.CompletedProcess([], 0, b"", b"")
            with patch("scripts.validate_service_stack.shutil.which", return_value="docker"), \
                 patch.object(acceptance, "compose", side_effect=[subprocess.TimeoutExpired("logs", 1), empty]) as compose, \
                 patch.object(acceptance, "docker", return_value=empty) as docker:
                acceptance.cleanup()
            self.assertEqual(compose.call_args_list, [
                call("logs", "--no-color", "--no-log-prefix", required=False),
                call("down", "--volumes", "--remove-orphans", "--timeout", "8", required=False, timeout=45)])
            expected_filter = "label=com.docker.compose.project=" + acceptance.project
            self.assertEqual(docker.call_args_list, [call("ps", "--all", "--quiet", "--filter", expected_filter)] * 2)
            checks = {row["name"]: row["passed"] for row in acceptance.report["checks"]}
            self.assertIs(checks["compose_output_retrieved_for_privacy_scan"], False)
            self.assertIs(checks["owned_compose_project_removed"], True)
            self.assertIs(checks["owned_compose_containers_absent"], True)
            self.assertFalse(acceptance.private_root.exists())

    def test_partial_down_failure_only_removes_containers_in_the_owned_project(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = StackAcceptance(Path(temporary), "unused-fixture-image")
            acceptance.compose_started = True
            empty = subprocess.CompletedProcess([], 0, b"", b"")
            remaining = subprocess.CompletedProcess([], 0, b"owned-container\n", b"")
            with patch("scripts.validate_service_stack.shutil.which", return_value="docker"), \
                 patch.object(acceptance, "compose", side_effect=[empty, subprocess.TimeoutExpired("down", 1)]), \
                 patch.object(acceptance, "docker", side_effect=[remaining, empty, empty]) as docker:
                acceptance.cleanup()
            self.assertEqual(docker.call_args_list[1], call("rm", "--force", "owned-container"))
            self.assertIn("label=com.docker.compose.project=" + acceptance.project, docker.call_args_list[0].args)
            self.assertFalse(acceptance.private_root.exists())


class StackSourceIdentityTests(unittest.TestCase):
    def test_stack_generators_are_in_the_reviewed_image_context(self):
        paths = {path.relative_to(ROOT).as_posix() for path in context_files(ROOT)}
        self.assertIn("specpilot/service_stack.py", paths)
        self.assertIn("specpilot/service_monitoring.py", paths)
        self.assertFalse(any(path.startswith(("configs/", "ci-results/", "tests/", ".git/")) for path in paths))
        self.assertFalse(any(path.endswith((".key", ".pem", "compose.json")) for path in paths))


if __name__ == "__main__":
    unittest.main()
