"""Deployment evidence boundaries; these tests do not simulate Docker execution."""

import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import tempfile
import unittest
from unittest.mock import call, patch

from scripts.validate_service_deployment import (DeploymentAcceptance, ROOT_CONTEXT_FILES, SUMMARY, UPLOAD_MANIFEST,
    context_files, parse_metrics, protect_artifacts, sample, seal_artifacts, verify_artifacts)


class BuildContextBoundaryTests(unittest.TestCase):
    def source_tree(self, root):
        for filename in ROOT_CONTEXT_FILES:
            (root / filename).write_text("reviewed project input\n")
        package = root / "specpilot"
        package.mkdir()
        (package / "__init__.py").write_text("__version__ = 'fixture'\n")
        integrations = package / "integrations"
        integrations.mkdir()
        (integrations / "__init__.py").write_text("")
        (integrations / "UPSTREAM_LICENSE").write_text("license\n")

    def test_runtime_keys_models_git_and_non_source_package_files_are_excluded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.source_tree(root)
            for filename in (".env", "service.json", "admin-key.json", "weights.safetensors",
                             "specpilot/config.json", "specpilot/secret.key", ".git/config",
                             "state/runs/fixture/events.jsonl", "specpilot/__pycache__/module.pyc"):
                path = root / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("must not be copied\n")
            selected = {path.relative_to(root).as_posix() for path in context_files(root)}
            self.assertEqual(selected, {*ROOT_CONTEXT_FILES, "specpilot/__init__.py",
                "specpilot/integrations/__init__.py", "specpilot/integrations/UPSTREAM_LICENSE"})

    def test_source_symlink_cannot_smuggle_private_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.source_tree(root)
            private = root / "private.json"
            private.write_text("credential canary\n")
            (root / "specpilot/credential.py").symlink_to(private)
            with self.assertRaises(ValueError):
                context_files(root)


class DeploymentArtifactPrivacyTests(unittest.TestCase):
    def test_injected_tokens_verifiers_and_bodies_are_removed_and_report_stays_failed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            token = secrets.token_urlsafe(32)
            verifier = hashlib.sha256(token.encode()).hexdigest()
            body = "injected-private-response-canary"
            (root / "operational.jsonl").write_text(json.dumps({"injected": [token, verifier, body]}))
            report = {"checks": [], "passed": False, "failure": {"type": "OriginalFailure"},
                      "injected_payload": {"token": token, "body": body}}
            protect_artifacts(report, root, [token, verifier, body])
            combined = (root / "operational.jsonl").read_text() + json.dumps(report)
            self.assertTrue(all(value not in combined for value in (token, verifier, body)))
            self.assertEqual(report["failure"], {"type": "OriginalFailure"})
            self.assertIs(report["passed"], False)
            self.assertIs(report["checks"][-1]["passed"], False)
            self.assertEqual(report["privacy"]["files_requiring_redaction"], 1)
            self.assertIs(report["privacy"]["report_required_redaction"], True)
            self.assertIs(report["privacy"]["secrets_included"], False)

    def test_symlink_is_removed_without_reading_or_modifying_its_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            root = parent / "output"
            root.mkdir()
            private = parent / "key.json"
            private.write_text("private canary")
            (root / "leaking-link").symlink_to(private)
            report = {"checks": [], "passed": False}
            protect_artifacts(report, root, ["private canary"])
            self.assertEqual(private.read_text(), "private canary")
            self.assertFalse((root / "leaking-link").exists())
            self.assertEqual(report["privacy"]["symlinks_removed"], 1)
            self.assertIs(report["checks"][-1]["passed"], False)


class DeploymentUploadGateTests(unittest.TestCase):
    def create_artifacts(self, root):
        report = {"safe_to_upload": True, "passed": False,
                  "privacy": {"scan_complete": True, "secrets_included": False}}
        (root / SUMMARY).write_text(json.dumps(report))
        (root / "evidence.json").write_text(json.dumps({"observed": True}))
        seal_artifacts(root)

    def test_sanitized_failed_validation_can_upload_its_actual_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.create_artifacts(root)
            self.assertIs(verify_artifacts(root), True)
            self.assertIs(json.loads((root / SUMMARY).read_text())["passed"], False)

    def test_changed_evidence_is_blocked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.create_artifacts(root)
            (root / "evidence.json").write_text('{"observed": false}')
            with self.assertRaises(ValueError):
                verify_artifacts(root)

    def test_new_nested_manifest_is_not_exempt_from_hash_checks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.create_artifacts(root)
            (root / "nested").mkdir()
            (root / "nested" / UPLOAD_MANIFEST).write_text("unscanned addition\n")
            with self.assertRaises(ValueError):
                verify_artifacts(root)

    def test_incomplete_scan_is_blocked_even_with_current_file_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.create_artifacts(root)
            report = json.loads((root / SUMMARY).read_text())
            report["privacy"]["scan_complete"] = False
            (root / SUMMARY).write_text(json.dumps(report))
            seal_artifacts(root)
            with self.assertRaises(ValueError):
                verify_artifacts(root)

    def test_manifest_cannot_contain_unscanned_extra_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.create_artifacts(root)
            path = root / UPLOAD_MANIFEST
            manifest = json.loads(path.read_text())
            manifest["unexpected"] = "unscanned content"
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                verify_artifacts(root)


class DeploymentMetricEvidenceTests(unittest.TestCase):
    def test_parser_separates_global_and_tenant_histograms(self):
        raw = (b'# TYPE specpilot_service_request_duration_seconds histogram\n'
            b'specpilot_service_request_duration_seconds_count{outcome="completed"} 16\n'
            b'specpilot_service_tenant_request_duration_seconds_count{tenant_id="deployment-fixture",outcome="completed"} 16\n'
            b'specpilot_service_request_duration_seconds_bucket{outcome="completed",le="+Inf"} 16\n')
        parsed = parse_metrics(raw)
        self.assertEqual(sample(parsed, "request_duration_seconds_count", outcome="completed"), 16)
        self.assertEqual(sample(parsed, "tenant_request_duration_seconds_count",
                                tenant_id="deployment-fixture", outcome="completed"), 16)
        self.assertIsNone(sample(parsed, "request_duration_seconds_count", tenant_id="deployment-fixture", outcome="completed"))

    def test_duplicate_samples_labels_and_nonfinite_values_are_rejected(self):
        for raw in (b'metric 1\nmetric 2\n', b'metric{a="1",a="2"} 1\n',
                    b'metric NaN\n', b'metric +Inf\n', b'metric -1\n',
                    b'metric{a="1"} garbage\n', b'no sample here\n'):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_metrics(raw)


class DeploymentTeardownFailureTests(unittest.TestCase):
    def test_log_collection_timeout_does_not_skip_owned_container_removal(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = DeploymentAcceptance(Path(temporary), "unused-test-image")
            acceptance.containers = ["owned-test-container"]
            with patch("scripts.validate_service_deployment.shutil.which", return_value="docker"), \
                 patch.object(acceptance, "docker", side_effect=[
                     subprocess.TimeoutExpired("docker logs", 1),
                     subprocess.CompletedProcess([], 0, b"", b"")]) as docker:
                acceptance.cleanup()
            self.assertEqual(docker.call_args_list, [
                call("logs", "owned-test-container", required=False),
                call("rm", "--force", "owned-test-container", required=False)])
            checks = {item["name"]: item["passed"] for item in acceptance.report["checks"]}
            self.assertIs(checks["container_output_retrieved_for_privacy_scan"], False)
            self.assertIs(checks["owned_container_removed"], True)
            self.assertFalse(acceptance.private_root.exists())
            self.assertIs(acceptance.report["container_execution_verified"], False)

    def test_container_output_canary_is_a_failed_check_without_retaining_raw_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = DeploymentAcceptance(Path(temporary), "unused-test-image")
            acceptance.containers = ["owned-test-container"]
            canary = secrets.token_urlsafe(32)
            acceptance.canaries.append(canary)
            with patch("scripts.validate_service_deployment.shutil.which", return_value="docker"), \
                 patch.object(acceptance, "docker", side_effect=[
                     subprocess.CompletedProcess([], 0, canary.encode(), b""),
                     subprocess.CompletedProcess([], 0, b"", b"")]):
                acceptance.cleanup()
            checks = {item["name"]: item["passed"] for item in acceptance.report["checks"]}
            self.assertIs(checks["container_output_contains_no_credentials_or_body_canaries"], False)
            self.assertNotIn(canary, json.dumps(acceptance.report))
            self.assertIs(acceptance.report["container_execution_verified"], False)


if __name__ == "__main__":
    unittest.main()
