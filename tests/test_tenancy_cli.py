"""Public key generation and credential-free configuration reports."""

import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TenancyCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="specpilot-tenancy-cli-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.tokens = [secrets.token_urlsafe(32) for _ in range(3)]
        self.verifiers = [hashlib.sha256(value.encode()).hexdigest() for value in self.tokens]
        self.config = self.root / "service-private.json"
        self.value = {
            "schema_version": 1, "upstream_base_url": "http://127.0.0.1:12345", "model": "cli-fixture",
            "max_active_requests": 2, "max_queued_requests": 2,
            "access": {"mode": "bearer", "admin_token_sha256": [self.verifiers[0]], "tenants": [{
                "tenant_id": "fixture-a", "token_sha256": self.verifiers[1:],
                "max_active_requests": 1, "max_queued_requests": 1, "request_timeout_s": 5,
                "max_request_bytes": 1024, "max_output_tokens": 16,
                "requests_per_minute": 60, "burst": 2}]}}
        self.config.write_text(json.dumps(self.value))

    def invoke(self, *args):
        return subprocess.run([sys.executable, "-S", "-m", "specpilot", "service", *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True, timeout=15, check=False)

    def assert_redacted(self, result):
        for value in self.tokens + self.verifiers:
            self.assertNotIn(value, result.stdout + result.stderr)

    def test_keygen_creates_exclusive_private_file_without_printing_token(self):
        key = self.root / "new-key.json"
        original_umask = os.umask(0)
        try:
            result = self.invoke("keygen", "--output", key)
        finally:
            os.umask(original_umask)
        self.assertEqual(result.returncode, 0, result.stderr)
        private, public = json.loads(key.read_text()), json.loads(result.stdout)
        self.assertEqual(set(private), {"token", "token_sha256"})
        self.assertRegex(private["token"], re.compile(r"[A-Za-z0-9_-]{43,128}\Z"))
        self.assertEqual(hashlib.sha256(private["token"].encode()).hexdigest(), private["token_sha256"])
        self.assertEqual(stat.S_IMODE(key.stat().st_mode), 0o600)
        self.assertTrue(public["passed"])
        self.assertEqual(public["operation"], "service_key_create")
        self.assertEqual(public["token_sha256"], private["token_sha256"])
        self.assertEqual(public["file_mode"], "0600")
        self.assertNotIn(private["token"], result.stdout + result.stderr)
        self.assertNotIn(str(key), result.stdout)

    def test_keygen_preserves_existing_file_and_symlink_target(self):
        key = self.root / "retained.json"
        key.write_bytes(b"private existing contents\n")
        alias = self.root / "alias.json"
        alias.symlink_to(key)
        for output in (key, alias):
            with self.subTest(output=output.name):
                result = self.invoke("keygen", "--output", output)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(key.read_bytes(), b"private existing contents\n")
                self.assertNotIn("private existing contents", result.stdout + result.stderr)
        self.assertTrue(alias.is_symlink())

    def test_keygen_requires_existing_parent_and_explicit_output(self):
        missing = self.root / "missing" / "key.json"
        result = self.invoke("keygen", "--output", missing)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(missing.parent.exists())
        result = self.invoke("keygen")
        self.assertEqual(result.returncode, 2)

    def test_bearer_validate_is_read_only_and_redacts_all_verifiers(self):
        original = self.config.read_bytes()
        result = self.invoke("validate", "--config", self.config)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_redacted(result)
        report = json.loads(result.stdout)
        self.assertTrue(report["configuration_only"])
        self.assertFalse(report["credential_verifiers_included"])
        access = report["config"]["access"]
        self.assertEqual(access["admin_key_count"], 1)
        self.assertEqual(access["tenants"][0]["key_count"], 2)
        self.assertEqual(access["tenants"][0]["tenant_id"], "fixture-a")
        self.assertEqual(self.config.read_bytes(), original)
        self.assertEqual(list(self.root.iterdir()), [self.config])

    def test_validation_report_is_safe_and_does_not_replace_existing_files(self):
        output = self.root / "report.json"
        result = self.invoke("validate", "--config", self.config, "--output", output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_redacted(result)
        self.assertEqual(json.loads(output.read_text()), json.loads(result.stdout))
        for target in (self.config, output):
            with self.subTest(target=target.name):
                original = target.read_bytes()
                blocked = self.invoke("validate", "--config", self.config, "--output", target)
                self.assertEqual(blocked.returncode, 2)
                self.assertEqual(target.read_bytes(), original)
                self.assert_redacted(blocked)

    def test_invalid_credential_config_errors_never_echo_secrets(self):
        variants = [
            {**self.value["access"], "admin_token_sha256": [self.tokens[0]]},
            {**self.value["access"], self.tokens[0]: self.verifiers[0]},
            {**self.value["access"], "admin_token_sha256": [self.verifiers[1]]},
        ]
        for index, access in enumerate(variants):
            with self.subTest(index=index):
                self.config.write_text(json.dumps({**self.value, "access": access}))
                output = self.root / f"rejected-{index}.json"
                result = self.invoke("validate", "--config", self.config, "--output", output)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(output.exists())
                self.assert_redacted(result)

    def test_duplicate_secret_key_and_malformed_json_errors_are_sanitized(self):
        for raw in ('{"' + self.tokens[0] + '":1,"' + self.tokens[0] + '":2}',
                    '{"access": "' + self.tokens[0]):
            with self.subTest(kind="duplicate" if raw.endswith("}") else "syntax"):
                self.config.write_text(raw)
                result = self.invoke("validate", "--config", self.config)
                self.assertEqual(result.returncode, 2)
                self.assert_redacted(result)

    def test_keygen_help_and_access_import_need_no_optional_dependencies(self):
        result = self.invoke("keygen", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--output", result.stdout)
        probe = subprocess.run([sys.executable, "-S", "-c",
            "import sys; from specpilot import service_access; "
            "assert callable(service_access.create_service_key); "
            "assert 'httpx' not in sys.modules and 'uvicorn' not in sys.modules"],
            cwd=ROOT, capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(probe.returncode, 0, probe.stderr)


if __name__ == "__main__":
    unittest.main()
