"""Exercise the public deployment command without Docker or optional packages."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import unittest

from specpilot.service_access import create_service_key
from .test_service_access import access_data


class ServiceBundleCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.certificates = tempfile.TemporaryDirectory(prefix="specpilot-cli-cert-")
        cls.addClassCleanup(cls.certificates.cleanup)
        root = Path(cls.certificates.name)
        cls.certificate = root / "server.crt"
        cls.private_key = root / "server.key"
        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
            "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1",
            "-keyout", str(cls.private_key), "-out", str(cls.certificate),
        ], check=True, capture_output=True, timeout=20)
        cls.private_key.chmod(0o600)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="specpilot-cli-bundle-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.admin = self.root / "admin.json"
        create_service_key(self.admin)
        self.admin_data = json.loads(self.admin.read_text())
        self.password = secrets.token_urlsafe(32)
        self.password_file = self.root / "password.txt"
        self.password_file.write_text(self.password + "\n", encoding="ascii")
        self.password_file.chmod(0o600)
        self.config = self.root / "service.json"
        self.policy = {
            "upstream_base_url": "http://127.0.0.1:30000", "model": "bundle-fixture",
            "access": access_data(), "operational_log": {"max_bytes": 1024, "backup_count": 2},
        }
        self.policy["access"]["admin_token_sha256"] = [self.admin_data["token_sha256"]]
        self.config.write_text(json.dumps(self.policy), encoding="utf-8")
        self.config.chmod(0o600)
        self.destination = self.root / "deployment"
        self.images = {
            "service": "sha256:" + "a" * 64,
            "proxy": "nginx@sha256:" + "b" * 64,
            "prometheus": "prom/prometheus@sha256:" + "c" * 64,
            "grafana": "grafana/grafana@sha256:" + "d" * 64,
        }

    def command(self, *extra):
        arguments = [
            sys.executable, "-S", "-m", "specpilot", "service", "bundle",
            "--config", str(self.config), "--output-dir", str(self.destination),
            "--tls-cert", str(self.certificate), "--tls-key", str(self.private_key),
            "--admin-key-file", str(self.admin), "--grafana-password-file", str(self.password_file),
        ]
        for component, image in self.images.items():
            arguments += ["--" + component + "-image", image]
        if os.getuid() == 0:
            arguments += ["--uid", "10001", "--gid", "10001"]
        arguments += list(extra)
        # Certificate generation is finished. Bundle preparation must not need
        # any command-line tool, container daemon, or site-packages import.
        result = subprocess.run(arguments, capture_output=True, text=True, timeout=10,
                                cwd=Path(__file__).resolve().parents[1], env={**os.environ, "PATH": ""})
        visible = result.stdout + result.stderr
        for secret in (self.admin_data["token"], self.admin_data["token_sha256"], self.password,
                       hashlib.sha256(self.password.encode()).hexdigest(), self.private_key.read_text()):
            self.assertNotIn(secret, visible)
        for tenant in self.policy["access"]["tenants"]:
            for verifier in tenant["token_sha256"]:
                self.assertNotIn(verifier, visible)
        self.assertNotIn("Traceback", visible)
        return result

    def test_public_command_prepares_private_bundle_with_no_optional_runtime(self):
        result = self.command()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["passed"])
        self.assertTrue(report["configuration_only"])
        self.assertTrue(report["tls_keypair_verified"])
        for field in ("container_execution_verified", "tls_certificate_trust_verified",
                      "tls_certificate_hostname_verified", "gpu_execution_verified",
                      "performance_claims_allowed", "secrets_included", "credential_verifiers_included"):
            self.assertIs(report[field], False)
        self.assertEqual(report["images"], self.images)
        compose = json.loads((self.destination / report["compose_file"]).read_text())
        self.assertEqual(set(compose["services"]), {"gateway", "proxy", "prometheus", "grafana"})
        self.assertEqual((self.destination / "service.json").read_bytes(), self.config.read_bytes())
        self.assertEqual((self.destination / "secrets/prometheus-admin-token").read_text().strip(),
                         self.admin_data["token"])
        self.assertEqual((self.destination / "secrets/grafana-admin-password").read_text().strip(), self.password)
        for path in [self.destination, *self.destination.rglob("*")]:
            self.assertEqual(path.stat().st_mode & 0o777, 0o700 if path.is_dir() else 0o600)

    def test_existing_destination_is_never_replaced(self):
        self.destination.mkdir()
        sentinel = self.destination / "previous-state"
        sentinel.write_bytes(b"preserve prior deployment")
        result = self.command()
        self.assertEqual(result.returncode, 2)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(sentinel.read_bytes(), b"preserve prior deployment")
        self.assertEqual(list(self.destination.iterdir()), [sentinel])

    def test_tenant_key_cannot_be_used_as_prometheus_admin(self):
        tenant_key = self.root / "tenant.json"
        create_service_key(tenant_key)
        data = json.loads(tenant_key.read_text())
        self.policy["access"]["tenants"][0]["token_sha256"] = [data["token_sha256"]]
        self.config.write_text(json.dumps(self.policy))
        result = self.command("--admin-key-file", str(tenant_key))
        self.assertEqual(result.returncode, 2)
        self.assertIn("configured admin key", result.stderr)
        self.assertFalse(self.destination.exists())
        for secret in data.values():
            self.assertNotIn(secret, result.stdout + result.stderr)

    def test_invalid_public_options_do_not_publish_partial_output(self):
        cases = (
            ("--proxy-image", "nginx:latest"),
            ("--https-port", "18080"),
            ("--https-port", "30000"),
            ("--https-host", "private-hostname.example"),
            ("--uid", "0"),
        )
        for arguments in cases:
            with self.subTest(option=arguments[0]):
                result = self.command(*arguments)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(self.destination.exists())
                self.assertEqual(list(self.root.glob(".specpilot-stack-*")), [])

    def test_mismatched_tls_key_rolls_back_private_staging(self):
        self.private_key_copy = self.root / "invalid.key"
        self.private_key_copy.write_bytes(b"invalid-private-key-canary")
        result = self.command("--tls-key", str(self.private_key_copy))
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("invalid-private-key-canary", result.stdout + result.stderr)
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.root.glob(".specpilot-stack-*")), [])


if __name__ == "__main__":
    unittest.main()
