"""Public gateway CLI and configuration-only execution boundaries."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ServiceCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="specpilot-service-cli-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = self.root / "service.json"
        self.value = {"schema_version": 1, "upstream_base_url": "http://127.0.0.1:12345",
                      "model": "service-cli-fixture"}
        self.config.write_text(json.dumps(self.value))

    def invoke(self, action="validate", *args):
        return subprocess.run([sys.executable, "-m", "specpilot", "service", action,
                               "--config", str(self.config), *map(str, args)],
                              cwd=ROOT, text=True, capture_output=True, timeout=20, check=False)

    def test_validate_is_read_only_without_starting_or_contacting_a_backend(self):
        original = self.config.read_bytes()
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)["passed"])
        self.assertEqual(self.config.read_bytes(), original)
        self.assertEqual(list(self.root.iterdir()), [self.config])

    def test_validate_new_output_matches_stdout(self):
        original = self.config.read_bytes()
        output = self.root / "reports" / "validated.json"
        result = self.invoke("validate", "--output", output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(output.read_text()), json.loads(result.stdout))
        self.assertEqual(self.config.read_bytes(), original)

    def test_validation_cannot_overwrite_config_or_existing_report(self):
        existing = self.root / "old.json"
        existing.write_bytes(b"retained existing report\n")
        for output in (self.config, existing):
            with self.subTest(output=output.name):
                original = output.read_bytes()
                result = self.invoke("validate", "--output", output)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertEqual(output.read_bytes(), original)

    def test_validation_rejects_config_alias_outputs(self):
        original = self.config.read_bytes()
        symlink = self.root / "alias-link.json"
        symlink.symlink_to(self.config)
        hardlink = self.root / "alias-hardlink.json"
        os.link(self.config, hardlink)
        for output in (symlink, hardlink):
            with self.subTest(output=output.name):
                result = self.invoke("validate", "--output", output)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertEqual(self.config.read_bytes(), original)

    def test_invalid_config_returns_nonzero_without_creating_report(self):
        variants = [
            {**self.value, "unknown_secret": "private-config-canary"},
            {**self.value, "upstream_base_url": "https://example.invalid/v1"},
            {**self.value, "max_active_requests": 0},
            {**self.value, "max_queued_requests": -1},
            {**self.value, "request_timeout_s": float("nan")},
            {**self.value, "max_request_bytes": True},
        ]
        for index, value in enumerate(variants):
            with self.subTest(index=index):
                self.config.write_text(json.dumps(value))
                output = self.root / f"invalid-{index}.json"
                result = self.invoke("validate", "--output", output)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertFalse(output.exists())
                self.assertNotIn("private-config-canary", result.stderr + result.stdout)

    def test_duplicate_json_keys_are_rejected(self):
        self.config.write_text('{"schema_version":1,"model":"a","model":"b",'
                               '"upstream_base_url":"http://127.0.0.1:12345"}')
        result = self.invoke()
        self.assertEqual(result.returncode, 2, result.stdout)

    def test_missing_configuration_is_not_created(self):
        self.config.unlink()
        result = self.invoke()
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertFalse(self.config.exists())

    def test_non_loopback_bind_is_rejected_before_start(self):
        output = self.root / "not-started"
        result = self.invoke("serve", "--output-dir", output, "--host", "0.0.0.0")
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertFalse(output.exists())

    def test_invalid_port_is_rejected_before_creating_evidence(self):
        for port in ("0", "65536", "-1"):
            with self.subTest(port=port):
                output = self.root / ("not-started-" + port)
                result = self.invoke("serve", "--output-dir", output, "--port", port)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertFalse(output.exists())

    def test_existing_evidence_is_not_replaced(self):
        output = self.root / "existing-run"
        output.mkdir()
        marker = output / "keep.txt"
        marker.write_bytes(b"existing evidence\n")
        result = self.invoke("serve", "--output-dir", output)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertEqual(marker.read_bytes(), b"existing evidence\n")

    def test_help_and_modules_work_without_optional_service_dependencies(self):
        result = subprocess.run([sys.executable, "-S", "-m", "specpilot", "service", "serve", "--help"],
                                cwd=ROOT, text=True, capture_output=True, timeout=10, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        probe = subprocess.run([sys.executable, "-S", "-c",
            "import sys; from specpilot import service, service_backend, admission; "
            "assert 'httpx' not in sys.modules and 'uvicorn' not in sys.modules; "
            "assert callable(service.create_app) and callable(service_backend.relay_chat) "
            "and callable(admission.AdmissionGate)"],
            cwd=ROOT, text=True, capture_output=True, timeout=10, check=False)
        self.assertEqual(probe.returncode, 0, probe.stderr)


if __name__ == "__main__":
    unittest.main()
