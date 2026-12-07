"""Private bundle generation with real filesystem and TLS key-pair validation.

The PEM pair below is a public, disposable test fixture, never a deployment
credential. These tests do not claim that Compose or a container was executed.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

from specpilot.service import ServiceConfig
from specpilot.service_stack import prepare_stack
from .test_service_access import ADMIN_TOKEN, TENANT_TOKEN, UNKNOWN_TOKEN, access_data, verifier


CERTIFICATE = b"""-----BEGIN CERTIFICATE-----
MIIBpjCCAUugAwIBAgIUJuYOVcf9xQVMHCWOZBWMSCln1HAwCgYIKoZIzj0EAwIw
KDEmMCQGA1UEAwwdc3BlY3BpbG90LXB1YmxpYy10ZXN0LWZpeHR1cmUwHhcNMjYx
MjA3MDUyNzQ5WhcNMjYxMjA4MDUyNzQ5WjAoMSYwJAYDVQQDDB1zcGVjcGlsb3Qt
cHVibGljLXRlc3QtZml4dHVyZTBZMBMGByqGSM49AgEGCCqGSM49AwEHA0IABAc3
FOpdq0+QTxjHPT/UWtrcU+ziQXhNKabhEzrcpWYlOzYGns8YbD9iYD+axoDioebz
etfgi2S3NbPIwb6BuXyjUzBRMB0GA1UdDgQWBBQRZZ2WumoeXXL2tRVS1nRdAjui
ETAfBgNVHSMEGDAWgBQRZZ2WumoeXXL2tRVS1nRdAjuiETAPBgNVHRMBAf8EBTAD
AQH/MAoGCCqGSM49BAMCA0kAMEYCIQDi5xomj9wsB3mS8Rn87/j2zXJcSX9L1UQM
mlZb1ilu1AIhAI2glPsVf8ZLpeBowRVvO0++wnIimZyC3sZ6th3hILHQ
-----END CERTIFICATE-----
"""
PRIVATE_KEY = b"""-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQg1QyUyddtOAP6wXi6
mo2w3HTihj5qyTJ4BGVVnLzAMZGhRANCAAQHNxTqXatPkE8Yxz0/1Fra3FPs4kF4
TSmm4RM63KVmJTs2Bp7PGGw/YmA/msaA4qHm83rX4ItktzWzyMG+gbl8
-----END PRIVATE KEY-----
"""
OTHER_PRIVATE_KEY = b"""-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgmej0cDq+qMAkgpjE
u0z92zZkz0L+jNkD2D+uiMlzwyShRANCAARZvaqA/eEWKl0n07oQwqn42HNenOfG
ewoeUOEPT/U8GGkO9gEuooLM+f8mVS7+4qH2/rjeVmS5TkxxRh1m7zIK
-----END PRIVATE KEY-----
"""
PASSWORD = b"grafana-test-password-$()-private"
IMAGES = {"service": "sha256:" + "a" * 64, "proxy": "nginx@sha256:" + "b" * 64,
          "prometheus": "prom/prometheus@sha256:" + "c" * 64,
          "grafana": "grafana/grafana@sha256:" + "d" * 64}


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux bundle contract")
class ServiceStackTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = self.root / "source-service.json"
        self.raw = {"upstream_base_url": "http://127.0.0.1:30000", "model": "fixture",
                    "access": access_data(), "operational_log": {"max_bytes": 1024, "backup_count": 2}}
        self.config.write_text(json.dumps(self.raw))
        self.certificate = self.root / "source.crt"
        self.certificate.write_bytes(CERTIFICATE)
        self.key = self.root / "source.key"
        self.key.write_bytes(PRIVATE_KEY)
        self.admin = self.root / "source-admin.json"
        self.admin.write_text(json.dumps({"token": ADMIN_TOKEN, "token_sha256": verifier(ADMIN_TOKEN)}))
        self.password = self.root / "source-password"
        self.password.write_bytes(PASSWORD + b"\n")
        self.output = self.root / "bundle"
        self.options = {"tls_cert": self.certificate, "tls_key": self.key,
                        "admin_key_file": self.admin, "grafana_password_file": self.password,
                        "images": dict(IMAGES), "uid": os.getuid() or 10001, "gid": os.getgid() or 10001}

    def prepare(self, **changes):
        return prepare_stack(self.config, self.output, **{**self.options, **changes})

    def assert_no_bundle(self):
        self.assertFalse(self.output.exists())
        self.assertFalse(any(self.root.glob(".specpilot-stack-*")))

    def test_copies_exact_validated_inputs_into_owned_private_files(self):
        inputs = {path: path.read_bytes() for path in
                  (self.config, self.certificate, self.key, self.admin, self.password)}
        report = self.prepare()
        self.assertTrue(report["passed"])
        self.assertEqual((self.output / "service.json").read_bytes(), inputs[self.config])
        self.assertEqual((self.output / "tls/server.crt").read_bytes(), CERTIFICATE)
        self.assertEqual((self.output / "tls/server.key").read_bytes(), PRIVATE_KEY)
        self.assertEqual((self.output / "secrets/prometheus-admin-token").read_bytes(), ADMIN_TOKEN.encode() + b"\n")
        self.assertEqual((self.output / "secrets/grafana-admin-password").read_bytes(), PASSWORD + b"\n")
        for path, data in inputs.items():
            self.assertEqual(path.read_bytes(), data)
            path.write_bytes(b"source changed after generation")
        self.assertEqual((self.output / "tls/server.key").read_bytes(), PRIVATE_KEY)
        files = []
        for path in [self.output, *self.output.rglob("*")]:
            info = path.lstat()
            self.assertIn(stat.S_IFMT(info.st_mode), (stat.S_IFDIR, stat.S_IFREG))
            self.assertEqual(stat.S_IMODE(info.st_mode), 0o700 if path.is_dir() else 0o600)
            self.assertEqual((info.st_uid, info.st_gid), (self.options["uid"], self.options["gid"]))
            if path.is_file():
                files.append(path)
        self.assertEqual(len(files), report["file_count"])
        self.assertEqual(len(files), 13)
        self.assertTrue((self.output / "state/gateway").is_dir())
        self.assertTrue((self.output / "state/prometheus").is_dir())
        self.assertTrue((self.output / "state/grafana").is_dir())

    def test_public_summary_and_nonsecret_configs_contain_no_credentials_or_verifiers(self):
        report = self.prepare()
        public = json.dumps(report)
        public += (self.output / "compose.json").read_text()
        public += (self.output / "nginx.conf").read_text()
        public += "".join(path.read_text() for path in (self.output / "monitoring").rglob("*") if path.is_file())
        for secret in (ADMIN_TOKEN, TENANT_TOKEN, verifier(ADMIN_TOKEN), verifier(TENANT_TOKEN),
                       PASSWORD.decode(), PRIVATE_KEY.decode().splitlines()[1], str(self.config)):
            self.assertNotIn(secret, public)
        self.assertEqual(report["config_sha256"], ServiceConfig.from_dict(self.raw).summary()["config_sha256"])
        self.assertNotEqual(report["config_sha256"], hashlib.sha256(self.config.read_bytes()).hexdigest())
        self.assertEqual(report["config_hash_scope"], "public_policy_without_credentials")
        self.assertEqual((report["tenant_count"], report["tenant_key_count"], report["admin_key_count"]), (2, 3, 1))
        for field in ("secrets_included", "credential_verifiers_included", "container_execution_verified",
                      "tls_certificate_trust_verified", "tls_certificate_hostname_verified",
                      "upstream_verified", "model_execution_verified", "gpu_execution_verified",
                      "performance_claims_allowed"):
            self.assertIs(report[field], False)

    def test_public_policy_hash_does_not_depend_on_admin_or_tenant_verifiers(self):
        first = self.prepare()
        self.output = self.root / "rotated"
        self.raw["access"]["admin_token_sha256"] = [verifier(UNKNOWN_TOKEN)]
        self.raw["access"]["tenants"][0]["token_sha256"][0] = "0" * 64
        self.config.write_text(json.dumps(self.raw))
        self.admin.write_text(json.dumps({"token": UNKNOWN_TOKEN, "token_sha256": verifier(UNKNOWN_TOKEN)}))
        second = self.prepare()
        self.assertEqual(first["config_sha256"], second["config_sha256"])

    def test_wrong_role_unknown_key_and_inconsistent_keygen_file_are_refused(self):
        candidates = [
            {"token": TENANT_TOKEN, "token_sha256": verifier(TENANT_TOKEN)},
            {"token": UNKNOWN_TOKEN, "token_sha256": verifier(UNKNOWN_TOKEN)},
            {"token": ADMIN_TOKEN, "token_sha256": "0" * 64},
            {"token": ADMIN_TOKEN},
            {"token": ADMIN_TOKEN, "token_sha256": verifier(ADMIN_TOKEN), "extra": "private"},
            {"token": "invalid\n" + ADMIN_TOKEN, "token_sha256": verifier(ADMIN_TOKEN)},
        ]
        for candidate in candidates:
            with self.subTest(fields=sorted(candidate)):
                self.admin.write_text(json.dumps(candidate))
                with self.assertRaisesRegex(ValueError, "configured admin key") as error:
                    self.prepare()
                self.assertNotIn(ADMIN_TOKEN, str(error.exception))
                self.assert_no_bundle()
        self.admin.write_text('{"token":"one","token":"two","token_sha256":"' + "a" * 64 + '"}')
        with self.assertRaises(ValueError):
            self.prepare()
        self.assert_no_bundle()

    def test_bearer_authentication_and_bounded_logging_are_mandatory(self):
        for change in ({"access": {"mode": "local"}}, {"access": None}, {"operational_log": None}):
            value = {**self.raw, **change}
            value = {name: item for name, item in value.items() if item is not None}
            self.config.write_text(json.dumps(value))
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    self.prepare()
                self.assert_no_bundle()

    def test_password_is_bounded_and_file_provider_whitespace_cannot_change_it(self):
        for value in (b"", b"a" * 15, b"a" * 257, PASSWORD + b"\r\n", PASSWORD + b"\n\n",
                      b" " + PASSWORD, PASSWORD + b" ", b"internal space forbidden", b"a" * 16 + b"\x00",
                      b"a" * 16 + b"\xff"):
            with self.subTest(length=len(value)):
                self.password.write_bytes(value)
                with self.assertRaises(ValueError):
                    self.prepare()
                self.assert_no_bundle()
        self.password.write_bytes(b"a" * 256)
        self.assertTrue(self.prepare()["passed"])
        self.assertEqual((self.output / "secrets/grafana-admin-password").read_bytes(), b"a" * 256 + b"\n")

    def test_input_size_limits_are_checked_before_publication(self):
        for path, size in ((self.config, 262145), (self.certificate, 262145),
                           (self.key, 65537), (self.admin, 4097), (self.password, 258)):
            original = path.read_bytes()
            with self.subTest(label=path.name):
                path.write_bytes(b"x" * size)
                with self.assertRaises(ValueError):
                    self.prepare()
                self.assert_no_bundle()
                path.write_bytes(original)

    def test_symlink_inputs_and_ancestors_cannot_redirect_reads(self):
        for option, original in (("tls_cert", self.certificate), ("tls_key", self.key),
                                 ("admin_key_file", self.admin), ("grafana_password_file", self.password)):
            link = self.root / "input-link"
            link.symlink_to(original)
            with self.subTest(option=option):
                with self.assertRaises(ValueError):
                    self.prepare(**{option: link})
                self.assert_no_bundle()
            link.unlink()
        linked_parent = self.root / "parent-link"
        linked_parent.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.prepare(tls_key=linked_parent / self.key.name)
        with self.assertRaises(ValueError):
            prepare_stack(linked_parent / self.config.name, self.output, **self.options)
        self.assert_no_bundle()
        self.assertEqual(self.key.read_bytes(), PRIVATE_KEY)

    def test_fifo_and_directory_inputs_are_rejected_without_blocking(self):
        fifo = self.root / "input-fifo"
        os.mkfifo(fifo)
        for path in (fifo, self.root):
            with self.assertRaises(ValueError):
                self.prepare(admin_key_file=path)
            self.assert_no_bundle()

    def test_existing_destinations_and_source_overwrites_are_untouched(self):
        for kind in ("directory", "file", "symlink", "dangling"):
            with self.subTest(kind=kind):
                target = self.root / ("existing-" + kind)
                if kind == "directory":
                    target.mkdir(mode=0o755)
                elif kind == "file":
                    target.write_text("original contents")
                else:
                    target.symlink_to(self.key if kind == "symlink" else self.root / "missing")
                info = target.lstat()
                with self.assertRaisesRegex(ValueError, "already exists"):
                    prepare_stack(self.config, target, **self.options)
                self.assertEqual(target.lstat(), info)
        original = self.config.read_bytes()
        with self.assertRaisesRegex(ValueError, "already exists"):
            prepare_stack(self.config, self.config, **self.options)
        self.assertEqual(self.config.read_bytes(), original)
        self.assertEqual(self.key.read_bytes(), PRIVATE_KEY)

    def test_destination_parent_must_exist_and_cannot_be_a_symlink(self):
        self.output = self.root / "missing-parent" / "bundle"
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.output.parent.exists())
        (self.root / "parent-link").symlink_to(self.root, target_is_directory=True)
        self.output = self.root / "parent-link" / "bundle"
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse((self.root / "bundle").exists())

    def test_publication_does_not_replace_a_concurrently_created_empty_directory(self):
        from specpilot.service_stack import _publish
        observed = []
        def race(parent, staged, name):
            self.output.mkdir(mode=0o755)
            observed.append(self.output.stat())
            _publish(parent, staged, name)
        with patch("specpilot.service_stack._publish", side_effect=race):
            with self.assertRaisesRegex(ValueError, "already exists"):
                self.prepare()
        self.assertEqual(self.output.stat(), observed[0])
        self.assertEqual(list(self.output.iterdir()), [])
        self.assertFalse(any(self.root.glob(".specpilot-stack-*")))

    def test_failed_writes_remove_only_the_private_staging_tree(self):
        from specpilot.service_stack import _write
        calls = 0
        def fail(path, data):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise OSError("private-error-canary")
            return _write(path, data)
        with patch("specpilot.service_stack._write", side_effect=fail):
            with self.assertRaises(ValueError) as error:
                self.prepare()
        self.assertNotIn("private-error-canary", str(error.exception))
        self.assert_no_bundle()
        self.assertEqual(self.key.read_bytes(), PRIVATE_KEY)

    def test_mismatched_or_malformed_tls_pair_never_publishes_a_bundle(self):
        for key in (OTHER_PRIVATE_KEY, b"malformed-private-key-canary"):
            self.key.write_bytes(key)
            with self.assertRaisesRegex(ValueError, "matching pair") as error:
                self.prepare()
            self.assertNotIn("malformed-private-key-canary", str(error.exception))
            self.assert_no_bundle()
        self.key.write_bytes(PRIVATE_KEY)
        self.certificate.write_bytes(CERTIFICATE + PRIVATE_KEY)
        with self.assertRaisesRegex(ValueError, "only PEM certificates"):
            self.prepare()
        self.assert_no_bundle()

    def test_config_is_parsed_and_copied_from_one_snapshot(self):
        from specpilot.service_stack import _read_input
        expected = self.config.read_bytes()
        reads = []
        def replace_after_read(path, limit, label):
            data = _read_input(path, limit, label)
            reads.append(path)
            if path == self.config:
                self.config.write_text('{"access":{"mode":"local"}}')
            return data
        with patch("specpilot.service_stack._read_input", side_effect=replace_after_read):
            self.prepare()
        self.assertEqual(reads.count(self.config), 1)
        self.assertEqual((self.output / "service.json").read_bytes(), expected)

    def test_image_tags_missing_digests_and_interpolation_are_refused(self):
        for value in ("nginx:latest", "nginx", "nginx@sha256:" + "a" * 63,
                      "sha256:" + "A" * 64, "$SECRET@sha256:" + "a" * 64,
                      "nginx@sha256:" + "a" * 64 + "\n"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "immutable"):
                    self.prepare(images={**IMAGES, "proxy": value})
                self.assert_no_bundle()
        for images in ({}, {**IMAGES, "unknown": IMAGES["proxy"]}):
            with self.assertRaises(ValueError):
                self.prepare(images=images)
            self.assert_no_bundle()

    def test_listener_injection_collisions_and_engine_loops_are_rejected(self):
        for changes in ({"https_host": "localhost"}, {"https_host": "127.0.0.1; access_log /tmp/leak;"},
                        {"https_host": "fe80::1%eth0"}, {"https_port": True}, {"https_port": 443},
                        {"grafana_port": 65536}, {"prometheus_port": 18080},
                        {"grafana_port": 18443}, {"https_port": 30000}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    self.prepare(**changes)
                self.assert_no_bundle()
        self.raw["upstream_base_url"] = "http://127.0.0.1:18080"
        self.config.write_text(json.dumps(self.raw))
        with self.assertRaisesRegex(ValueError, "separate"):
            self.prepare()
        self.assert_no_bundle()

    def test_uid_and_gid_never_allow_root_or_unauthorized_ownership(self):
        for changes in ({"uid": 0}, {"gid": 0}, {"uid": True}, {"gid": -1}, {"uid": 2**31}):
            with self.assertRaises(ValueError):
                self.prepare(**changes)
            self.assert_no_bundle()
        with patch("specpilot.service_stack.os.geteuid", return_value=1000):
            with self.assertRaisesRegex(ValueError, "current uid"):
                self.prepare(uid=os.getuid() + 1)
        with patch("specpilot.service_stack.os.getuid", return_value=0), \
             patch("specpilot.service_stack.os.getgid", return_value=0):
            with self.assertRaisesRegex(ValueError, "root must select"):
                self.prepare(uid=None, gid=None)
        self.assert_no_bundle()

    def test_literal_output_path_is_absent_from_compose_and_mounts_are_role_scoped(self):
        self.output = self.root / "bundle-$SHOULD_NOT_INTERPOLATE"
        self.prepare()
        raw = (self.output / "compose.json").read_text()
        self.assertNotIn("$", raw)
        services = json.loads(raw)["services"]
        self.assertEqual(set(services), {"gateway", "proxy", "prometheus", "grafana"})
        for service in services.values():
            self.assertEqual(service["network_mode"], "host")
            self.assertEqual(service["user"], f"{self.options['uid']}:{self.options['gid']}")
            self.assertTrue(service["read_only"])
            self.assertEqual(service["cap_drop"], ["ALL"])
            self.assertEqual(service["security_opt"], ["no-new-privileges:true"])
            self.assertNotIn("ports", service)
            self.assertNotIn("privileged", service)
            self.assertEqual(service["logging"]["options"], {"max-size": "1m", "max-file": "3"})
            for mount in service["volumes"]:
                self.assertTrue(mount["source"].startswith("./"))
                self.assertIs(mount["bind"]["create_host_path"], False)
                self.assertTrue((self.output / mount["source"]).exists())
                if not mount["source"].startswith("./state/"):
                    self.assertTrue(mount["read_only"])
        mounts = {name: {item["source"] for item in service["volumes"]}
                  for name, service in services.items()}
        self.assertIn("./secrets/prometheus-admin-token", mounts["prometheus"])
        self.assertIn("./secrets/grafana-admin-password", mounts["grafana"])
        self.assertNotIn("./secrets/prometheus-admin-token", mounts["grafana"])
        self.assertNotIn("./secrets/grafana-admin-password", mounts["prometheus"])
        self.assertNotIn("./tls", mounts["grafana"] | mounts["prometheus"] | mounts["gateway"])
        self.assertNotIn("./service.json", mounts["grafana"] | mounts["prometheus"] | mounts["proxy"])
        self.assertIn("--web.listen-address=127.0.0.1:19090", services["prometheus"]["command"])
        self.assertFalse(any("enable-admin-api" in item or "enable-lifecycle" in item
                             for item in services["prometheus"]["command"]))
        self.assertEqual(services["grafana"]["environment"]["GF_PATHS_PROVISIONING"],
                         "/etc/specpilot-monitoring/grafana/provisioning")
        self.assertEqual(services["grafana"]["environment"]["GF_PATHS_LOGS"], "/tmp/grafana-logs")

    def test_gateway_stop_budget_covers_all_sequential_shutdown_waits(self):
        self.raw["shutdown_timeout_s"] = 30
        self.config.write_text(json.dumps(self.raw))
        report = self.prepare()
        gateway = json.loads((self.output / "compose.json").read_text())["services"]["gateway"]
        self.assertEqual(gateway["stop_grace_period"], "130s")
        self.assertEqual(report["gateway_stop_grace_period_s"], 130)

    def test_nginx_preserves_streaming_deadlines_and_drops_unneeded_headers(self):
        self.raw["request_timeout_s"] = 60.125
        self.config.write_text(json.dumps(self.raw))
        report = self.prepare(https_host="::1", https_port=18444)
        nginx = (self.output / "nginx.conf").read_text()
        for directive in ("listen [::1]:18444 ssl;", "ssl_protocols TLSv1.2 TLSv1.3;",
                          "proxy_request_buffering off;", "proxy_buffering off;", "proxy_http_version 1.1;",
                          "proxy_ignore_client_abort off;", "proxy_next_upstream off;", "access_log off;",
                          "error_log /dev/null emerg;", "client_header_timeout 10s;",
                          "proxy_read_timeout 71s;", "proxy_send_timeout 71s;", "client_body_timeout 71s;",
                          "proxy_pass_request_headers off;", "proxy_set_header Authorization $http_authorization;",
                          "proxy_set_header X-Specpilot-Timeout-Ms $http_x_specpilot_timeout_ms;",
                          "location = /v1/chat/completions", "location = /healthz", "location = /readyz",
                          "location / { return 404; }"):
            self.assertIn(directive, nginx)
        self.assertNotIn("location = /metrics", nginx)
        self.assertNotIn("location = /status", nginx)
        self.assertNotIn("$http_x_tenant", nginx)
        self.assertNotIn("$http_x_forwarded", nginx)
        self.assertEqual(report["proxy_idle_timeout_s"], 71)
        self.assertEqual(report["request_deadline_scope"], "gateway_receive_after_tls_and_headers")


if __name__ == "__main__":
    unittest.main()
