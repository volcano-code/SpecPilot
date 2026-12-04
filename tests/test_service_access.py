"""Credential boundaries without models, HTTP clients, or external services."""
from __future__ import annotations

import contextlib
from copy import deepcopy
from dataclasses import FrozenInstanceError
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from specpilot.service_access import (
    AccessConfig, AuthenticationError, Authenticator, Principal, TenantPolicy,
    create_service_key,
)


TENANT_TOKEN = "tenant-private-" + "a" * 29
ROTATED_TOKEN = "tenant-rotated-" + "b" * 29
SECOND_TOKEN = "second-private-" + "c" * 29
ADMIN_TOKEN = "admin-private-" + "d" * 30
UNKNOWN_TOKEN = "unknown-private-" + "e" * 29


def verifier(token):
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def tenant_data(tenant_id="team-a", tokens=(TENANT_TOKEN,), **changes):
    return {"tenant_id": tenant_id, "token_sha256": [verifier(token) for token in tokens],
            "max_active_requests": 2, "max_queued_requests": 4, "request_timeout_s": 30.0,
            "max_request_bytes": 4096, "max_output_tokens": 256,
            "requests_per_minute": 60, "burst": 5, **changes}


def access_data():
    return {"mode": "bearer", "tenants": [tenant_data(tokens=(TENANT_TOKEN, ROTATED_TOKEN)),
                                           tenant_data("team-b", (SECOND_TOKEN,))],
            "admin_token_sha256": [verifier(ADMIN_TOKEN)]}


class AccessConfigurationTests(unittest.TestCase):
    def test_explicit_config_roundtrips_and_public_view_contains_only_key_counts(self):
        raw = access_data()
        access = AccessConfig.from_dict(raw)
        self.assertEqual(access.as_dict(), raw)
        public = access.public_dict()
        self.assertEqual(public["admin_key_count"], 1)
        self.assertEqual([item["key_count"] for item in public["tenants"]], [2, 1])
        for source, visible in zip(raw["tenants"], public["tenants"]):
            self.assertEqual({key: value for key, value in visible.items() if key != "key_count"},
                             {key: value for key, value in source.items() if key != "token_sha256"})
        for token in (TENANT_TOKEN, ROTATED_TOKEN, SECOND_TOKEN, ADMIN_TOKEN):
            for rendered in (repr(access), repr(access.tenants[0]), json.dumps(public)):
                self.assertNotIn(token, rendered)
                self.assertNotIn(verifier(token), rendered)
        local = AccessConfig.from_dict({"mode": "local"})
        self.assertEqual(local.as_dict(), {"mode": "local"})
        self.assertEqual(local.public_dict(), {"mode": "local"})
        self.assertEqual(local.tenants, ())
        self.assertEqual(local.admin_token_sha256, ())

    def test_direct_constructors_copy_lists_and_are_frozen(self):
        raw = tenant_data()
        tenant = TenantPolicy(**raw)
        tenants, admins = [tenant], [verifier(ADMIN_TOKEN)]
        access = AccessConfig("bearer", tenants=tenants, admin_token_sha256=admins)
        raw["token_sha256"].clear()
        tenants.clear()
        admins.clear()
        self.assertEqual(tenant.token_sha256, (verifier(TENANT_TOKEN),))
        self.assertEqual(access.tenants, (tenant,))
        self.assertEqual(access.admin_token_sha256, (verifier(ADMIN_TOKEN),))
        for target, field, value in ((tenant, "tenant_id", "forged"),
                                     (tenant, "token_sha256", (verifier(UNKNOWN_TOKEN),)),
                                     (access, "mode", "local")):
            with self.assertRaises(FrozenInstanceError):
                setattr(target, field, value)
        exported = access.as_dict()
        exported["tenants"][0]["token_sha256"].clear()
        exported["admin_token_sha256"].clear()
        self.assertEqual(access.tenants[0].token_sha256, (verifier(TENANT_TOKEN),))
        self.assertEqual(access.admin_token_sha256, (verifier(ADMIN_TOKEN),))

    def test_every_tenant_field_is_required_and_unknown_fields_are_rejected(self):
        raw = tenant_data()
        for key in raw:
            with self.subTest(missing=key):
                bad = {name: value for name, value in raw.items() if name != key}
                with self.assertRaisesRegex(ValueError, "unknown or missing"):
                    TenantPolicy.from_dict(bad)
        for bad in (None, [], {**raw, "private-config-value": "private-config-value"}):
            with self.assertRaises(ValueError) as raised:
                TenantPolicy.from_dict(bad)
            self.assertNotIn("private-config-value", str(raised.exception))

    def test_access_modes_have_exact_distinct_schemas(self):
        raw = access_data()
        invalid = [None, [], {}, {"mode": "private-unknown-mode"},
                   {"mode": "local", "tenants": []},
                   {"mode": "local", "admin_token_sha256": []},
                   {**raw, "private-config-value": "private-config-value"},
                   {**raw, "tenants": tuple(raw["tenants"])},
                   {**raw, "admin_token_sha256": tuple(raw["admin_token_sha256"])},
                   {**raw, "tenants": [TenantPolicy.from_dict(raw["tenants"][0])]}]
        invalid.extend({key: value for key, value in raw.items() if key != missing} for missing in raw)
        for bad in invalid:
            with self.subTest(value=bad):
                with self.assertRaises(ValueError) as raised:
                    AccessConfig.from_dict(bad)
                for secret in ("private-unknown-mode", "private-config-value", verifier(TENANT_TOKEN)):
                    self.assertNotIn(secret, str(raised.exception))

    def test_aliases_are_bounded_ascii_and_errors_do_not_echo_them(self):
        for alias in ("a", "A0._-", "a" * 64):
            self.assertEqual(TenantPolicy.from_dict(tenant_data(alias)).tenant_id, alias)
        for alias in (None, True, 1, [], "", "_private", ".private", "-private", "private tenant",
                      "private:tenant", "private/tenant", "private\n", "private\x00", "私密", "x" * 65):
            with self.subTest(alias=alias):
                with self.assertRaises(ValueError) as raised:
                    TenantPolicy.from_dict(tenant_data(alias))
                self.assertEqual(str(raised.exception), "tenant_id must be a bounded ASCII alias")

    def test_numeric_limits_reject_bools_fractions_nonfinite_and_out_of_range(self):
        limits = (("max_active_requests", 1, 256), ("max_queued_requests", 0, 4096),
                  ("max_request_bytes", 256, 1048576), ("max_output_tokens", 1, 65536),
                  ("requests_per_minute", 1, 100000), ("burst", 1, 100000))
        for name, lower, upper in limits:
            for value in (lower, upper):
                with self.subTest(field=name, boundary=value):
                    self.assertEqual(getattr(TenantPolicy.from_dict(tenant_data(**{name: value})), name), value)
            for value in (True, False, lower - 1, upper + 1, float(lower), "private-number", None,
                          float("nan"), 10 ** 1000):
                with self.subTest(field=name, invalid_type=type(value).__name__):
                    with self.assertRaises(ValueError):
                        TenantPolicy.from_dict(tenant_data(**{name: value}))
        for value in (0.001, 1, 3600):
            self.assertEqual(TenantPolicy.from_dict(tenant_data(request_timeout_s=value)).request_timeout_s, value)
        for value in (True, False, 0, -1, 3600.1, "private-number", None, float("nan"),
                      float("inf"), -float("inf"), 10 ** 1000):
            with self.subTest(timeout_type=type(value).__name__):
                with self.assertRaises(ValueError):
                    TenantPolicy.from_dict(tenant_data(request_timeout_s=value))

    def test_verifiers_require_short_unique_lowercase_sha256_lists(self):
        digest = verifier(TENANT_TOKEN)
        invalid = [None, digest, (), [digest.upper()], ["g" * 64], ["f" * 63], ["f" * 65],
                   [digest + "\n"], [b"f" * 64], [True], [], [digest, digest],
                   [verifier(str(index)) for index in range(5)]]
        for value in invalid:
            for owner in ("tenant", "admin"):
                with self.subTest(owner=owner, verifier_type=type(value).__name__):
                    with self.assertRaises(ValueError) as raised:
                        if owner == "tenant":
                            TenantPolicy.from_dict(tenant_data(token_sha256=value))
                        else:
                            AccessConfig.from_dict({**access_data(), "admin_token_sha256": value})
                    self.assertNotIn(digest, str(raised.exception))
                    self.assertNotIn(digest.upper(), str(raised.exception))
        four = [verifier(str(index)) for index in range(4)]
        self.assertEqual(TenantPolicy.from_dict(tenant_data(token_sha256=four)).token_sha256, tuple(four))
        self.assertEqual(AccessConfig.from_dict({**access_data(), "admin_token_sha256": four}).admin_token_sha256,
                         tuple(four))

    def test_duplicate_aliases_and_cross_role_or_cross_tenant_keys_are_rejected(self):
        cases = [
            [tenant_data(), tenant_data(tokens=(SECOND_TOKEN,))],
            [tenant_data(), tenant_data("team-b")],
            [tenant_data(tokens=(ADMIN_TOKEN,))],
        ]
        for tenants in cases:
            with self.subTest(tenants=len(tenants)):
                with self.assertRaises(ValueError) as raised:
                    AccessConfig.from_dict({**access_data(), "tenants": tenants})
                for private in ("team-a", "team-b", verifier(TENANT_TOKEN), verifier(ADMIN_TOKEN)):
                    self.assertNotIn(private, str(raised.exception))

    def test_tenant_count_is_bounded_and_direct_constructor_cannot_skip_validation(self):
        tenants = [tenant_data(f"team-{index}", (f"unique-token-{index}",)) for index in range(129)]
        access = AccessConfig.from_dict({**access_data(), "tenants": tenants[:128]})
        self.assertEqual(len(access.tenants), 128)
        for bad in ([], tenants):
            with self.assertRaises(ValueError):
                AccessConfig.from_dict({**access_data(), "tenants": bad})
        for kwargs in ({"mode": "private-mode"}, {"mode": None},
                       {"mode": "local", "tenants": [TenantPolicy.from_dict(tenant_data())]},
                       {"mode": "local", "admin_token_sha256": [verifier(ADMIN_TOKEN)]},
                       {"mode": "local", "admin_token_sha256": ""},
                       {"mode": "bearer"},
                       {"mode": "bearer", "tenants": access.tenants, "admin_token_sha256": []},
                       {"mode": "bearer", "tenants": access.tenants, "admin_token_sha256": [verifier("unique-token-0")]},
                       {"mode": "bearer", "tenants": [tenant_data()], "admin_token_sha256": [verifier(ADMIN_TOKEN)]}):
            with self.subTest(fields=tuple(kwargs)):
                with self.assertRaises(ValueError):
                    AccessConfig(**kwargs)
        for changes in ({"tenant_id": "private/alias"}, {"token_sha256": ["private-invalid-verifier"]},
                        {"max_active_requests": True}, {"request_timeout_s": float("inf")}):
            with self.assertRaises(ValueError):
                TenantPolicy(**tenant_data(**changes))


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.access = AccessConfig.from_dict(access_data())
        self.auth = Authenticator(self.access)

    @staticmethod
    def headers(token=TENANT_TOKEN):
        return [(b"content-type", b"application/json"), (b"authorization", f"Bearer {token}".encode())]

    def test_rotation_and_admin_keys_identify_separate_principals(self):
        for token, tenant_id in ((TENANT_TOKEN, "team-a"), (ROTATED_TOKEN, "team-a"), (SECOND_TOKEN, "team-b")):
            principal = self.auth.authenticate(self.headers(token))
            self.assertEqual(principal.role, "tenant")
            self.assertEqual(principal.tenant.tenant_id, tenant_id)
            self.assertNotIn(token, repr(principal))
            self.assertNotIn(verifier(token), repr(principal))
        principal = self.auth.authenticate(self.headers(ADMIN_TOKEN))
        self.assertEqual(principal.role, "admin")
        self.assertIsNone(principal.tenant)
        with self.assertRaises(FrozenInstanceError):
            principal.role = "tenant"

    def test_case_insensitive_bearer_and_header_name_preserve_headers(self):
        headers = [(b"AuThOrIzAtIoN", f"bEaReR {TENANT_TOKEN}".encode()),
                   (b"x-tenant-id", b"team-b"), (b"x-specpilot-tenant-id", b"admin")]
        original = deepcopy(headers)
        principal = self.auth.authenticate(headers)
        self.assertEqual(principal.tenant.tenant_id, "team-a")
        self.assertEqual(headers, original)

    def test_every_verifier_is_compared_for_known_rotated_admin_and_unknown_keys(self):
        expected = [digest for tenant in self.access.tenants for digest in tenant.token_sha256]
        expected.extend(self.access.admin_token_sha256)
        for token in (TENANT_TOKEN, ROTATED_TOKEN, ADMIN_TOKEN, UNKNOWN_TOKEN):
            with self.subTest(role=token.split("-", 1)[0]):
                with patch("specpilot.service_access.hmac.compare_digest", wraps=hmac.compare_digest) as compare:
                    if token == UNKNOWN_TOKEN:
                        with self.assertRaises(AuthenticationError):
                            self.auth.authenticate(self.headers(token))
                    else:
                        self.auth.authenticate(self.headers(token))
                self.assertEqual(compare.call_count, len(expected))
                self.assertEqual([call.args for call in compare.call_args_list],
                                 [(verifier(token), digest) for digest in expected])

    def test_token_alphabet_and_length_boundaries_are_supported(self):
        tokens = ("-" + "a" * 41 + "_", "-" + "a" * 126 + "_")
        access = AccessConfig.from_dict({**access_data(), "tenants": [tenant_data(tokens=tokens)]})
        auth = Authenticator(access)
        for token in tokens:
            self.assertEqual(auth.authenticate(self.headers(token)).tenant.tenant_id, "team-a")

    def test_missing_malformed_duplicate_oversized_and_unknown_auth_share_one_error(self):
        valid = f"Bearer {TENANT_TOKEN}".encode()
        invalid_values = [b"", b"Bearer", b"Basic " + TENANT_TOKEN.encode(),
                          b" Bearer " + TENANT_TOKEN.encode(), b"Bearer  " + TENANT_TOKEN.encode(),
                          b"Bearer\t" + TENANT_TOKEN.encode(), valid + b" ", valid + b"\n",
                          valid + b"\r\n", valid + b"," + valid, b"Bearer " + b"a" * 42,
                          b"Bearer " + b"a" * 129, b"Bearer " + b"a" * 506,
                          b"Bearer " + b"a" * 42 + b"=", b"Bearer " + b"a" * 42 + b"/",
                          b"Bearer " + b"a" * 42 + b"+", b"Bearer " + b"a" * 42 + b"\xff"]
        cases = [[], None, {}, [(b"x-tenant-id", b"team-a")], [(b"authorization",)],
                 [(b"authorization", valid, b"extra")], [("authorization", valid)],
                 [(b"authorization", valid.decode())], [(b"authorizati\xffn", valid)],
                 [(b"authorization", valid), (b"Authorization", valid)],
                 [(b"authorization", b""), (b"Authorization", valid)],
                 self.headers(UNKNOWN_TOKEN)]
        cases.extend([(b"authorization", value)] for value in invalid_values)
        for index, headers in enumerate(cases):
            with self.subTest(index=index):
                with self.assertRaises(AuthenticationError) as raised:
                    self.auth.authenticate(headers)
                error = raised.exception
                self.assertEqual(error.code, "unauthorized")
                self.assertEqual(error.args, ("unauthorized",))
                self.assertEqual(str(error), "unauthorized")
                for secret in (TENANT_TOKEN, UNKNOWN_TOKEN, verifier(TENANT_TOKEN)):
                    self.assertNotIn(secret, repr(error))
        self.assertNotIn(TENANT_TOKEN, repr(self.auth))
        self.assertNotIn(verifier(TENANT_TOKEN), repr(self.auth))

    def test_authenticator_requires_bearer_config_and_principals_validate_role_pairing(self):
        for access in (None, access_data(), AccessConfig("local")):
            with self.assertRaises(ValueError):
                Authenticator(access)
        for role, tenant in (("private-role", None), ("tenant", None), ("admin", self.access.tenants[0])):
            with self.assertRaisesRegex(ValueError, "Invalid authenticated service principal"):
                Principal(role, tenant)


class ServiceKeyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_created_key_is_private_verifiable_and_absent_from_public_report(self):
        target = self.root / "key.json"
        output = io.StringIO()
        prior_umask = os.umask(0o777)
        try:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                report = create_service_key(target)
        finally:
            os.umask(prior_umask)
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
        payload = json.loads(target.read_text())
        self.assertEqual(set(payload), {"token", "token_sha256"})
        self.assertRegex(payload["token"], r"\A[A-Za-z0-9_-]{43}\Z")
        self.assertEqual(payload["token_sha256"], verifier(payload["token"]))
        self.assertEqual(report, {"schema_version": 1, "operation": "service_key_create", "passed": True,
                                  "token_sha256": payload["token_sha256"], "file_mode": "0600",
                                  "algorithm": "sha256"})
        self.assertNotIn(payload["token"], json.dumps(report))
        self.assertEqual(output.getvalue(), "")
        auth = Authenticator(AccessConfig.from_dict({**access_data(), "tenants": [tenant_data(tokens=(payload["token"],))]}))
        self.assertEqual(auth.authenticate(AuthenticationTests.headers(payload["token"])).tenant.tenant_id, "team-a")

    def test_existing_files_directories_and_symlinks_are_never_replaced(self):
        existing = self.root / "private-existing-key.json"
        existing.write_text("private-existing-content")
        link = self.root / "private-link.json"
        link.symlink_to(existing)
        missing = self.root / "private-missing-target.json"
        dangling = self.root / "private-dangling-link.json"
        dangling.symlink_to(missing)
        for target in (existing, link, dangling, self.root):
            with self.subTest(kind=target.name):
                with self.assertRaises(ValueError) as raised:
                    create_service_key(target)
                self.assertEqual(str(raised.exception), "Service key file already exists")
        self.assertEqual(existing.read_text(), "private-existing-content")
        self.assertTrue(link.is_symlink())
        self.assertTrue(dangling.is_symlink())
        self.assertFalse(missing.exists())

    def test_creation_failures_do_not_disclose_paths_or_underlying_os_errors(self):
        for path in (None, self.root / "private-parent" / "private-file.json"):
            with self.assertRaises(ValueError) as raised:
                create_service_key(path)
            self.assertEqual(str(raised.exception), "Service key file could not be created")
        with patch("specpilot.service_access.os.open", side_effect=OSError("private-path-and-content")):
            with self.assertRaises(ValueError) as raised:
                create_service_key(self.root / "private-file.json")
        self.assertEqual(str(raised.exception), "Service key file could not be created")

    def test_failed_write_and_sync_remove_only_the_created_file(self):
        target = self.root / "key.json"
        for operation in ("os.fchmod", "os.fsync"):
            with self.subTest(operation=operation):
                with patch(f"specpilot.service_access.{operation}", side_effect=OSError("private-failure")):
                    with self.assertRaisesRegex(ValueError, "Service key file could not be created"):
                        create_service_key(target)
                self.assertFalse(target.exists())
                self.assertEqual(list(self.root.iterdir()), [])

        class FailingWriter:
            def __init__(self, descriptor):
                self.descriptor = descriptor

            def __enter__(self):
                return self

            def __exit__(self, *unused):
                return False

            def write(self, value):
                os.write(self.descriptor, value[:20].encode("ascii"))
                raise OSError("private-partial-write")

        with patch("specpilot.service_access.os.fdopen", side_effect=lambda descriptor, *args, **kwargs: FailingWriter(descriptor)):
            with self.assertRaisesRegex(ValueError, "Service key file could not be created"):
                create_service_key(target)
        self.assertFalse(target.exists())
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertTrue(create_service_key(target)["passed"])

    def test_failed_creation_does_not_unlink_a_replacement_file_or_symlink(self):
        target = self.root / "key.json"
        protected = self.root / "protected.json"
        protected.write_text("private-protected-content")
        for replacement in ("file", "symlink"):
            with self.subTest(replacement=replacement):
                def fail_after_replacement(descriptor):
                    if replacement == "file":
                        target.write_text("private-replacement-content")
                    else:
                        target.symlink_to(protected)
                    raise OSError("private-sync-error")

                with patch("specpilot.service_access.os.fsync", side_effect=fail_after_replacement):
                    with self.assertRaisesRegex(ValueError, "Service key file could not be created"):
                        create_service_key(target)
                if replacement == "file":
                    self.assertEqual(target.read_text(), "private-replacement-content")
                else:
                    self.assertTrue(target.is_symlink())
                    self.assertEqual(protected.read_text(), "private-protected-content")
                target.unlink()

    def test_destination_appearing_during_key_creation_is_not_overwritten(self):
        target = self.root / "key.json"
        sync = os.fsync

        def concurrent_creation(descriptor):
            target.write_text("private-concurrent-content")
            sync(descriptor)

        with patch("specpilot.service_access.os.fsync", side_effect=concurrent_creation):
            with self.assertRaisesRegex(ValueError, "Service key file already exists"):
                create_service_key(target)
        self.assertEqual(target.read_text(), "private-concurrent-content")
        self.assertEqual(list(self.root.iterdir()), [target])


if __name__ == "__main__":
    unittest.main()
