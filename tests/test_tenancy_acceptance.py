"""Failure-path privacy checks for retained tenancy acceptance artifacts."""

import hashlib
import json
from pathlib import Path
import secrets
import tempfile
from types import SimpleNamespace
import unittest

from scripts.validate_tenancy import protect_artifacts


class TenancyAcceptancePrivacyTests(unittest.TestCase):
    def test_injected_credentials_are_removed_without_masking_original_failure(self):
        with tempfile.TemporaryDirectory(prefix="tenancy-acceptance-privacy-") as temporary:
            root = Path(temporary)
            retained = root / "retained"
            retained.mkdir()
            token = secrets.token_urlsafe(32)
            verifier = hashlib.sha256(token.encode()).hexdigest()
            log = retained / "stderr.log"
            log.write_text("injected fixture output\n" + token + "\n" + verifier + "\n")
            original_failure = {"type": "InjectedFixtureFailure"}
            case = {"checks": [], "passed": False, "failure": dict(original_failure),
                    "status_before_shutdown": {"unexpected_token": token, "unexpected_verifier": verifier}}
            gateway = SimpleNamespace(canaries=[token, verifier], private_path=root / "removed-private")

            protect_artifacts(case, retained, gateway)

            for value in (log.read_text(), json.dumps(case)):
                self.assertTrue(all(secret not in value for secret in (token, verifier)),
                                "a fixture credential escaped artifact redaction")
            self.assertIn("injected fixture output", log.read_text())
            self.assertEqual(case["failure"], original_failure)
            self.assertIs(case["passed"], False)
            checks = {item["name"]: item["passed"] for item in case["checks"]}
            self.assertIs(checks["retained_files_contain_no_credentials_or_verifiers"], False)
            self.assertEqual(case["credential_audit"]["files_scanned"], 1)
            self.assertEqual(case["credential_audit"]["files_requiring_redaction"], 1)
            self.assertIs(case["credential_audit"]["report_required_redaction"], True)
            self.assertIs(case["credential_audit"]["secrets_included"], False)


if __name__ == "__main__":
    unittest.main()
