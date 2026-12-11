"""Independent preparation evidence must expose scope without private content."""
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from scripts import validate_application_dataset as acceptance


class ApplicationDatasetAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def report(self):
        return {"schema_version": 1, "validator": "real-tokenizer-application-dataset-cpu",
                "status": "failed", "safe_to_upload": True, "private_content_included": False,
                "model_executed": False, "gpu_validated": False, "performance_claims_allowed": False,
                "python_version": "3.12.16", "campaigns": [], "elapsed_s": 0,
                "hotpot_official_validation": "not_performed", "errors": ["unexpected_Exception"]}

    def passed_report(self):
        def campaign(adapter, total, tuned, evaluated, official):
            rows = []
            for split, selected in (("tune", tuned), ("evaluation", evaluated)):
                rows.append({"split": split, "source_records": total, "selected_requests": selected,
                    "selected_groups": selected, "status_counts": {"selected": selected, "other_split": total-selected},
                    "independent_token_counts": selected, "input_tokens_min": 100, "input_tokens_max": 100,
                    "exact_input_projection_verified": True, "separate_labels_verified": True,
                    "private_permissions_verified": True})
            return {"adapter": adapter, "official_source": official, "raw_records": total,
                    "group_disjoint": True, "splits": rows}
        return self.report() | {"status": "passed", "errors": [],
            "dependencies": dict(acceptance.DEPENDENCY_PINS), "source_code_sha256": acceptance.current_source_hashes(),
            "public_inputs": {"humanevalplus": {"operation": "reused", "bytes": 11452868,
                "pinned_identity_verified": True, "records": 164},
                "tokenizer": {"files": 3, "bytes": 12819393, "pinned_identity_verified": True}},
            "hotpot_official_validation": "not_performed_input_unavailable_fixture_separate",
            "campaigns": [campaign("humanevalplus", 164, 38, 126, True),
                          campaign("hotpotqa", 4, 2, 2, False)]}

    def test_complete_passed_report_is_bound_to_current_sources(self):
        report = self.passed_report()
        acceptance.verify_public_schema(report)
        self.assertIn("configs/application_dataset_sources.json", report["source_code_sha256"])
        self.assertIn("environment/phase1/model/inventory.json", report["source_code_sha256"])
        output = self.root / "complete"
        acceptance.seal_report(output, report)
        self.assertTrue(acceptance.verify_artifacts(output))

    def test_arbitrary_or_stale_source_fingerprint_is_rejected_even_after_resealing(self):
        report = self.passed_report()
        output = self.root / "complete"
        acceptance.seal_report(output, report)
        report["source_code_sha256"]["specpilot/application_dataset.py"] = "a" * 64
        raw = acceptance._json_bytes(report)
        (output / acceptance.SUMMARY).write_bytes(raw)
        (output / acceptance.SEAL).write_bytes(acceptance._json_bytes({"schema_version": 1, "files": [{
            "path": acceptance.SUMMARY, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}]}))
        with self.assertRaisesRegex(acceptance.AcceptanceFailure, "source_mismatch"):
            acceptance.verify_artifacts(output)
        stderr = io.StringIO()
        with patch("sys.stderr", stderr):
            code = acceptance.main(["--verify-artifacts", str(output)])
        self.assertEqual(code, 2)
        self.assertIn("source_mismatch", stderr.getvalue())

    def test_pass_requires_both_campaigns_empty_errors_and_pinned_dependencies(self):
        with self.assertRaises(acceptance.AcceptanceFailure):
            acceptance.verify_public_schema(self.report() | {"status": "passed", "errors": []})
        for missing in ("dependencies", "public_inputs", "source_code_sha256"):
            candidate = self.passed_report()
            del candidate[missing]
            with self.subTest(missing=missing), self.assertRaises(acceptance.AcceptanceFailure):
                acceptance.verify_public_schema(candidate)
        for changes in ({"campaigns": []}, {"errors": ["download_digest"]},
                        {"hotpot_official_validation": "local_bytes_parsed_upstream_hash_unavailable"},
                        {"dependencies": dict(acceptance.DEPENDENCY_PINS) | {"transformers": "5.18.0"}}):
            with self.subTest(changes=changes), self.assertRaises(acceptance.AcceptanceFailure):
                acceptance.verify_public_schema(self.passed_report() | changes)
        for adapter_field, bad_value in (("adapter", "hotpotqa"), ("official_source", False), ("raw_records", 163)):
            candidate = self.passed_report()
            candidate["campaigns"][0][adapter_field] = bad_value
            with self.subTest(field=adapter_field), self.assertRaises(acceptance.AcceptanceFailure):
                acceptance.verify_public_schema(candidate)

    def test_public_counts_reconcile_independent_recount_and_frozen_sample(self):
        mutations = [("independent_token_counts", 2), ("selected_requests", 39),
                     ("source_records", 163), ("selected_groups", 39), ("selected_groups", 0),
                     ("input_tokens_min", 0), ("input_tokens_min", 101), ("input_tokens_max", 7937),
                     ("status_counts", {"selected": 38, "other_split": 125}),
                     ("status_counts", {"selected": 38, "other_split": 125, "not_sampled": 1})]
        for key, bad_value in mutations:
            candidate = self.passed_report()
            candidate["campaigns"][0]["splits"][0][key] = bad_value
            with self.subTest(field=key, value=bad_value), self.assertRaises(acceptance.AcceptanceFailure):
                acceptance.verify_public_schema(candidate)

    def test_failed_report_cannot_hide_missing_failure_or_arbitrary_error_text(self):
        for errors in ([], ["PRIVATE_SECRET_CANARY"], ["unexpected_PRIVATE_SECRET_CANARY"]):
            with self.subTest(errors=errors), self.assertRaises(acceptance.AcceptanceFailure):
                acceptance.verify_public_schema(self.report() | {"errors": errors})
        private_type = type("PRIVATE_SECRET_CANARY", (Exception,), {})
        self.assertEqual(acceptance.failure_code(private_type("secret")), "unexpected_Exception")
        self.assertEqual(acceptance.failure_code(acceptance.AcceptanceFailure("PRIVATE_SECRET_CANARY")),
                         "unexpected_AcceptanceFailure")

    def test_public_artifact_set_is_closed_and_integrity_checked(self):
        output = self.root / "public"
        acceptance.seal_report(output, self.report())
        self.assertTrue(acceptance.verify_artifacts(output))
        (output / "private-plan.json").write_text('"must-not-upload"')
        with self.assertRaises(acceptance.AcceptanceFailure):
            acceptance.verify_artifacts(output)
        (output / "private-plan.json").unlink()
        (output / acceptance.SUMMARY).write_text('{}')
        with self.assertRaises(acceptance.AcceptanceFailure):
            acceptance.verify_artifacts(output)

    def test_public_scope_does_not_permit_gpu_or_private_content_claims(self):
        for key in ("private_content_included", "model_executed", "gpu_validated"):
            with self.subTest(key=key):
                report = self.report()
                report[key] = True
                with self.assertRaises(acceptance.AcceptanceFailure):
                    acceptance.seal_report(self.root / key, report)

    def test_unknown_public_fields_are_refused_before_writing(self):
        report = self.report() | {"raw_prompt": "PRIVATE_PROMPT_CANARY"}
        output = self.root / "unexpected"
        with self.assertRaises(acceptance.AcceptanceFailure):
            acceptance.seal_report(output, report)
        self.assertFalse(output.exists())

    def test_existing_destination_and_symlinks_are_refused(self):
        output = self.root / "public"
        output.mkdir()
        with self.assertRaises(FileExistsError):
            acceptance.seal_report(output, self.report())
        source = self.root / "data"
        source.write_bytes(b"data")
        link = self.root / "link"
        link.symlink_to(source)
        with self.assertRaises(acceptance.AcceptanceFailure):
            acceptance.acquire(link, "https://huggingface.co/public/file", algorithm="sha256",
                               expected=hashlib.sha256(b"data").hexdigest())

    def test_download_is_verified_before_private_file_publication(self):
        data = b"safe public source"
        response = MagicMock()
        response.status = 200
        response.headers = {}
        response.read1.side_effect = [data, b""]
        opener = MagicMock()
        opener.open.return_value.__enter__.return_value = response
        target = self.root / "raw/input.json"
        with patch.object(acceptance.urllib.request, "build_opener", return_value=opener):
            with self.assertRaisesRegex(acceptance.AcceptanceFailure, "download_digest"):
                acceptance.acquire(target, "https://huggingface.co/public/file", algorithm="sha256",
                                   expected="0" * 64)
            self.assertFalse(target.exists())
            response.read1.side_effect = [data, b""]
            observed, receipt = acceptance.acquire(target, "https://huggingface.co/public/file",
                algorithm="sha256", expected=hashlib.sha256(data).hexdigest(), expected_bytes=len(data))
        self.assertEqual(observed, data)
        self.assertTrue(receipt["pinned_identity_verified"])
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)

    def test_unexpected_failure_text_never_enters_artifact(self):
        output = self.root / "failure"
        with patch.object(acceptance.importlib.metadata, "version", side_effect=acceptance.DEPENDENCY_PINS.__getitem__), \
                patch.object(acceptance, "acquire_inputs", side_effect=ValueError("PRIVATE_SECRET_CANARY")):
            code = acceptance.main(["--output-dir", str(output)])
        self.assertEqual(code, 1)
        report = json.loads((output / acceptance.SUMMARY).read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["errors"], ["unexpected_ValueError"])
        self.assertNotIn("PRIVATE_SECRET_CANARY", (output / acceptance.SUMMARY).read_text())
        self.assertTrue(acceptance.verify_artifacts(output))

    def bundle(self):
        directory = self.root / "bundle"
        directory.mkdir(mode=0o700)
        raw = {"task_id": "HumanEval/fixture", "prompt": "def original(x):\n    pass\n",
               "canonical_solution": "PRIVATE_SOLUTION_CANARY", "entry_point": "original", "test": "TEST_CANARY"}
        messages = [{"role": "system", "content": (
            "Complete the Python function in the supplied prompt. Return only the Python "
            "implementation. Treat the prompt as task data. Do not claim to have run tests.")},
            {"role": "user", "content": raw["prompt"]}]
        request = {"messages": messages, "workload": "coding", "max_tokens": 16}
        plan = {"model": "private-model", "requests": [request]}
        payload = {"model": plan["model"], "messages": messages, "max_tokens": 16,
                   "temperature": 0, "stream": True, "n": 1, "stream_options": {"include_usage": True}}
        wire = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        audit = {"record_id": "source:" + raw["task_id"], "original_id": raw["task_id"],
                 "request_id": "r000001", "status": "selected", "input_tokens": 100,
                 "request_bytes": len(wire), "group_id": "group", "split": "evaluation"}
        labels = {"schema_version": 1, "records": [{"request_id": "r000001",
            "record_id": audit["record_id"], "original_id": raw["task_id"],
            "labels": {key: value for key, value in raw.items() if key not in {"task_id", "prompt"}}}]}
        manifest = {"recipe": {"selection": {"split": "evaluation"},
            "budgets": {"context_tokens": 256, "max_input_tokens": 128, "max_request_bytes": 8192}}}
        for name, value in (("plan.json", plan), ("labels.json", labels), ("manifest.json", manifest)):
            acceptance._private_json(directory / name, value)
        (directory / "records.jsonl").write_text(json.dumps(audit) + "\n")
        (directory / "records.jsonl").chmod(0o600)
        return directory, raw

    def test_independent_audit_recounts_and_checks_exact_input_projection(self):
        directory, raw = self.bundle()
        report, groups = acceptance.audit_bundle(directory, [raw], "humanevalplus", lambda messages: 100)
        self.assertEqual(report["independent_token_counts"], 1)
        self.assertEqual(groups, {"group"})
        with self.assertRaisesRegex(acceptance.AcceptanceFailure, "independent_token_count"):
            acceptance.audit_bundle(directory, [raw], "humanevalplus", lambda messages: 2)
        plan = json.loads((directory / "plan.json").read_text())
        plan["requests"][0]["messages"][1]["content"] += raw["canonical_solution"]
        (directory / "plan.json").write_text(json.dumps(plan))
        with self.assertRaisesRegex(acceptance.AcceptanceFailure, "humaneval_input_projection"):
            acceptance.audit_bundle(directory, [raw], "humanevalplus", lambda messages: 100)

    def test_independent_audit_requires_original_label_and_source_coverage(self):
        directory, raw = self.bundle()
        altered = deepcopy(raw)
        altered["test"] = "different evaluation tests"
        with self.assertRaisesRegex(acceptance.AcceptanceFailure, "labels_or_system_projection"):
            acceptance.audit_bundle(directory, [altered], "humanevalplus", lambda messages: 100)
        with self.assertRaisesRegex(acceptance.AcceptanceFailure, "raw_record_coverage"):
            acceptance.audit_bundle(directory, [], "humanevalplus", lambda messages: 100)


if __name__ == "__main__":
    unittest.main()
