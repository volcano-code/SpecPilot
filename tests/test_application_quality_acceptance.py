"""Closed public evidence and an independent actual-HTTP quality acceptance."""
from copy import deepcopy
import asyncio
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import validate_application_quality as acceptance


class ApplicationQualityAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def report(self, *, passed=False):
        report = {"schema_version": 1, "validator": "private-output-quality-cpu", "status": "failed",
            "scope": "constructed_responses_over_real_loopback_http_sse", "python_version": "3.12.16",
            "official_dataset": False, "model_executed": False, "gpu_validated": False,
            "performance_claims_allowed": False, "private_content_included": False, "safe_to_upload": True,
            "elapsed_s": 0, "campaign": None, "errors": ["unexpected_Exception"], "source_code_sha256": None}
        if passed:
            report.update(status="passed", errors=[], source_code_sha256=acceptance.current_source_hashes())
            report["campaign"] = {"offered": 11, "hotpot_offered": 10, "coding_offered": 1,
                "http_requests": 11, "observed_responses": 11,
                "transport_outcome_counts": dict(acceptance.OUTCOMES),
                "quality_status_counts": dict(acceptance.QUALITY_STATUSES),
                "quality_metric_sums": dict(acceptance.EXPECTED_SUMS),
                "quality_metrics": {key: value / 10 for key, value in acceptance.EXPECTED_SUMS.items()},
                "retained_bytes": 541, "observed_bytes": 1309, "response_byte_limit": 256,
                "budget_exceeded_requests": 1, "truncated_requests": 1} | dict.fromkeys(acceptance.FLAGS, True)
        return report

    def reseal(self, output, report):
        raw = acceptance._bytes(report)
        (output / acceptance.SUMMARY).write_bytes(raw)
        (output / acceptance.SEAL).write_bytes(acceptance._bytes({"schema_version": 1, "files": [{
            "path": acceptance.SUMMARY, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}]}))

    def test_complete_numeric_report_is_verified_against_current_source_bytes(self):
        output = self.root / "complete"
        acceptance.seal_report(output, self.report(passed=True))
        self.assertTrue(acceptance.verify_artifacts(output))
        self.assertEqual({path.name for path in output.iterdir()}, {acceptance.SUMMARY, acceptance.SEAL})

    def test_missing_campaign_or_sources_cannot_be_promoted_to_pass(self):
        for field in ("campaign", "source_code_sha256"):
            report = self.report(passed=True)
            report[field] = None
            with self.subTest(field=field), self.assertRaisesRegex(acceptance.AcceptanceFailure, "public_pass_evidence"):
                acceptance.verify_public_schema(report)
        report = self.report(passed=True)
        report["errors"] = ["unexpected_ValueError"]
        with self.assertRaises(acceptance.AcceptanceFailure):
            acceptance.verify_public_schema(report)

    def test_changed_sources_are_rejected_after_outer_artifact_resealing(self):
        output = self.root / "changed"
        report = self.report(passed=True)
        acceptance.seal_report(output, report)
        report["source_code_sha256"]["specpilot/application_outputs.py"] = "a" * 64
        self.reseal(output, report)
        with self.assertRaisesRegex(acceptance.AcceptanceFailure, "source_mismatch"):
            acceptance.verify_artifacts(output)
        stderr = io.StringIO()
        with patch("sys.stderr", stderr):
            self.assertEqual(acceptance.main(["--verify-artifacts", str(output)]), 2)
        self.assertIn("source_mismatch", stderr.getvalue())

    def test_unknown_public_fields_and_scope_escalations_are_refused_before_write(self):
        for name in ("official_dataset", "model_executed", "gpu_validated", "performance_claims_allowed",
                     "private_content_included", "private_answer"):
            report = self.report()
            report[name] = True if name != "private_answer" else "PRIVATE_CANARY"
            output = self.root / name
            with self.subTest(name=name), self.assertRaises(acceptance.AcceptanceFailure):
                acceptance.seal_report(output, report)
            self.assertFalse(output.exists())

    def test_unknown_error_messages_and_subclass_names_never_leave(self):
        private_error = type("PRIVATE_EXCEPTION_CANARY", (Exception,), {})
        self.assertEqual(acceptance.failure_code(private_error("private")), "unexpected_Exception")
        self.assertEqual(acceptance.failure_code(acceptance.AcceptanceFailure("PRIVATE_ERROR_CANARY")),
                         "unexpected_AcceptanceFailure")
        for errors in ([], ["PRIVATE_ERROR_CANARY"], ["unexpected_PRIVATE_EXCEPTION_CANARY"]):
            with self.subTest(errors=errors), self.assertRaises(acceptance.AcceptanceFailure):
                acceptance.verify_public_schema(self.report() | {"errors": errors})

    def test_partial_transport_and_quality_coverage_cannot_pass(self):
        for field in ("offered", "hotpot_offered", "http_requests", "observed_responses"):
            report = self.report(passed=True)
            report["campaign"][field] -= 1
            with self.subTest(field=field), self.assertRaises(acceptance.AcceptanceFailure):
                acceptance.verify_public_schema(report)
        for collection in ("transport_outcome_counts", "quality_status_counts"):
            report = self.report(passed=True)
            first = next(iter(report["campaign"][collection]))
            report["campaign"][collection][first] += 1
            with self.subTest(collection=collection), self.assertRaises(acceptance.AcceptanceFailure):
                acceptance.verify_public_schema(report)

    def test_survivor_only_metric_and_boolean_count_tampering_are_rejected(self):
        for field, value in (("quality_metrics", {key: score / 3 for key, score in acceptance.EXPECTED_SUMS.items()}),
                             ("coding_offered", True), ("observed_bytes", 600),
                             ("retained_bytes", 100000), ("retained_bytes", 700),
                             ("observed_bytes", 1500), ("independent_quality_verified", False)):
            report = self.report(passed=True)
            report["campaign"][field] = value
            with self.subTest(field=field), self.assertRaises(acceptance.AcceptanceFailure):
                acceptance.verify_public_schema(report)

    def test_nonfinite_and_boolean_metric_values_are_rejected(self):
        for value in (float("nan"), float("inf"), True):
            report = self.report(passed=True)
            report["campaign"]["quality_metric_sums"]["sp_em"] = value
            with self.subTest(value=value), self.assertRaises(acceptance.AcceptanceFailure):
                acceptance.verify_public_schema(report)

    def test_extra_files_changed_bytes_and_symlinks_prevent_upload(self):
        output = self.root / "public"
        acceptance.seal_report(output, self.report())
        (output / "private.json").write_text("PRIVATE_TEXT")
        with self.assertRaises(acceptance.AcceptanceFailure):
            acceptance.verify_artifacts(output)
        (output / "private.json").unlink()
        report_path = output / acceptance.SUMMARY
        old = report_path.read_bytes()
        report_path.write_bytes(old + b" ")
        with self.assertRaises(acceptance.AcceptanceFailure):
            acceptance.verify_artifacts(output)
        report_path.unlink()
        alternate = self.root / "elsewhere.json"
        alternate.write_bytes(old)
        report_path.symlink_to(alternate)
        with self.assertRaises(acceptance.AcceptanceFailure):
            acceptance.verify_artifacts(output)

    def test_seal_schema_boolean_cannot_masquerade_as_integer_version(self):
        output = self.root / "public"
        acceptance.seal_report(output, self.report())
        seal = json.loads((output / acceptance.SEAL).read_bytes())
        seal["schema_version"] = True
        (output / acceptance.SEAL).write_text(json.dumps(seal))
        with self.assertRaisesRegex(acceptance.AcceptanceFailure, "public_seal"):
            acceptance.verify_artifacts(output)

    def test_operational_failure_returns_failure_and_only_fixed_public_error(self):
        output = self.root / "failed"
        with patch.object(acceptance, "run_campaign", side_effect=ValueError("PRIVATE_ERROR_CANARY")):
            self.assertEqual(acceptance.main(["--output-dir", str(output)]), 1)
        report = json.loads((output / acceptance.SUMMARY).read_bytes())
        self.assertEqual(report["errors"], ["unexpected_ValueError"])
        self.assertEqual(report["status"], "failed")
        self.assertIsNone(report["campaign"])
        self.assertNotIn("PRIVATE_ERROR_CANARY", (output / acceptance.SUMMARY).read_text())
        self.assertTrue(acceptance.verify_artifacts(output))

    def test_existing_destination_is_not_overwritten(self):
        output = self.root / "existing"
        output.mkdir()
        (output / "owner.txt").write_text("preserve")
        with patch("sys.stderr", io.StringIO()):
            self.assertEqual(acceptance.main(["--output-dir", str(output)]), 2)
        self.assertEqual((output / "owner.txt").read_text(), "preserve")

    def test_independent_reference_metrics_cover_partial_joint_and_invalid_references(self):
        documents = [{"id": "d001", "title": "title", "sentences": ["one", "two"]}]
        labels = {"answer": "The amber stone.", "supporting_facts": [["title", 0], ["title", 1]]}
        metrics = acceptance.reference_metrics('{"answer":"amber","citations":[["d001",0]]}', labels, documents)
        self.assertEqual(metrics["em"], 0)
        self.assertAlmostEqual(metrics["f1"], 2 / 3)
        self.assertAlmostEqual(metrics["sp_f1"], 2 / 3)
        self.assertAlmostEqual(metrics["joint_f1"], 0.4)
        for prediction in ('{"answer":"amber","citations":[["d999",0]]}',
                           '{"answer":"amber","citations":[["d001",2]]}',
                           '{"answer":"amber","citations":[["d001",0],["d001",0]]}',
                           '{"answer":"amber","answer":"stone","citations":[]}'):
            with self.subTest(prediction=prediction), self.assertRaises(ValueError):
                acceptance.reference_metrics(prediction, labels, documents)

    def test_actual_loopback_campaign_has_all_offered_rows_and_no_private_artifacts(self):
        output = self.root / "live"
        code = acceptance.main(["--output-dir", str(output)])
        report = json.loads((output / acceptance.SUMMARY).read_bytes()) if (output / acceptance.SUMMARY).is_file() else {}
        # Fixed error categories are safe diagnostics; raw exception messages,
        # source requests and response text must never reach the CI test log.
        errors = [value for value in report.get("errors", []) if value in acceptance.ERROR_CODES]
        self.assertEqual(code, 0, msg="public error codes: " + repr(errors))
        self.assertTrue(acceptance.verify_artifacts(output))
        report = json.loads((output / acceptance.SUMMARY).read_bytes())
        self.assertEqual(report["campaign"]["transport_outcome_counts"], acceptance.OUTCOMES)
        self.assertEqual(report["campaign"]["hotpot_offered"], 10)
        self.assertEqual(report["campaign"]["quality_status_counts"], acceptance.QUALITY_STATUSES)
        for file in output.iterdir():
            raw = file.read_bytes()
            for canary in (acceptance.MODEL, acceptance.TENANT, acceptance.TOKEN, acceptance.QUESTION,
                           acceptance.TITLE, acceptance.CODE_PROMPT, acceptance.CODE_OUTPUT, acceptance.LABEL_CANARY):
                self.assertNotIn(canary.encode(), raw)

    def test_handler_cancelled_during_writer_close_always_releases_ownership(self):
        async def exercise():
            closing = asyncio.Event()
            blocker = asyncio.Event()
            class Reader:
                async def readuntil(self, separator):
                    raise ConnectionResetError()
            class Writer:
                def close(self):
                    pass
                async def wait_closed(self):
                    closing.set()
                    await blocker.wait()
            class Listener:
                def close(self):
                    pass
                async def wait_closed(self):
                    pass
            server = acceptance.FixtureServer({"requests": [], "model": acceptance.MODEL})
            server.server = Listener()
            handler = asyncio.create_task(server.handle(Reader(), Writer()))
            await asyncio.wait_for(closing.wait(), timeout=1)
            await server.close()
            self.assertTrue(handler.cancelled())
            self.assertFalse(server.tasks)
            self.assertFalse(server.writers)
            self.assertFalse(server.errors)
        asyncio.run(exercise())

    def test_independent_audit_rejects_boolean_score_counts_and_coding_promotion(self):
        from specpilot.application_quality import score_application_quality
        _, plan, labels = acceptance.fixture_dataset(self.root)
        responses = []
        for index, request in enumerate(plan["requests"], 1):
            case = acceptance._request_case(request)
            failed = case in {"http_error", "timeout", "missing_done", "byte_limit"}
            observed = 0 if case == "http_error" else len(acceptance.fixture_response(case).encode())
            text = ("" if case == "http_error" else "PRIVATE_DEV16_OUTPUT_PREFIX:" if case == "byte_limit"
                    else acceptance.fixture_response(case))
            responses.append({"request_id": f"r{index:06d}",
                "outcome": {"http_error": "http_error", "timeout": "timeout", "missing_done": "incomplete_stream",
                            "byte_limit": "internal_error"}.get(case, "completed"),
                "finish_reason": None if case in {"http_error", "timeout", "byte_limit"} else "length" if case == "finish_length" else "stop",
                "capture_complete": not failed, "done_received": not failed,
                "text": text, "observed_bytes": observed, "retained_bytes": len(text.encode()),
                "limit_exceeded": case == "byte_limit", "attempted": True,
                "completion_tokens": None if case in {"http_error", "timeout", "byte_limit"} else 64 if case == "finish_length" else 5})
        scored = score_application_quality(plan, labels, responses)
        acceptance.audit_quality(plan, labels, responses, scored)
        exact_index = next(index for index, label in enumerate(labels) if label["original_id"] == "exact")
        coding_index = next(index for index, label in enumerate(labels) if label["adapter"] == "humanevalplus")
        for change in ("individual_metric", "sum_metric", "coding_count", "status_count", "coding_status"):
            mutated = deepcopy(scored)
            if change == "individual_metric": mutated["records"][exact_index]["metrics"]["em"] = True
            if change == "sum_metric": mutated["summary"]["hotpotqa"]["metric_sums"]["sp_em"] = True
            if change == "coding_count": mutated["summary"]["humanevalplus"]["offered"] = True
            if change == "status_count": mutated["summary"]["hotpotqa"]["status_counts"]["truncated"] = True
            if change == "coding_status": mutated["records"][coding_index]["status"] = "scored"
            with self.subTest(change=change), self.assertRaises(acceptance.AcceptanceFailure):
                acceptance.audit_quality(plan, labels, responses, mutated)


if __name__ == "__main__":
    unittest.main()
