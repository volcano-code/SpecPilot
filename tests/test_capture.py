"""Capture audits use real observer output; all records here are constructed tests."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from specpilot.bridge_config import validate_bridge_config
from specpilot.capture import audit_capture, merge_captures
from specpilot.observer import RoundObserver
from tests.test_observer import record


class CaptureAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def capture(self, name="run", *, source="fixture", rows=None, events=()):
        path = self.root / name
        with RoundObserver(path, {"source": source}, flush_every=1) as observer:
            for row in (rows if rows is not None else [record(source=source)]):
                observer.submit(row)
            for event in events:
                observer.audit(event)
        return path

    def change_manifest(self, path, update):
        target = path / "observer.json"
        manifest = json.loads(target.read_text())
        update(manifest)
        target.write_text(json.dumps(manifest) + "\n")

    def test_clean_fixture_is_valid_but_not_engine_training_evidence(self):
        result = audit_capture(self.capture())
        self.assertTrue(result["valid"], result["reasons"])
        self.assertFalse(result["eligible_for_training"])
        self.assertTrue(result["fixture_training_only"])
        self.assertEqual(result["source"], "fixture")
        self.assertEqual(result["splits"], {"train": 1})
        self.assertEqual(result["steps"], {"3": 1})
        self.assertFalse(result["gpu_validated"])
        self.assertIsNone(result["full_round_coverage"])

    def test_engine_source_can_be_structurally_eligible_without_gpu_claim(self):
        result = audit_capture(self.capture(source="engine"))
        self.assertTrue(result["valid"], result["reasons"])
        self.assertTrue(result["eligible_for_training"])
        self.assertFalse(result["gpu_validated"])
        self.assertFalse(result["content_hashes_verified"])

    def test_exclusions_and_incomplete_rows_remain_explicit(self):
        path = self.capture(source="engine", rows=[record(source="engine"),
             record(1, source="engine", complete_round=False, committed_tokens=0, accepted_draft_tokens=0)],
             events=[{"event": "round_excluded", "reason": "zero_retained_tokens"}])
        result = audit_capture(path)
        self.assertTrue(result["valid"], result["reasons"])
        self.assertTrue(result["eligible_for_training"])
        self.assertEqual(result["complete_rows"], 1)
        self.assertEqual(result["incomplete_rows"], 1)
        self.assertEqual(result["excluded_rounds"], 1)
        self.assertFalse(result["full_round_coverage"])

    def test_no_complete_row_is_not_eligible(self):
        result = audit_capture(self.capture(source="engine", rows=[], events=[{"event": "round_excluded"}]))
        self.assertTrue(result["valid"], result["reasons"])
        self.assertFalse(result["eligible_for_training"])
        self.assertIn("No complete observed round is available", result["training_reasons"])

    def test_deletion_and_addition_mismatch_final_counts(self):
        removed = self.capture("removed")
        (removed / "rounds.jsonl").write_text("")
        result = audit_capture(removed)
        self.assertFalse(result["valid"])
        self.assertTrue(any("round_written" in reason for reason in result["reasons"]))
        added = self.capture("added")
        with (added / "events.jsonl").open("a") as stream:
            stream.write('{"event":"extra"}\n')
        self.assertFalse(audit_capture(added)["valid"])

    def test_partial_and_malformed_jsonl_rejected(self):
        partial = self.capture("partial")
        target = partial / "rounds.jsonl"
        target.write_text(target.read_text().rstrip("\n"))
        result = audit_capture(partial)
        self.assertFalse(result["valid"])
        self.assertTrue(any("partial" in reason for reason in result["reasons"]))
        malformed = self.capture("malformed")
        (malformed / "events.jsonl").write_text('{"event":NaN}\n')
        self.assertFalse(audit_capture(malformed)["valid"])

    def test_running_and_failed_captures_are_rejected(self):
        observer = RoundObserver(self.root / "running", {"source": "fixture"})
        try:
            result = audit_capture(self.root / "running")
            self.assertFalse(result["valid"])
        finally:
            observer.close()
        failed = self.capture("failed")
        self.change_manifest(failed, lambda metadata: metadata.update(status="failed", error={"type": "OSError"}))
        self.assertFalse(audit_capture(failed)["valid"])

    def test_loss_counters_and_noninteger_counts_rejected(self):
        dropped = self.capture("dropped")
        self.change_manifest(dropped, lambda metadata: metadata["counts"].update(round_dropped=1))
        result = audit_capture(dropped)
        self.assertFalse(result["valid"])
        self.assertTrue(any("dropped" in reason for reason in result["reasons"]))
        bad_count = self.capture("bad-count")
        self.change_manifest(bad_count, lambda metadata: metadata["counts"].update(round_written=True))
        self.assertFalse(audit_capture(bad_count)["valid"])

    def test_source_tampering_does_not_upgrade_fixture(self):
        path = self.capture()
        target = path / "rounds.jsonl"
        row = json.loads(target.read_text())
        row["source"] = "engine"
        target.write_text(json.dumps(row) + "\n")
        result = audit_capture(path)
        self.assertFalse(result["valid"])
        self.assertFalse(result["eligible_for_training"])
        self.assertEqual(result["source"], "fixture")

    def test_cross_split_prompt_and_group_tampering_rejected(self):
        for field, replacement in (("prompt_ids", ["prompt-0"]), ("request_group_id", "group-0")):
            with self.subTest(field=field):
                path = self.capture(field, rows=[record(), record(1, split="val")])
                target = path / "rounds.jsonl"
                rows = [json.loads(line) for line in target.read_text().splitlines()]
                rows[1][field] = replacement
                target.write_text("".join(json.dumps(row) + "\n" for row in rows))
                result = audit_capture(path)
                self.assertFalse(result["valid"])
                self.assertTrue(any("leakage" in reason for reason in result["reasons"]))

    def test_bridge_summary_checks_reported_round_coverage(self):
        summary = {"event": "bridge_summary", "disabled": False,
                   "counters": {"rows_enqueued": 1, "rows_excluded": 1, "round_aborts": 0,
                                "observer_errors": 0, "observer_drops": 0,
                                "decode_started": 2, "decode_committed": 2}}
        path = self.capture(source="engine", events=[{"event": "round_excluded"}, summary])
        result = audit_capture(path)
        self.assertTrue(result["valid"], result["reasons"])
        self.assertTrue(result["eligible_for_training"])
        self.assertFalse(result["full_round_coverage"])
        target = path / "events.jsonl"
        events = [json.loads(line) for line in target.read_text().splitlines()]
        events[-1]["counters"]["rows_enqueued"] = 9
        target.write_text("".join(json.dumps(event) + "\n" for event in events))
        self.assertFalse(audit_capture(path)["valid"])

    def test_missing_files_and_unknown_source_return_reasons(self):
        result = audit_capture(self.root / "missing")
        self.assertFalse(result["valid"])
        self.assertFalse(result["eligible_for_training"])
        path = self.capture()
        self.change_manifest(path, lambda metadata: metadata["provenance"].pop("source"))
        result = audit_capture(path)
        self.assertFalse(result["valid"])
        self.assertEqual(result["source"], "unknown")

    def test_dummy_weights_and_simulated_acceptance_are_not_training_evidence(self):
        for index, capabilities in enumerate(({"load_format": "dummy"},
                {"draft_load_format": "dummy"}, {"simulate_accept_length": 4})):
            with self.subTest(capabilities=capabilities):
                path = self.capture(str(index), source="engine")
                self.change_manifest(path, lambda metadata: metadata["provenance"].update(capabilities=capabilities))
                result = audit_capture(path)
                self.assertTrue(result["valid"], result["reasons"])
                self.assertFalse(result["eligible_for_training"])
                self.assertFalse(result["gpu_validated"])

    def test_empty_bridge_summary_does_not_claim_full_coverage(self):
        summary = {"event": "bridge_summary", "disabled": False,
                   "counters": {"rows_enqueued": 0, "rows_excluded": 0, "round_aborts": 0,
                                "observer_errors": 0, "observer_drops": 0,
                                "decode_started": 0, "decode_committed": 0, "noop_forwards": 9}}
        result = audit_capture(self.capture(source="engine", rows=[], events=[summary]))
        self.assertTrue(result["valid"], result["reasons"])
        self.assertFalse(result["eligible_for_training"])
        self.assertFalse(result["full_round_coverage"])


class CaptureMergeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def capture(self, name, *, source="fixture", step=3, split="train", index=0,
                rows=None, events=(), provenance_changes=None):
        directory = self.root / name
        provenance = {"source": source}
        if source == "engine":
            # Constructed protocol tests, not measurements from the named GPU.
            provenance.update({
                "target_model": "test/target", "target_revision": "a" * 40,
                "draft_model": "test/draft", "draft_revision": "b" * 40,
                "sglang_version": "0.5.22", "bridge_version": "0.2.0",
                "torch_version": "constructed-test", "cuda_runtime": "constructed-test",
                "gpu_name": "constructed-test-GPU", "capabilities": {
                    "dtype": "bfloat16", "device": "cuda", "tp_size": 1,
                    "load_format": "safetensors", "draft_load_format": "safetensors",
                    "simulate_accept_length": 0},
                "execution_profile": {"kv_cache_dtype": "auto", "context_length": 4096,
                                      "mem_fraction_static": 0.7, "cuda_graph_bs_decode": [1, 2, 4],
                                      "scope": "declared config; not observed kernels"},
                "round_time_scope": "constructed synchronized worker forward",
                "excluded_from_round_time": ["observer write"], "timing_perturbs_execution": True,
                "prompt_id_scheme": "constructed-test-ids", "feature_history_scope": "prior committed rounds",
                "source_patch": {"state": "applied", "patch_id": "test-only",
                                 "files": [{"sha256": "c" * 64}], "sglang_root": "/test/sglang"},
                "config": validate_bridge_config({"run_id": name, "output_dir": str(directory),
                                                   "fixed_step": step, "split": split})})
        if provenance_changes:
            provenance_changes(provenance)
        if rows is None:
            rows = [record(index, source=source, run_id=name, step=step, split=split)]
        with RoundObserver(directory, provenance, flush_every=1) as observer:
            for row in rows:
                self.assertTrue(observer.submit(row))
            for event in events:
                self.assertTrue(observer.audit(event))
        return directory

    def test_collect_steps_merge_with_content_hashes_and_preserved_values(self):
        first = self.capture("step1", source="engine", step=1)
        second = self.capture("step3", source="engine", step=3,
                              provenance_changes=lambda p: p["source_patch"].update(sglang_root="/another/sglang"))
        third = self.capture("step5", source="engine", step=5, split="val", index=1)
        destination = self.root / "dataset" / "rounds.jsonl"
        result = merge_captures([first, second, third], destination)
        self.assertTrue(result["eligible_for_training"])
        self.assertEqual(result["steps"], {"1": 1, "3": 1, "5": 1})
        self.assertEqual(result["splits"], {"train": 2, "val": 1})
        self.assertFalse(result["gpu_validated"])
        self.assertIsNone(result["full_round_coverage"])
        self.assertEqual(result["rows_sha256"], hashlib.sha256(destination.read_bytes()).hexdigest())
        self.assertEqual(result, json.loads(Path(result["captures_path"]).read_text()))
        written = [json.loads(line) for line in destination.read_text().splitlines()]
        original = [json.loads((directory / "rounds.jsonl").read_text()) for directory in (first, second, third)]
        self.assertEqual(written, original)
        for entry in result["inputs"]:
            for name, digest in entry["file_sha256"].items():
                self.assertEqual(digest, hashlib.sha256((Path(entry["capture_dir"]) / name).read_bytes()).hexdigest())
        self.assertNotIn("fixed_step", result["matching_provenance"]["config"])
        self.assertEqual(result["matching_provenance"]["source_patch"]["files"], [{"sha256": "c" * 64}])

    def test_fixture_opt_in_preserves_exclusions_and_omits_incomplete_rows(self):
        directory = self.capture("fixture", rows=[record(), record(1, complete_round=False)],
                                 events=[{"event": "round_excluded", "reason": "zero_retained_tokens"}])
        output = self.root / "fixture.jsonl"
        with self.assertRaisesRegex(ValueError, "allow_fixture"):
            merge_captures([directory], output)
        self.assertFalse(output.exists())
        result = merge_captures([directory], output, allow_fixture=True)
        self.assertEqual(result["source"], "fixture")
        self.assertFalse(result["eligible_for_training"])
        self.assertTrue(result["fixture_training_only"])
        self.assertEqual(result["rows"], 1)
        self.assertEqual(result["omitted_incomplete_rows"], 1)
        self.assertEqual(result["excluded_rounds"], 1)
        self.assertFalse(result["full_round_coverage"])
        self.assertEqual(json.loads(output.read_text())["source"], "fixture")

    def test_all_inputs_audited_and_invalid_input_produces_no_output(self):
        bad = self.capture("bad")
        good = self.capture("good", index=1)
        (bad / "rounds.jsonl").write_text("")
        output = self.root / "uncreated" / "rounds.jsonl"
        with patch("specpilot.capture.audit_capture", wraps=audit_capture) as checked:
            with self.assertRaisesRegex(ValueError, "failed audit"):
                merge_captures([bad, good], output, allow_fixture=True)
        self.assertEqual(checked.call_count, 2)
        self.assertFalse(output.parent.exists())

    def test_duplicate_paths_and_mixed_sources_rejected(self):
        fixture = self.capture("fixture")
        engine = self.capture("engine", source="engine")
        output = self.root / "rounds.jsonl"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            merge_captures([fixture, fixture / ".." / fixture.name], output, allow_fixture=True)
        with self.assertRaisesRegex(ValueError, "cannot be merged together"):
            merge_captures([fixture, engine], output, allow_fixture=True)
        self.assertFalse(output.exists())

    def test_missing_revision_and_incompatible_environment_or_mode_rejected(self):
        first = self.capture("first", source="engine")
        changes = [lambda p: p.update(target_revision=None),
                   lambda p: p.update(draft_revision="d" * 40),
                   lambda p: p.update(gpu_name="different GPU"),
                   lambda p: p.update(torch_version="different torch"),
                   lambda p: p.update(round_time_scope="different timing boundary"),
                   lambda p: p["capabilities"].update(tp_size=2),
                   lambda p: p.update(execution_profile={}),
                   lambda p: p["execution_profile"].update(kv_cache_dtype="fp8"),
                   lambda p: p["config"].update(mode="observe"),
                   lambda p: p["config"].update(history_alpha=0.8)]
        for index, change in enumerate(changes):
            with self.subTest(change=index):
                second = self.capture(f"second-{index}", source="engine", provenance_changes=change)
                output = self.root / f"rejected-{index}.jsonl"
                with self.assertRaisesRegex(ValueError, "provenance"):
                    merge_captures([first, second], output)
                self.assertFalse(output.exists())

    def test_cross_input_prompt_and_group_leakage_checked_before_writes(self):
        first = self.capture("first", rows=[record()])
        for field, replacement in (("prompt_ids", ["prompt-0"]), ("request_group_id", "group-0")):
            with self.subTest(field=field):
                row = record(1, split="val")
                row[field] = replacement
                second = self.capture(field, rows=[row])
                output = self.root / "uncreated" / f"{field}.jsonl"
                with self.assertRaisesRegex(ValueError, "split leakage"):
                    merge_captures([first, second], output, allow_fixture=True)
                self.assertFalse(output.parent.exists())

    def test_incomplete_input_rows_cannot_hide_split_leakage(self):
        first = self.capture("first", rows=[record(), record(1, complete_round=False)])
        second = self.capture("second", rows=[record(1, split="val")])
        with self.assertRaisesRegex(ValueError, "split leakage"):
            merge_captures([first, second], self.root / "rounds.jsonl", allow_fixture=True)

    def test_empty_or_all_incomplete_capture_cannot_enter_merge(self):
        for name, rows in (("empty", []), ("incomplete", [record(complete_round=False)])):
            with self.subTest(name=name):
                directory = self.capture(name, rows=rows)
                with self.assertRaisesRegex(ValueError, "no complete"):
                    merge_captures([directory], self.root / "rounds.jsonl", allow_fixture=True)

    def test_config_must_describe_the_executed_rows(self):
        for name, row in (("run", record(source="engine", run_id="wrong")),
                          ("split", record(source="engine", run_id="split", split="val")),
                          ("step", record(source="engine", run_id="step", step=5))):
            with self.subTest(name=name):
                directory = self.capture(name, source="engine", rows=[row])
                with self.assertRaisesRegex(ValueError, "config"):
                    merge_captures([directory], self.root / "rounds.jsonl")

    def test_input_mutation_after_audit_detected_without_output(self):
        directory = self.capture("fixture")
        output = self.root / "merged.jsonl"
        def audit_then_mutate(path):
            result = audit_capture(path)
            target = path / "observer.json"
            metadata = json.loads(target.read_text())
            metadata["provenance"]["changed_after_audit"] = True
            target.write_text(json.dumps(metadata) + "\n")
            return result
        with patch("specpilot.capture.audit_capture", side_effect=audit_then_mutate):
            with self.assertRaisesRegex(ValueError, "changed during merge"):
                merge_captures([directory], output, allow_fixture=True)
        self.assertFalse(output.exists())

    def test_existing_output_or_companion_never_overwritten(self):
        directory = self.capture("fixture")
        for name, existing_companion in (("existing-rounds", False), ("existing-metadata", True)):
            with self.subTest(name=name):
                output = self.root / (name + ".jsonl")
                companion = Path(str(output) + ".captures.json")
                existing = companion if existing_companion else output
                missing = output if existing_companion else companion
                existing.write_text("preserve me")
                with self.assertRaises(FileExistsError):
                    merge_captures([directory], output, allow_fixture=True)
                self.assertEqual(existing.read_text(), "preserve me")
                self.assertFalse(missing.exists())

    def test_write_failure_cleans_up_only_new_output_files(self):
        directory = self.capture("fixture")
        output = self.root / "merged.jsonl"
        companion = Path(str(output) + ".captures.json")
        original_open = Path.open
        class FailingWriter:
            def __init__(self, stream):
                self.stream = stream
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.stream.close()
            def write(self, data):
                raise OSError("constructed disk failure")
        def open_with_failure(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            return FailingWriter(stream) if path == companion and args == ("xb",) else stream
        with patch.object(Path, "open", open_with_failure):
            with self.assertRaisesRegex(OSError, "constructed disk failure"):
                merge_captures([directory], output, allow_fixture=True)
        self.assertFalse(output.exists())
        self.assertFalse(companion.exists())
        self.assertTrue(audit_capture(directory)["valid"])


if __name__ == "__main__":
    unittest.main()
