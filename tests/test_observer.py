"""Actual recorder I/O with deterministic barriers for saturation and failure."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from specpilot.observer import ObserverError, RoundObserver
from specpilot.rounds import load_rounds, validate_round


def record(index=0, **changes):
    row = dict(schema_version=1, run_id="fixture-run", request_group_id=f"group-{index}",
               split="train", prompt_ids=[f"prompt-{index}"], batch_size=1, padded_batch_size=1,
               context_mean=512.0, context_max=512.0, recent_accept=None,
               step=3, round_ms=2.0, committed_tokens=2, accepted_draft_tokens=1,
               source="fixture", complete_round=True)
    row.update(changes)
    return row


class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def observer(self, name="run", **kwargs):
        return RoundObserver(self.root / name, {"source": "fixture", "run_id": "fixture-run"}, **kwargs)

    def test_actual_round_audit_io_and_final_manifest(self):
        with self.observer(flush_every=1) as observer:
            self.assertTrue(observer.submit(record()))
            self.assertTrue(observer.audit({"kind": "zero_commit_excluded", "committed_tokens": 0}))
        stats = observer.stats()
        self.assertEqual(stats["status"], "closed")
        self.assertTrue(stats["complete_capture"])
        self.assertEqual(stats["counts"]["round_written"], 1)
        self.assertEqual(stats["counts"]["audit_written"], 1)
        self.assertEqual(stats["counts"]["round_flushed"], 1)
        self.assertEqual(stats["submitted"], 2)
        self.assertEqual(stats["source_counts_accepted"], {"fixture": 1})
        self.assertFalse(stats["gpu_execution_verified_by_observer"])
        self.assertGreater(stats["timings"]["producer_wall_ms_total"], 0)
        self.assertGreaterEqual(stats["timings"]["queue_wait_ms_mean"], 0)
        rows = load_rounds(self.root / "run/rounds.jsonl", allow_fixture=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].source, "fixture")
        audit = json.loads((self.root / "run/events.jsonl").read_text())
        self.assertEqual(audit["kind"], "zero_commit_excluded")
        manifest = json.loads((self.root / "run/observer.json").read_text())
        self.assertEqual(manifest, stats)

    def test_snapshots_cannot_be_mutated_by_caller(self):
        provenance = {"source": "fixture", "nested": {"revision": "first"}}
        observer = RoundObserver(self.root / "run", provenance)
        row = record()
        audit = {"kind": "candidate", "values": [1, 3, 5]}
        try:
            observer.submit(row)
            observer.audit(audit)
            row["prompt_ids"][0] = "changed"
            audit["values"].append(7)
            provenance["nested"]["revision"] = "changed"
            snapshot = observer.stats()
            snapshot["provenance"]["nested"]["revision"] = "again"
            snapshot["counts"]["round_accepted"] = 999
        finally:
            observer.close()
        self.assertEqual(load_rounds(self.root / "run/rounds.jsonl", allow_fixture=True)[0].prompt_ids, ("prompt-0",))
        self.assertEqual(json.loads((self.root / "run/events.jsonl").read_text())["values"], [1, 3, 5])
        self.assertEqual(observer.stats()["provenance"]["nested"]["revision"], "first")
        self.assertEqual(observer.stats()["counts"]["round_accepted"], 1)

    def test_queue_saturation_drops_without_waiting_and_accounts_loss(self):
        entered, release = threading.Event(), threading.Event()
        original = RoundObserver._write_payload

        def pause_first(observer, kind, payload):
            if not entered.is_set():
                entered.set()
                if not release.wait(timeout=3):
                    raise RuntimeError("test barrier timed out")
            return original(observer, kind, payload)

        with patch.object(RoundObserver, "_write_payload", pause_first):
            observer = self.observer(max_queue=1)
            try:
                self.assertTrue(observer.submit(record(0)))
                self.assertTrue(entered.wait(timeout=2))
                self.assertTrue(observer.submit(record(1)))
                start = time.monotonic()
                self.assertFalse(observer.submit(record(2)))
                self.assertLess(time.monotonic() - start, 0.5)
                self.assertFalse(observer.audit({"kind": "dropped"}))
                self.assertEqual(observer.stats()["queued_records"], 1)
            finally:
                release.set()
                stats = observer.close()
        self.assertEqual(stats["counts"]["round_attempted"], 3)
        self.assertEqual(stats["counts"]["round_accepted"], 2)
        self.assertEqual(stats["counts"]["round_written"], 2)
        self.assertEqual(stats["counts"]["round_dropped"], 1)
        self.assertEqual(stats["counts"]["audit_dropped"], 1)
        self.assertFalse(stats["complete_capture"])
        self.assertEqual(stats["split_registry_entries"], 4)

    def test_close_deadline_is_bounded_and_can_be_retried(self):
        entered, release = threading.Event(), threading.Event()
        original = RoundObserver._write_payload

        def pause(observer, kind, payload):
            entered.set()
            if not release.wait(timeout=3):
                raise RuntimeError("test barrier timed out")
            return original(observer, kind, payload)

        with patch.object(RoundObserver, "_write_payload", pause):
            observer = self.observer()
            try:
                observer.submit(record())
                self.assertTrue(entered.wait(timeout=2))
                start = time.monotonic()
                with self.assertRaisesRegex(ObserverError, "deadline"):
                    observer.close(timeout_s=0.01)
                self.assertLess(time.monotonic() - start, 0.5)
                with self.assertRaisesRegex(ObserverError, "no longer"):
                    observer.audit({"kind": "too_late"})
            finally:
                release.set()
                stats = observer.close()
        self.assertEqual(stats["counts"]["close_timeouts"], 1)
        self.assertEqual(stats["written"], 1)
        self.assertEqual(stats["status"], "closed")

    def test_close_drains_a_producer_admitted_before_close(self):
        entered, release = threading.Event(), threading.Event()

        def delayed_validate(value):
            entered.set()
            if not release.wait(timeout=3):
                raise RuntimeError("test barrier timed out")
            return validate_round(value)

        observer = self.observer()
        with patch("specpilot.observer.validate_round", delayed_validate), ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(observer.submit, record())
            try:
                self.assertTrue(entered.wait(timeout=2))
                with self.assertRaisesRegex(ObserverError, "deadline"):
                    observer.close(timeout_s=0.01)
            finally:
                release.set()
            self.assertTrue(future.result(timeout=2))
        stats = observer.close()
        self.assertEqual(stats["counts"]["round_written"], 1)
        self.assertEqual(stats["active_producers"], 0)

    def test_background_write_failure_surfaces_and_records_failure(self):
        with patch.object(RoundObserver, "_write_payload", side_effect=OSError("fixture write failure")):
            observer = self.observer()
            observer.submit(record())
            with self.assertRaisesRegex(ObserverError, "writer failed"):
                observer.close()
        stats = observer.stats()
        self.assertEqual(stats["status"], "failed")
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["written"], 0)
        self.assertEqual(stats["counts"]["round_abandoned"], 1)
        self.assertFalse(stats["complete_capture"])
        with self.assertRaisesRegex(ObserverError, "writer failed"):
            observer.audit({"kind": "after_failure"})
        manifest = json.loads((self.root / "run/observer.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["error"], {"type": "OSError", "operation": "write"})

    def test_manifest_failure_is_not_silent_success(self):
        with patch("specpilot.observer.write_json", side_effect=OSError("fixture manifest failure")):
            observer = self.observer()
            observer.submit(record())
            with self.assertRaisesRegex(ObserverError, "write_manifest"):
                observer.close()
        self.assertEqual(observer.stats()["error"]["operation"], "write_manifest")
        self.assertFalse(observer.stats()["complete_capture"])

    def test_split_leakage_is_rejected_before_enqueue(self):
        observer = self.observer()
        try:
            observer.submit(record())
            with self.assertRaisesRegex(ValueError, "prompt_id"):
                observer.submit(record(1, split="val", prompt_ids=["prompt-0"]))
            with self.assertRaisesRegex(ValueError, "request_group_id"):
                observer.submit(record(2, split="val", request_group_id="group-0"))
            # Repeated train rounds and changed batches are valid histories.
            observer.submit(record(3, request_group_id="group-0", batch_size=2, padded_batch_size=2,
                                   prompt_ids=["prompt-0", "prompt-3"]))
        finally:
            stats = observer.close()
        self.assertEqual(stats["counts"]["round_written"], 2)
        self.assertEqual(stats["counts"]["round_invalid"], 2)
        self.assertFalse(stats["complete_capture"])

    def test_provenance_does_not_upgrade_fixture_source(self):
        with self.observer() as observer:
            with self.assertRaisesRegex(ValueError, "source differs"):
                observer.submit(record(source="engine"))
            with self.assertRaises(ValueError):
                observer.submit(record(source="unknown"))
            observer.submit(record())
        stats = observer.stats()
        self.assertEqual(stats["source_counts_accepted"], {"fixture": 1})
        self.assertEqual(stats["counts"]["round_invalid"], 2)

    def test_incomplete_measurements_are_preserved_not_relabelled(self):
        with self.observer() as observer:
            observer.submit(record(complete_round=False, committed_tokens=0, accepted_draft_tokens=0))
        row = load_rounds(self.root / "run/rounds.jsonl", allow_fixture=True)[0]
        self.assertFalse(row.complete_round)
        self.assertEqual(row.committed_tokens, 0)

    def test_identity_and_record_size_bounds(self):
        observer = self.observer(max_identities=2, max_record_bytes=1024)
        try:
            observer.submit(record())
            with self.assertRaisesRegex(ValueError, "max_identities"):
                observer.submit(record(1))
            with self.assertRaisesRegex(ValueError, "max_record_bytes"):
                observer.audit({"kind": "large", "text": "x" * 2048})
            with self.assertRaises(ValueError):
                observer.audit({"not_finite": float("nan")})
            with self.assertRaises(ValueError):
                observer.audit({"nested": {1: "wrong_key"}})
        finally:
            stats = observer.close()
        self.assertEqual(stats["split_registry_entries"], 2)
        self.assertEqual(stats["counts"]["round_invalid"], 1)
        self.assertEqual(stats["counts"]["audit_invalid"], 3)

    def test_prior_files_are_never_overwritten(self):
        directory = self.root / "prior"
        directory.mkdir()
        prior = directory / "rounds.jsonl"
        prior.write_text("previous evidence\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "empty"):
            RoundObserver(directory, {"source": "fixture"})
        self.assertEqual(prior.read_text(), "previous evidence\n")

    def test_invalid_parameters_fail_before_creating_files(self):
        for index, options in enumerate(({"max_queue": True}, {"flush_every": 0},
                                          {"flush_interval_s": float("nan")}, {"max_record_bytes": 0},
                                          {"max_identities": False})):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.observer(name=f"invalid-{index}", **options)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_close_is_idempotent_and_stats_stay_independent(self):
        observer = self.observer()
        observer.submit(record())
        first = observer.close()
        self.assertEqual(first, observer.close())
        first["counts"]["round_written"] = 90
        self.assertEqual(observer.stats()["counts"]["round_written"], 1)
        with self.assertRaises(ObserverError):
            observer.submit(record(1))
        with self.assertRaises(ValueError):
            observer.close(timeout_s=0)


if __name__ == "__main__":
    unittest.main()
