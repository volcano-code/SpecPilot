"""Finite operational retention without changing immutable audit evidence."""
from dataclasses import FrozenInstanceError
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import traceback
import unittest
from unittest.mock import patch

from specpilot.service_logs import OperationalLogConfig, OperationalLogError, RotatingOperationalLog


class OperationalLogConfigTests(unittest.TestCase):
    def test_defaults_bounds_frozen_and_roundtrip(self):
        config = OperationalLogConfig.from_dict({})
        self.assertEqual(config.as_dict(), {"max_bytes": 1048576, "backup_count": 3})
        for raw in ({"max_bytes": 1024, "backup_count": 1},
                    {"max_bytes": 4194304, "backup_count": 8}):
            self.assertEqual(OperationalLogConfig.from_dict(raw).as_dict(), raw)
        with self.assertRaises(FrozenInstanceError):
            config.backup_count = 8
        exported = config.as_dict()
        exported["backup_count"] = 8
        self.assertEqual(config.backup_count, 3)

    def test_invalid_objects_fields_and_limits_never_echo_values(self):
        invalid = [None, True, [], "private-config-value", {"private-config-value": 1}]
        for name, lower, upper in (("max_bytes", 1024, 4194304), ("backup_count", 1, 8)):
            invalid.extend({name: value} for value in (
                None, True, False, 1.5, float("nan"), float("inf"), "private-config-value",
                [], {}, lower - 1, upper + 1,
            ))
        for raw in invalid:
            with self.subTest(raw=raw), self.assertRaises(ValueError) as raised:
                OperationalLogConfig.from_dict(raw)
            self.assertNotIn("private-config-value", str(raised.exception))


class OperationalLogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.index = 0

    def log(self, *, max_bytes=1024, backup_count=2, tenant_ids=()):
        self.index += 1
        log = RotatingOperationalLog(self.root / f"operational-{self.index}",
                                    OperationalLogConfig(max_bytes, backup_count), tenant_ids=tenant_ids)

        def cleanup():
            try:
                log.close()
            except OperationalLogError:
                pass

        self.addCleanup(cleanup)
        return log

    @staticmethod
    def request(log, index=0, **changes):
        log.emit("request_finished", **{"request_id": f"{index:032x}", "outcome": "completed",
                                       "elapsed_s": 0.125, **changes})

    def assert_sanitized(self, error):
        rendered = "".join(traceback.format_exception(error))
        self.assertNotIn("private-secret", rendered)
        self.assertIsNone(error.__cause__)

    def test_rotation_bounds_counts_order_hashes_and_audit_separation(self):
        audit = self.root / "observations"
        audit.mkdir()
        audit_payload = b'{"immutable":"audit-evidence"}\n'
        (audit / "events.jsonl").write_bytes(audit_payload)
        log = self.log(tenant_ids=("a" * 64,))
        with patch("specpilot.service_logs.time.time_ns", return_value=1000000000000000000):
            for index in range(40):
                self.request(log, index, tenant_id="a" * 64)
                current = log.snapshot()
                self.assertLessEqual(len(current["files"]), 3)
                self.assertLessEqual(current["retained_bytes"], 3072)
                self.assertEqual(current["total_records"],
                                 current["retained_records"] + current["dropped_records"])
                for item in current["files"]:
                    self.assertLessEqual((log.output_dir / item["file"]).stat().st_size, 1024)
        report = log.close()
        self.assertTrue(report["passed"])
        self.assertEqual(report["rotations"], 13)
        self.assertEqual(report["total_records"], 40)
        self.assertEqual(report["retained_records"], 7)
        self.assertEqual(report["dropped_records"], 33)
        self.assertEqual({path.name for path in log.output_dir.iterdir()},
                         {"events.jsonl", "events.jsonl.1", "events.jsonl.2"})
        records = []
        for item in report["files"]:
            raw = (log.output_dir / item["file"]).read_bytes()
            self.assertTrue(raw.endswith(b"\n"))
            self.assertEqual(item["bytes"], len(raw))
            self.assertEqual(item["records"], len(raw.splitlines()))
            self.assertEqual(item["sha256"], hashlib.sha256(raw).hexdigest())
            records.extend(json.loads(line) for line in raw.splitlines())
        self.assertEqual([record["sequence"] for record in records], list(range(34, 41)))
        self.assertEqual([record["request_id"] for record in records], [f"{i:032x}" for i in range(33, 40)])
        self.assertTrue(all(record["timestamp_ns"] == 1000000000000000000 for record in records))
        self.assertEqual((audit / "events.jsonl").read_bytes(), audit_payload)
        self.assertEqual(list(audit.iterdir()), [audit / "events.jsonl"])
        self.assertEqual(log.close(), report)

    def test_files_are_private_even_under_permissive_umask(self):
        previous = os.umask(0)
        try:
            log = self.log(tenant_ids=("team-a",))
            for index in range(20):
                self.request(log, index, tenant_id="team-a")
        finally:
            os.umask(previous)
        self.assertEqual(stat.S_IMODE(log.output_dir.stat().st_mode), 0o700)
        for path in log.output_dir.iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertTrue(log.close()["passed"])

    def test_lifecycle_fixed_codes_and_request_optional_alias(self):
        log = self.log(max_bytes=4096, tenant_ids=("team-a",))
        log.emit("service_started")
        self.request(log)
        self.request(log, 1, tenant_id="team-a", outcome="quota_rejected", elapsed_s=0)
        log.emit("service_draining")
        log.emit("service_failed", failure="metrics_recording_failed")
        log.emit("service_closed")
        report = log.close()
        self.assertTrue(report["passed"])
        records = [json.loads(line) for line in (log.output_dir / "events.jsonl").read_text().splitlines()]
        self.assertEqual([item["sequence"] for item in records], list(range(1, 7)))
        self.assertNotIn("tenant_id", records[1])
        self.assertEqual(records[2]["tenant_id"], "team-a")
        self.assertEqual(records[4]["failure"], "metrics_recording_failed")
        self.assertEqual(set(records[1]), {"schema_version", "sequence", "timestamp_ns", "kind",
                                           "request_id", "outcome", "elapsed_s"})

    def test_unknown_or_invalid_fields_fail_loudly_and_latch(self):
        valid = {"request_id": "a" * 32, "outcome": "completed", "elapsed_s": 0.1}
        invalid = [
            ("private-secret", {}), ([], {}),
            ("service_started", {"request_id": "a" * 32}),
            ("service_closed", {"failure": "service_report_write_failed"}),
            ("service_failed", {}), ("service_failed", {"failure": "private-secret"}),
            ("request_finished", {**valid, "private-secret": "private-secret"}),
            ("request_finished", {**valid, "message": "private-secret"}),
            ("request_finished", {**valid, "failure": "request_cleanup_timeout"}),
            ("request_finished", {**valid, "tenant_id": "private-secret"}),
        ]
        invalid.extend(("request_finished", {**valid, "request_id": value}) for value in
                       (None, True, 123, "private-secret", "a" * 31, "a" * 33, "A" * 32, "a" * 31 + "\n"))
        invalid.extend(("request_finished", {**valid, "outcome": value}) for value in
                       (None, [], 1, "private-secret", "completed\n"))
        invalid.extend(("request_finished", {**valid, "elapsed_s": value}) for value in
                       (None, True, -1, "private-secret", float("nan"), float("inf"), 10**10000))
        for index, (kind, fields) in enumerate(invalid):
            with self.subTest(case=index):
                log = self.log(tenant_ids=("team-a",))
                with self.assertRaises(OperationalLogError) as raised:
                    log.emit(kind, **fields)
                self.assert_sanitized(raised.exception)
                self.assertEqual(log.snapshot()["failure"], "operational_log_event_invalid")
                with self.assertRaises(OperationalLogError):
                    log.emit("service_started")
                self.assertEqual((log.output_dir / "events.jsonl").read_bytes(), b"")
                self.assertFalse(log.close()["passed"])

    def test_configured_aliases_are_validated_and_copied(self):
        aliases = ["team-a"]
        log = self.log(tenant_ids=aliases)
        aliases[:] = ["private-secret"]
        self.request(log, tenant_id="team-a")
        self.assertTrue(log.close()["passed"])
        for aliases in (None, "team-a", ["team-a", "team-a"], ["private/secret"], [None], ["a"] * 129):
            with self.assertRaises(ValueError):
                RotatingOperationalLog(self.root / "unused", OperationalLogConfig(), tenant_ids=aliases)
        self.assertFalse((self.root / "unused").exists())

    def test_snapshot_is_memory_only_and_returned_data_is_independent(self):
        log = self.log()
        log.emit("service_started")
        expected = log.snapshot()
        with patch("specpilot.service_logs.os.stat", side_effect=AssertionError("filesystem access")), \
             patch("specpilot.service_logs.os.open", side_effect=AssertionError("filesystem access")), \
             patch("specpilot.service_logs.os.read", side_effect=AssertionError("filesystem access")):
            result = log.snapshot()
        self.assertEqual(result, expected)
        result["config"]["max_bytes"] = 0
        result["files"][0]["records"] = 999
        self.assertEqual(log.snapshot(), expected)
        with patch("os.scandir", side_effect=AssertionError("directory scan")), \
             patch("os.listdir", side_effect=AssertionError("directory scan")):
            report = log.close()
        report["files"].clear()
        self.assertEqual(len(log.close()["files"]), 1)

    def test_existing_directories_files_and_symlink_components_are_never_overwritten(self):
        existing = self.root / "existing"
        existing.mkdir()
        marker = existing / "events.jsonl"
        marker.write_bytes(b"private-secret")
        plain = self.root / "plain"
        plain.write_bytes(b"private-secret")
        leaf_link = self.root / "leaf-link"
        leaf_link.symlink_to(existing, target_is_directory=True)
        parent_link = self.root / "parent-link"
        parent_link.symlink_to(existing, target_is_directory=True)
        for path in (existing, plain, leaf_link, parent_link / "new", existing / ".." / "escaped"):
            with self.subTest(path=path.name), self.assertRaises(OperationalLogError) as raised:
                RotatingOperationalLog(path, OperationalLogConfig())
            self.assert_sanitized(raised.exception)
        self.assertEqual(marker.read_bytes(), b"private-secret")
        self.assertEqual(plain.read_bytes(), b"private-secret")
        self.assertTrue(leaf_link.is_symlink())
        self.assertFalse((existing / "new").exists())
        self.assertFalse((self.root / "escaped").exists())

    def test_unexpected_archive_symlink_or_file_is_rejected_without_touching_it(self):
        external = self.root / "private-secret"
        external.write_bytes(b"private-secret")
        for symlink in (True, False):
            log = self.log()
            log.emit("service_started")
            unexpected = log.output_dir / "events.jsonl.1"
            if symlink:
                unexpected.symlink_to(external)
            else:
                unexpected.write_bytes(b"private-secret")
            with self.assertRaises(OperationalLogError):
                log.emit("service_draining")
            self.assertEqual(unexpected.read_bytes(), b"private-secret")
            self.assertEqual(external.read_bytes(), b"private-secret")
            with self.assertRaises(OperationalLogError):
                log.close()

    def test_active_replacement_hardlinks_and_equal_size_tampering_are_detected(self):
        for operation in ("replace", "hardlink", "content"):
            with self.subTest(operation=operation):
                log = self.log()
                log.emit("service_started")
                active = log.output_dir / "events.jsonl"
                original = active.read_bytes()
                if operation == "replace":
                    active.unlink()
                    active.write_bytes(original)
                    active.chmod(0o600)
                elif operation == "hardlink":
                    os.link(active, self.root / "linked")
                else:
                    active.write_bytes(original.replace(b"service_started", b"service_starteX"))
                with self.assertRaises(OperationalLogError) as raised:
                    log.close()
                self.assertEqual(raised.exception.code, "operational_log_integrity_failed")
                self.assertEqual(log.snapshot()["status"], "failed")

    def test_write_failure_is_sanitized_and_stops_later_writes(self):
        log = self.log()
        with patch("specpilot.service_logs.os.write", side_effect=OSError("private-secret")):
            with self.assertRaises(OperationalLogError) as raised:
                log.emit("service_started")
        self.assert_sanitized(raised.exception)
        self.assertEqual(raised.exception.code, "operational_log_write_failed")
        with patch("specpilot.service_logs.os.write", side_effect=AssertionError("must not write")):
            with self.assertRaises(OperationalLogError):
                log.emit("service_draining")
        report = log.close()
        self.assertFalse(report["passed"])
        self.assertEqual(report["total_records"], 0)
        self.assertEqual(report["files"][0]["bytes"], 0)

    def test_short_write_stays_bounded_and_cannot_produce_a_passing_report(self):
        log = self.log()
        original_write = os.write

        def short_write(descriptor, payload):
            return original_write(descriptor, payload[:-1])

        with patch("specpilot.service_logs.os.write", side_effect=short_write):
            with self.assertRaises(OperationalLogError):
                log.emit("service_started")
        self.assertLessEqual((log.output_dir / "events.jsonl").stat().st_size, 1024)
        self.assertEqual(log.snapshot()["total_records"], 0)
        with self.assertRaises(OperationalLogError):
            log.close()

    def test_rotation_failure_keeps_retention_accounting_and_never_echoes_exception(self):
        log = self.log(tenant_ids=("a" * 64,))
        with patch("specpilot.service_logs.time.time_ns", return_value=1000000000000000000):
            for index in range(12):
                self.request(log, index, tenant_id="a" * 64)
            with patch("specpilot.service_logs.os.link", side_effect=OSError("private-secret")):
                with self.assertRaises(OperationalLogError) as raised:
                    self.request(log, 12, tenant_id="a" * 64)
        self.assert_sanitized(raised.exception)
        report = log.close()
        self.assertFalse(report["passed"])
        self.assertEqual(report["failure"], "operational_log_rotate_failed")
        self.assertEqual(report["rotations"], 3)
        self.assertEqual(report["total_records"], 12)
        self.assertEqual(report["retained_records"], 6)
        self.assertEqual(report["dropped_records"], 6)
        self.assertEqual(report["retained_records"], sum(
            len((log.output_dir / item["file"]).read_bytes().splitlines()) for item in report["files"]))

    def test_close_read_and_flush_failures_are_typed_latched_and_release_handles(self):
        for target in ("os.read", "os.fsync"):
            with self.subTest(target=target):
                log = self.log()
                log.emit("service_started")
                with patch("specpilot.service_logs." + target, side_effect=OSError("private-secret")):
                    with self.assertRaises(OperationalLogError) as raised:
                        log.close()
                self.assert_sanitized(raised.exception)
                self.assertEqual(log.snapshot()["status"], "failed")
                self.assertIsNone(log._fd)
                self.assertIsNone(log._dir_fd)
                self.assertIsNone(log._parent_fd)
                with self.assertRaises(OperationalLogError):
                    log.close()

    def test_empty_close_and_emitting_after_close(self):
        log = self.log()
        report = log.close()
        self.assertTrue(report["passed"])
        self.assertEqual(report["total_records"], 0)
        self.assertEqual(report["files"][0]["sha256"], hashlib.sha256(b"").hexdigest())
        with self.assertRaises(OperationalLogError) as raised:
            log.emit("service_started")
        self.assertEqual(raised.exception.code, "operational_log_closed")
        self.assertEqual(log.close(), report)


if __name__ == "__main__":
    unittest.main()
