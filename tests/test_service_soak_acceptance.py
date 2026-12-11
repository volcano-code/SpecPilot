"""Failure boundaries for the measured runner; these tests do not attest Docker."""
from collections import Counter
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.validate_service_deployment import seal_artifacts
from scripts.validate_service_soak import (LOG_MAX_BYTES, MAX_FIXTURE_REQUESTS, PROFILES,
    SUMMARY, SoakAcceptance, cgroup_observation, disk_observation, gateway_observation,
    main, process_start_ticks, verify_artifacts)
from scripts.validate_service import FRAGMENTS


class ProcObservationTests(unittest.TestCase):
    def fixture(self, root):
        proc, cgroup = root / "proc", root / "cgroup"
        pid = proc / "345"
        pid.mkdir(parents=True)
        (pid / "fd").mkdir()
        (pid / "fd/0").touch()
        (pid / "fd/1").touch()
        (pid / "stat").write_text("345 (a process ) with spaces) " + " ".join(["S"] + ["0"] * 18 + ["100"]) + "\n")
        (pid / "status").write_text("Name:\tfixture\nVmRSS:\t2048 kB\nThreads:\t3\n")
        (proc / "uptime").write_text("100.5 40\n")
        (pid / "cgroup").write_text("0::/owned\n")
        owned = cgroup / "owned"
        owned.mkdir(parents=True)
        (owned / "memory.current").write_text("3145728\n")
        (owned / "pids.current").write_text("7\n")
        return proc, cgroup

    def test_gateway_rss_and_threads_are_distinct_from_cgroup_memory_and_tasks(self):
        with tempfile.TemporaryDirectory() as temporary:
            proc, cgroup = self.fixture(Path(temporary))
            self.assertEqual(process_start_ticks(345, proc_root=proc), 100)
            with patch("scripts.validate_service_soak.os.sysconf", return_value=100):
                actual = gateway_observation(345, proc_root=proc)
            self.assertEqual(actual, {"rss_bytes": 2097152, "fd_count": 2,
                                     "thread_count": 3, "uptime_s": 99.5})
            self.assertEqual(cgroup_observation(345, proc_root=proc, cgroup_root=cgroup),
                             {"memory_bytes": 3145728, "pids": 7})

    def test_missing_cgroup_v2_cannot_be_replaced_by_zero_measurements(self):
        with tempfile.TemporaryDirectory() as temporary:
            proc, cgroup = self.fixture(Path(temporary))
            (proc / "345/cgroup").write_text("2:memory:/owned\n")
            with self.assertRaises(ValueError):
                cgroup_observation(345, proc_root=proc, cgroup_root=cgroup)
            (proc / "345/cgroup").write_text("0::/owned\n")
            (cgroup / "owned/memory.current").unlink()
            with self.assertRaises(FileNotFoundError):
                cgroup_observation(345, proc_root=proc, cgroup_root=cgroup)

    def test_cgroup_traversal_and_link_escape_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            proc, cgroup = self.fixture(root)
            (proc / "345/cgroup").write_text("0::/../private\n")
            with self.assertRaises(ValueError):
                cgroup_observation(345, proc_root=proc, cgroup_root=cgroup)
            (cgroup / "escape").symlink_to(root, target_is_directory=True)
            (proc / "345/cgroup").write_text("0::/escape\n")
            with self.assertRaises(ValueError):
                cgroup_observation(345, proc_root=proc, cgroup_root=cgroup)

    def test_changed_process_and_invalid_rss_units_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            proc, _ = self.fixture(Path(temporary))
            with patch("scripts.validate_service_soak.process_start_ticks", side_effect=[100, 101]):
                with self.assertRaises(ValueError):
                    gateway_observation(345, proc_root=proc)
            (proc / "345/status").write_text("VmRSS: 2048 MiB\nThreads: 3\n")
            with self.assertRaises(ValueError):
                gateway_observation(345, proc_root=proc)
            for pid in (True, 0, -1, "345"):
                with self.subTest(pid=pid), self.assertRaises(ValueError):
                    process_start_ticks(pid, proc_root=proc)


class OwnedDiskObservationTests(unittest.TestCase):
    def fixture(self, root):
        for role in ("gateway", "prometheus", "grafana"):
            (root / "state" / role).mkdir(parents=True)
        run = root / "state/gateway/runs/fixture"
        (run / "observations").mkdir(parents=True)
        (run / "operational").mkdir()
        (run / "observations/events.jsonl").write_bytes(b"audit grows" * 50)
        (run / "operational/events.jsonl").write_bytes(b"log" * 10)
        (run / "operational/events.jsonl.1").write_bytes(b"old" * 8)
        (root / "state/prometheus/wal").mkdir()
        (root / "state/prometheus/wal/00000000").write_bytes(b"W" * 100)
        (root / "state/grafana/grafana.db").write_bytes(b"G" * 20)
        return run

    def test_audit_growth_is_accounted_separately_from_rotated_operational_logs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            self.assertEqual(disk_observation(root), {"gateway_audit_bytes": 550,
                "gateway_log_bytes": 54, "prometheus_bytes": 100, "grafana_bytes": 20})

    def test_state_links_and_excessive_operational_logs_fail_instead_of_being_skipped(self):
        for mutation in ("symlink", "oversize", "extra-backup"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                run = self.fixture(root)
                if mutation == "symlink":
                    (root / "state/grafana/private").symlink_to(root)
                elif mutation == "oversize":
                    (run / "operational/events.jsonl").write_bytes(b"x" * (LOG_MAX_BYTES + 1))
                else:
                    (run / "operational/events.jsonl.3").write_bytes(b"unexpected backup")
                with self.assertRaises(ValueError):
                    disk_observation(root)

    def test_live_rotation_retries_the_complete_scan_and_still_requires_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            expected = disk_observation(root)
            with patch("scripts.validate_service_soak._disk_observation_once",
                       side_effect=[FileNotFoundError("rotation"), expected]) as scan:
                self.assertEqual(disk_observation(root), expected)
            self.assertEqual(scan.call_count, 2)
            with patch("scripts.validate_service_soak._disk_observation_once",
                       side_effect=FileNotFoundError("continuous churn")) as scan:
                with self.assertRaises(FileNotFoundError):
                    disk_observation(root)
            self.assertEqual(scan.call_count, 3)
            with patch("scripts.validate_service_soak._disk_observation_once",
                       side_effect=PermissionError("unreadable")) as scan:
                with self.assertRaises(PermissionError):
                    disk_observation(root)
            self.assertEqual(scan.call_count, 1)


class LiveRunnerBoundaryTests(unittest.TestCase):
    def acceptance(self, root, mode="rehearsal"):
        acceptance = SoakAcceptance(root, "unused-test-image", mode)
        self.addCleanup(acceptance.private.cleanup)
        return acceptance

    def test_normal_success_is_counted_only_after_a_complete_valid_tls_response(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = self.acceptance(Path(temporary))
            acceptance.load_started = 100
            raw = ("\n".join(FRAGMENTS) + "\ndata: [DONE]\n").encode()
            client = Mock()
            client.read.return_value = (200, raw)
            with patch.object(acceptance, "open_tls", return_value=client), \
                 patch("scripts.validate_service_soak.time.monotonic", side_effect=[102, 104]):
                acceptance.normal()
                acceptance.normal()
            self.assertEqual(acceptance.counters["normal_completed"], 2)
            self.assertEqual(acceptance.counters["normal_failed"], 0)
            self.assertEqual(acceptance.counters["first_normal_elapsed_s"], 2)
            self.assertEqual(acceptance.counters["last_normal_elapsed_s"], 4)
            self.assertEqual(acceptance.counters["max_normal_gap_s"], 2)
            self.assertEqual(acceptance.epoch_outcomes, Counter(completed=2))
            self.assertEqual(client.close.call_count, 2)

    def test_partial_or_failed_normal_response_is_a_failure_and_is_closed(self):
        for response in ((200, FRAGMENTS[0].encode()), (503, b"unavailable"), (200, b"data: [DONE]\n")):
            with self.subTest(response=response), tempfile.TemporaryDirectory() as temporary:
                acceptance = self.acceptance(Path(temporary))
                acceptance.load_started = 1
                client = Mock()
                client.read.return_value = response
                with patch.object(acceptance, "open_tls", return_value=client):
                    with self.assertRaises(AssertionError):
                        acceptance.normal()
                self.assertEqual(acceptance.counters["normal_completed"], 0)
                self.assertEqual(acceptance.counters["normal_failed"], 1)
                client.close.assert_called_once()
                self.assertFalse(acceptance.clients)

    def test_valid_response_after_excessive_gap_is_retained_then_fails_cadence(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = self.acceptance(Path(temporary))
            acceptance.load_started = 100
            client = Mock()
            client.read.return_value = (200, ("\n".join(FRAGMENTS) + "\ndata: [DONE]\n").encode())
            with patch.object(acceptance, "open_tls", return_value=client), \
                 patch("scripts.validate_service_soak.time.monotonic", return_value=131):
                with self.assertRaises(AssertionError):
                    acceptance.normal()
            self.assertEqual(acceptance.counters["normal_completed"], 1)
            self.assertEqual(acceptance.counters["normal_failed"], 0)
            self.assertEqual(acceptance.report["normal_cadence_failure"], {"elapsed_s": 31, "gap_s": 31})
            client.close.assert_called_once()

    def test_fixture_history_exhaustion_prevents_another_request(self):
        from threading import Lock
        upstream = Mock(lock=Lock(), records=[{}] * MAX_FIXTURE_REQUESTS, header_records=[])
        with self.assertRaises(ValueError):
            SoakAcceptance.fixture_size(upstream)

    def test_unplanned_process_restart_rejects_resource_sample(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = self.acceptance(Path(temporary))
            acceptance.load_started = 10
            acceptance.compose_ids = {role: role + "-id" for role in ("gateway", "proxy", "prometheus", "grafana")}
            infos = [{"Id": container, "State": {"Pid": 100 + index, "StartedAt": "second-start",
                "Running": True, "OOMKilled": False}} for index, container in enumerate(acceptance.compose_ids.values())]
            acceptance.identities["gateway"] = (100, "first-start", 1000)
            state = {"admission": {"active": 0, "queued": 0, "live_tickets": 0, "tenants": {}}}
            with patch.object(acceptance, "status", return_value=state), \
                 patch.object(acceptance, "docker", return_value=subprocess.CompletedProcess([], 0, json.dumps(infos).encode(), b"")), \
                 patch("scripts.validate_service_soak.process_start_ticks", return_value=1000):
                with self.assertRaises(ValueError):
                    acceptance.capture_resource()
            self.assertEqual(acceptance.samples.samples, [])
            self.assertFalse((Path(temporary) / "resource-samples.jsonl").exists())

    def test_resource_excess_is_retained_then_fails_immediately(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            acceptance = self.acceptance(root)
            acceptance.load_started = 100
            acceptance.compose_ids = {role: role + "-id" for role in ("gateway", "proxy", "prometheus", "grafana")}
            infos = [{"Id": container, "State": {"Pid": 100 + index, "StartedAt": "first-start",
                "Running": True, "OOMKilled": False}} for index, container in enumerate(acceptance.compose_ids.values())]
            state = {"admission": {"active": 0, "queued": 0, "live_tickets": 0, "tenants": {}}}
            with patch.object(acceptance, "status", return_value=state), \
                 patch.object(acceptance, "docker", return_value=subprocess.CompletedProcess([], 0, json.dumps(infos).encode(), b"")), \
                 patch("scripts.validate_service_soak.process_start_ticks", return_value=1000), \
                 patch("scripts.validate_service_soak.cgroup_observation", return_value={"memory_bytes": 100, "pids": 1}), \
                 patch("scripts.validate_service_soak.gateway_observation", return_value={"rss_bytes": 600 * 1024 * 1024,
                     "fd_count": 5, "thread_count": 1, "uptime_s": 10.0}), \
                 patch("scripts.validate_service_soak.disk_observation", return_value={"gateway_audit_bytes": 1,
                     "gateway_log_bytes": 1, "prometheus_bytes": 1, "grafana_bytes": 1}), \
                 patch("scripts.validate_service_soak.time.monotonic", return_value=101):
                with self.assertRaises(AssertionError):
                    acceptance.capture_resource()
            self.assertEqual(len(acceptance.samples.samples), 1)
            self.assertEqual(json.loads((root / "resource-samples.jsonl").read_text())["gateway"]["rss_bytes"], 600 * 1024 * 1024)
            self.assertFalse(acceptance.report["live_resource_budget_failure"]["checks"]["gateway_absolute_resources_within_budget"])

    def test_partial_failure_stops_the_load_clock_before_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = self.acceptance(Path(temporary), "two-hour")
            acceptance.load_started = 100
            with patch("scripts.validate_service_soak.time.monotonic", return_value=140):
                acceptance.record_partial_load()
            self.assertEqual(acceptance.report["load_measured_elapsed_s"], 40)
            self.assertTrue(acceptance.report["load_interrupted"])
            self.assertFalse(acceptance.report["partial_resource_analysis"]["two_hour_soak_completed"])
            with patch("scripts.validate_service_soak.time.monotonic", return_value=900):
                acceptance.record_partial_load()
            self.assertEqual(acceptance.report["load_measured_elapsed_s"], 40)

    def test_delayed_sample_is_retained_before_cadence_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            acceptance = self.acceptance(root)
            acceptance.load_started = 100
            acceptance.compose_ids = {role: role + "-id" for role in ("gateway", "proxy", "prometheus", "grafana")}
            infos = [{"Id": container, "State": {"Pid": 100 + index, "StartedAt": "first-start",
                "Running": True, "OOMKilled": False}} for index, container in enumerate(acceptance.compose_ids.values())]
            state = {"admission": {"active": 0, "queued": 0, "live_tickets": 0, "tenants": {}}}
            with patch.object(acceptance, "status", return_value=state), \
                 patch.object(acceptance, "docker", return_value=subprocess.CompletedProcess([], 0, json.dumps(infos).encode(), b"")), \
                 patch("scripts.validate_service_soak.process_start_ticks", return_value=1000), \
                 patch("scripts.validate_service_soak.cgroup_observation", return_value={"memory_bytes": 100, "pids": 1}), \
                 patch("scripts.validate_service_soak.gateway_observation", return_value={"rss_bytes": 1024 * 1024,
                     "fd_count": 5, "thread_count": 1, "uptime_s": 10.0}), \
                 patch("scripts.validate_service_soak.disk_observation", return_value={"gateway_audit_bytes": 1,
                     "gateway_log_bytes": 1, "prometheus_bytes": 1, "grafana_bytes": 1}), \
                 patch("scripts.validate_service_soak.time.monotonic", return_value=131):
                with self.assertRaises(AssertionError):
                    acceptance.capture_resource()
            self.assertEqual(len(acceptance.samples.samples), 1)
            self.assertEqual(json.loads((root / "resource-samples.jsonl").read_text())["elapsed_s"], 31)
            self.assertEqual(acceptance.report["resource_cadence_failure"], {"elapsed_s": 31, "gap_s": 31})

    def test_public_cli_has_fixed_durations_and_no_shortened_two_hour_override(self):
        self.assertEqual(PROFILES["two-hour"]["duration_s"], 7200)
        self.assertEqual(PROFILES["rehearsal"]["duration_s"], 180)
        with patch("sys.stderr"):
            with self.assertRaises(SystemExit) as raised:
                main(["--output-dir", "unused", "--mode", "two-hour", "--duration-s", "2"])
        self.assertEqual(raised.exception.code, 2)

    def test_simulated_scheduler_counts_fault_and_restart_time_without_catchup_burst(self):
        # This injected clock tests scheduling only and deliberately fails final
        # qualification. It cannot create real-duration acceptance evidence.
        class Clock:
            value = 100.0
            def monotonic(self):
                return self.value
            def sleep(self, seconds):
                self.value += seconds
        with tempfile.TemporaryDirectory() as temporary:
            acceptance = self.acceptance(Path(temporary))
            acceptance.plan = {"duration_s": 90, "fault_interval_s": 10, "restart_interval_s": 30}
            clock, normals = Clock(), []
            def normal():
                normals.append(clock.value)
                clock.value += .02
            def fault():
                clock.value += 2
            def restart():
                clock.value += 5
            def capture():
                clock.value += .01
            with patch("scripts.validate_service_soak.time.monotonic", side_effect=clock.monotonic), \
                 patch("scripts.validate_service_soak.time.sleep", side_effect=clock.sleep), \
                 patch.object(acceptance, "normal", side_effect=normal), \
                 patch.object(acceptance, "fault_cycle", side_effect=fault), \
                 patch.object(acceptance, "restart_epoch", side_effect=restart), \
                 patch.object(acceptance, "capture_resource", side_effect=capture), \
                 patch("scripts.validate_service_soak.evaluate_soak", return_value={"passed": False}) as analyze:
                with self.assertRaises(AssertionError):
                    acceptance.sustained()
            self.assertGreaterEqual(analyze.call_args.kwargs["duration_s"], 90)
            self.assertLess(analyze.call_args.kwargs["duration_s"], 91)
            self.assertTrue(all(b - a >= 1 - 1e-9 for a, b in zip(normals, normals[1:])))
            self.assertTrue(any(b - a >= 5 for a, b in zip(normals, normals[1:])))
            self.assertFalse(acceptance.report["two_hour_soak_completed"])


class SoakArtifactBoundaryTests(unittest.TestCase):
    def artifacts(self, root):
        (root / SUMMARY).write_text(json.dumps({"passed": False, "safe_to_upload": True,
            "privacy": {"scan_complete": True, "secrets_included": False}}))
        (root / "resource-samples.jsonl").write_text('{"test_only":true}\n')
        seal_artifacts(root)

    def test_resource_mutation_and_unsafe_entry_block_independent_upload(self):
        for mutation in ("modify", "add", "symlink"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                self.artifacts(root)
                self.assertTrue(verify_artifacts(root))
                if mutation == "modify":
                    (root / "resource-samples.jsonl").write_text("changed")
                elif mutation == "add":
                    (root / "unscanned.json").write_text("{}")
                else:
                    (root / "private").symlink_to(root / SUMMARY)
                with self.assertRaises(ValueError):
                    verify_artifacts(root)

    def test_finish_revokes_two_hour_claim_on_later_replay_cleanup_or_privacy_failure(self):
        for failure in ("replay", "cleanup", "privacy"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                acceptance = SoakAcceptance(root, "unused-test-image", "two-hour")
                acceptance.report.update(soak={"passed": True, "two_hour_soak_completed": True},
                    two_hour_soak_completed=True, multi_hour_soak_performed=True, load_protocol_complete=True,
                    container_execution_verified=True, tls_execution_verified=True,
                    prometheus_execution_verified=True, grafana_execution_verified=True)
                if failure == "privacy":
                    secret = secrets.token_urlsafe(48)
                    acceptance.canaries.append(secret)
                    (root / "leak.txt").write_text(secret)
                else:
                    acceptance.report["checks"].append({"name": failure, "passed": False})
                acceptance.private.cleanup()
                self.assertEqual(acceptance.finish(), 1)
                self.assertTrue(verify_artifacts(root))
                report = json.loads((root / SUMMARY).read_text())
                self.assertFalse(report["two_hour_soak_completed"])
                self.assertFalse(report["multi_hour_soak_performed"])
                self.assertFalse(report["passed"])

    def test_a_timer_alone_cannot_qualify_an_unexecuted_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            acceptance = SoakAcceptance(root, "unused-test-image", "two-hour")
            acceptance.report["soak"] = {"passed": True, "two_hour_soak_completed": True}
            acceptance.private.cleanup()
            self.assertEqual(acceptance.finish(), 1)
            self.assertFalse(acceptance.report["two_hour_soak_completed"])
            self.assertTrue(verify_artifacts(root))

    def test_failed_exercise_still_cleans_up_owned_resources_and_finishes(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "new-artifact"
            acceptance = Mock(stage="measured-two-hour-load", report={"checks": []})
            acceptance.exercise.side_effect = PermissionError("host /proc not readable")
            acceptance.finish.return_value = 1
            with patch("scripts.validate_service_soak.SoakAcceptance", return_value=acceptance):
                self.assertEqual(main(["--output-dir", str(output), "--mode", "two-hour"]), 1)
            acceptance.cleanup.assert_called_once()
            acceptance.finish.assert_called_once()
            self.assertEqual(acceptance.report["failure"], {"stage": "measured-two-hour-load", "type": "PermissionError"})
            self.assertNotIn("/proc", json.dumps(acceptance.report))


if __name__ == "__main__":
    unittest.main()
