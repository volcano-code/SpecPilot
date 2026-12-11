#!/usr/bin/env python3
"""Measure sustained verified-TLS load on the real Linux service stack.

The rehearsal exercises the same collector and failure/restart machinery for 180
seconds. Only the fixed two-hour profile can qualify a measured 7,200-second
load phase. Image builds, the initial alert check and final audits are outside
that clock. No Docker, missing observations or early exit is a failed run.
"""
from __future__ import annotations

from collections import Counter
import argparse
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import sys
import time
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from specpilot.io import write_json
from specpilot.service_soak import (MAX_NORMAL_GAP_S, MAX_SAMPLE_GAP_S, BoundedSamples,
                                    absolute_budget_checks, evaluate_soak)
from validate_service import FRAGMENTS, PRIVATE_ERROR, now, wait_for
from validate_service_deployment import (CommandFailure, LOG_BACKUPS, LOG_MAX_BYTES,
    PORT, TENANT, UPLOAD_MANIFEST, check, digest, file_record, parse_metrics,
    protect_artifacts, sample, seal_artifacts)
from validate_service_stack import (DATASOURCE_UID, GRAFANA_PORT, HTTPS_PORT, JOB,
    PROMETHEUS_PORT, StackAcceptance, grafana_value, vector_value)
from validate_tenancy import tenant_upstream

SUMMARY = "service_soak_validation.json"
ROLES = ("gateway", "proxy", "prometheus", "grafana")
PROFILES = {
    "rehearsal": {"duration_s": 180, "fault_interval_s": 30, "restart_interval_s": 60},
    "two-hour": {"duration_s": 7200, "fault_interval_s": 300, "restart_interval_s": 1800},
}
SAMPLE_INTERVAL_S = 15
NORMAL_INTERVAL_S = 1
MAX_FIXTURE_REQUESTS = 10000
MAX_ARTIFACT_BYTES = 128 * 1024 * 1024
MAX_ARTIFACT_FILES = 160
MAX_WIRE_RECORDS = 128


def verify_artifacts(directory):
    """An independent upload invocation checks this summary and every file hash."""
    directory = Path(directory).resolve()
    manifest = json.loads((directory / UPLOAD_MANIFEST).read_text())
    report = json.loads((directory / SUMMARY).read_text())
    if (set(manifest) != {"schema_version", "files"} or manifest.get("schema_version") != 1
            or report.get("safe_to_upload") is not True
            or report.get("privacy", {}).get("scan_complete") is not True
            or report.get("privacy", {}).get("secrets_included") is not False):
        raise ValueError("Artifact privacy scan was not completed")
    paths = list(directory.rglob("*"))
    if any(path.is_symlink() or not (path.is_file() or path.is_dir()) for path in paths):
        raise ValueError("Artifact contains an unsupported filesystem entry")
    actual = [file_record(path, directory) for path in sorted(paths)
              if path.is_file() and path != directory / UPLOAD_MANIFEST]
    if (actual != manifest.get("files") or len(actual) > MAX_ARTIFACT_FILES
            or sum(row["bytes"] for row in actual) > MAX_ARTIFACT_BYTES):
        raise ValueError("Artifact changed or exceeded its evidence budget")
    return True


def process_start_ticks(pid, *, proc_root=Path("/proc")):
    """Read field 22 correctly even when a Linux comm contains spaces or ')'."""
    if type(pid) is not int or pid < 1:
        raise ValueError("Expected a live positive process identifier")
    raw = (Path(proc_root) / str(pid) / "stat").read_text()
    fields = raw.rsplit(")", 1)[1].split()
    value = int(fields[19])
    if value <= 0:
        raise ValueError("Invalid process start observation")
    return value


def cgroup_observation(pid, *, proc_root=Path("/proc"), cgroup_root=Path("/sys/fs/cgroup")):
    """Read v2 charged memory and task counts, without spawning a probe task.

    memory.current includes charged anonymous memory, page cache, kernel/socket
    memory and descendants. pids.current counts tasks (including threads); it
    is deliberately not labelled a Unix-process count or a gateway RSS value.
    """
    entries = (Path(proc_root) / str(pid) / "cgroup").read_text().splitlines()
    unified = [line.split(":", 2)[2] for line in entries if line.startswith("0::")]
    if len(unified) != 1 or not unified[0].startswith("/"):
        raise ValueError("A readable cgroup-v2 observation is required")
    root = Path(cgroup_root).resolve(strict=True)
    relative = Path(unified[0].lstrip("/"))
    if ".." in relative.parts:
        raise ValueError("Cgroup observation escaped the mounted hierarchy")
    directory = (root / relative).resolve(strict=True)
    if not directory.is_relative_to(root):
        raise ValueError("Cgroup observation escaped the mounted hierarchy")
    result = {"memory_bytes": int((directory / "memory.current").read_text()),
              "pids": int((directory / "pids.current").read_text())}
    if any(type(value) is not int or value < 0 for value in result.values()):
        raise ValueError("Invalid cgroup observation")
    return result


def gateway_observation(pid, *, proc_root=Path("/proc")):
    root = Path(proc_root)
    fields = dict(line.split(":", 1) for line in (root / str(pid) / "status").read_text().splitlines()
                  if ":" in line)
    rss = fields["VmRSS"].split()
    if len(rss) != 2 or rss[1] != "kB":
        raise ValueError("Expected Linux resident-set kilobytes")
    start = process_start_ticks(pid, proc_root=root)
    uptime = float((root / "uptime").read_text().split()[0]) - start / os.sysconf("SC_CLK_TCK")
    result = {"rss_bytes": int(rss[0]) * 1024,
              "fd_count": len(list((root / str(pid) / "fd").iterdir())),
              "thread_count": int(fields["Threads"]), "uptime_s": uptime}
    if (not math.isfinite(uptime) or uptime < 0 or result["rss_bytes"] <= 0
            or result["thread_count"] < 1):
        raise ValueError("Invalid live gateway process observation")
    if process_start_ticks(pid, proc_root=root) != start:
        raise ValueError("Gateway process changed during observation")
    return result


def _disk_observation_once(stack):
    """Logical regular-file bytes, separating append-only audit from rotation.

    This measures the owned bind-mounted state only: image layers, Docker logs,
    host free space and allocated filesystem blocks are separate scopes.
    """
    result = {"gateway_audit_bytes": 0, "gateway_log_bytes": 0,
              "prometheus_bytes": 0, "grafana_bytes": 0}
    for role in ("gateway", "prometheus", "grafana"):
        root = Path(stack) / "state" / role
        if not root.is_dir() or root.is_symlink():
            raise ValueError("Owned persistent-state directory is missing or unsafe")
        def fail(error):
            raise error
        for directory, directories, files in os.walk(root, followlinks=False, onerror=fail):
            for name in directories + files:
                path = Path(directory) / name
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode) or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
                    raise ValueError("Unsupported entry in owned persistent state")
                if not stat.S_ISREG(info.st_mode):
                    continue
                if role == "gateway":
                    operational = "operational" in path.relative_to(root).parts
                    if operational and (not re.fullmatch(r"events\.jsonl(?:\.[12])?", path.name)
                                        or info.st_size > LOG_MAX_BYTES):
                        raise ValueError("Operational log exceeded the declared rotation budget")
                    key = "gateway_log_bytes" if operational else "gateway_audit_bytes"
                else:
                    key = role + "_bytes"
                result[key] += info.st_size
    return result


def disk_observation(stack):
    """Retry a whole live-state scan only when a rotation races the walker."""
    for attempt in range(3):
        try:
            return _disk_observation_once(stack)
        except FileNotFoundError:
            if attempt == 2:
                raise
    raise AssertionError("unreachable")


class SoakAcceptance(StackAcceptance):
    def __init__(self, output, image, mode="rehearsal"):
        if mode not in PROFILES:
            raise ValueError("Unknown fixed soak profile")
        super().__init__(output, image, cycles=1)
        self.mode, self.plan = mode, dict(PROFILES[mode])
        self.samples = BoundedSamples()
        self.epoch = 0
        self.epoch_outcomes = Counter()
        self.epoch_runs = []
        self.identities = {}
        self.load_started = None
        self.previous_normal = None
        self.previous_resource_elapsed = None
        self.counters = {"normal_completed": 0, "normal_failed": 0, "fault_cycles": 0,
            "restarts": 0, "first_normal_elapsed_s": None, "last_normal_elapsed_s": None,
            "max_normal_gap_s": 0.0}
        self.report.update(validator="linux-service-measured-soak-cpu-acceptance",
            source="sustained_synthetic_http_and_actual_linux_compose", mode=mode,
            two_hour_soak_completed=False, multi_hour_soak_performed=False,
            load_protocol_complete=False,
            plan={**self.plan, "normal_interval_s": NORMAL_INTERVAL_S,
                "resource_interval_s": SAMPLE_INTERVAL_S, "max_fixture_requests": MAX_FIXTURE_REQUESTS,
                "max_artifact_bytes": MAX_ARTIFACT_BYTES, "max_artifact_files": MAX_ARTIFACT_FILES},
            resource_scope={"gateway": "PID 1 process RSS, descriptors and threads at quiescence",
                "containers_memory": "cgroup-v2 memory.current including page cache, kernel and descendants",
                "containers_pids": "cgroup-v2 pids.current tasks including threads, sampled without exec",
                "disk": "logical regular-file bytes in owned bind-mounted state; excludes images and Docker logs",
                "sample_clock": "time.monotonic elapsed within the measured load phase",
                "uptime_clock": "host /proc/uptime minus gateway /proc/PID/stat start ticks"})

    def wire_tls(self, *args, **kwargs):
        if len(self.report.get("wire", [])) >= MAX_WIRE_RECORDS:
            raise ValueError("Wire evidence budget exhausted")
        return super().wire_tls(*args, **kwargs)

    @staticmethod
    def last_fixture(upstream):
        with upstream.lock:
            return dict(upstream.records[-1]) if upstream.records else None

    @staticmethod
    def fixture_size(upstream):
        with upstream.lock:
            count = len(upstream.records)
            if count >= MAX_FIXTURE_REQUESTS or len(upstream.header_records) > MAX_FIXTURE_REQUESTS:
                raise ValueError("Fixture request history budget exhausted")
            return count

    def open_tls(self, *args, **kwargs):
        if hasattr(self, "upstream"):
            self.fixture_size(self.upstream)
        return super().open_tls(*args, **kwargs)

    def normal(self):
        client = None
        try:
            client = self.open_tls()
            status, raw = client.read()
            if (status != 200 or b"data: [DONE]" not in raw or b'"error"' in raw
                    or PRIVATE_ERROR.encode() in raw
                    or not all(fragment.encode() in raw for fragment in FRAGMENTS)):
                raise AssertionError("A normal verified-TLS generation failed")
            elapsed = time.monotonic() - self.load_started
            gap = elapsed if self.previous_normal is None else elapsed - self.previous_normal
            if self.previous_normal is not None:
                self.counters["max_normal_gap_s"] = max(self.counters["max_normal_gap_s"], elapsed - self.previous_normal)
            else:
                self.counters["first_normal_elapsed_s"] = elapsed
            self.previous_normal = elapsed
            self.counters["last_normal_elapsed_s"] = elapsed
            self.counters["normal_completed"] += 1
            self.epoch_outcomes["completed"] += 1
        except Exception:
            self.counters["normal_failed"] += 1
            raise
        finally:
            if client is not None:
                client.close()
            self.clients.clear()
        if gap > MAX_NORMAL_GAP_S:
            self.report["normal_cadence_failure"] = {"elapsed_s": elapsed, "gap_s": gap}
            self.require("normal_completion_cadence_within_budget", False)

    def fault_cycle(self):
        cycle = self.counters["fault_cycles"]
        prefix = "soak_fault_" + str(cycle) + "_"
        self.wire_tls(self.open_tls("malformed"), prefix + "malformed_has_no_done", done=False, error=True)
        self.epoch_outcomes["protocol_error"] += 1
        self.status()
        client = self.open_tls("hold", timeout_ms=1000)
        self.require(prefix + "timeout_partial_arrived", FRAGMENTS[0].encode() in client.first_event())
        self.wire_tls(client, prefix + "deadline_has_no_done", done=False, error=True)
        self.epoch_outcomes["timeout"] += 1
        wait_for(lambda: self.last_fixture(self.upstream)["disconnected"], label="soak deadline socket closed")
        self.status()
        client = self.open_tls("hold")
        self.require(prefix + "disconnect_partial_arrived", FRAGMENTS[0].encode() in client.first_event())
        client.close()
        wait_for(lambda: self.last_fixture(self.upstream)["disconnected"], label="soak disconnect socket closed")
        self.epoch_outcomes["cancelled"] += 1
        state = self.status()
        self.require(prefix + "all_capacity_recovered", state["admission"]["live_tickets"] == 0
            and all(row["live_tickets"] == 0 for row in state["admission"]["tenants"].values()))
        self.wire_tls(self.open_tls(), prefix + "generation_recovers")
        self.epoch_outcomes["completed"] += 1
        self.status()
        self.clients.clear()
        self.counters["fault_cycles"] += 1

    def capture_resource(self):
        state = self.status()
        inspected = json.loads(self.docker("inspect", *(self.compose_ids[role] for role in ROLES)).stdout)
        if len(inspected) != len(ROLES):
            raise ValueError("Missing owned container identity")
        identities, containers, gateway = {}, {}, None
        for role, info in zip(ROLES, inspected):
            live = info["State"]
            if (info["Id"] != self.compose_ids[role] or live["Running"] is not True
                    or live.get("OOMKilled") is not False):
                raise ValueError("Owned container stopped or was replaced")
            pid = live["Pid"]
            identity = (pid, live["StartedAt"], process_start_ticks(pid))
            if role in self.identities and self.identities[role] != identity:
                raise ValueError("Unplanned container process restart")
            identities[role] = identity
            containers[role] = cgroup_observation(pid)
            if role == "gateway":
                gateway = gateway_observation(pid)
            if process_start_ticks(pid) != identity[2]:
                raise ValueError("Container process changed during sampling")
        self.identities = identities
        gate = state["admission"]
        if any(row.get("live_tickets") != 0 for row in gate["tenants"].values()):
            raise ValueError("Tenant capacity did not return to quiescence")
        gateway.update({key: gate[key] for key in ("active", "queued", "live_tickets")})
        observed = {"elapsed_s": time.monotonic() - self.load_started, "epoch": self.epoch,
            "normal_completed": self.counters["normal_completed"], "gateway": gateway,
            "containers": containers, "disk": disk_observation(self.stack)}
        self.samples.append(observed)
        with (self.output / "resource-samples.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(observed, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
        gap = observed["elapsed_s"] - (self.previous_resource_elapsed or 0)
        self.previous_resource_elapsed = observed["elapsed_s"]
        if gap > MAX_SAMPLE_GAP_S:
            self.report["resource_cadence_failure"] = {"elapsed_s": observed["elapsed_s"], "gap_s": gap}
            self.require("resource_sampling_cadence_within_budget", False)
        budgets = absolute_budget_checks(observed)
        if not all(budgets.values()):
            self.report["live_resource_budget_failure"] = {"elapsed_s": observed["elapsed_s"],
                "epoch": self.epoch, "checks": budgets}
            self.require("sampled_resource_budget_not_exceeded", False)
        print("soak progress " + json.dumps({"elapsed_s": round(observed["elapsed_s"], 3),
            "epoch": self.epoch, "normal_completed": self.counters["normal_completed"],
            "fault_cycles": self.counters["fault_cycles"], "restarts": self.counters["restarts"],
            "samples": len(self.samples.samples)}, sort_keys=True), flush=True)
        return observed

    def assert_live_metrics(self):
        status, raw, _ = self.get("/metrics", "admin")
        metrics = parse_metrics(raw)
        completed = self.epoch_outcomes["completed"]
        self.require("epoch_" + str(self.epoch) + "_live_metrics_reconcile", status == 200
            and sample(metrics, "requests_completed_total") == completed
            and sample(metrics, "tenant_requests_completed_total", tenant_id=TENANT) == completed
            and sample(metrics, "admission_live_tickets") == 0)
        return completed, raw

    def close_epoch(self):
        self.assert_live_metrics()
        run = next(path for path in self.run_directories() if path not in self.epoch_runs)
        self.stop(self.compose_ids["gateway"], "load-epoch-" + str(self.epoch))
        count = sum(self.epoch_outcomes.values())
        self.audit_run(run, "load-epoch-" + str(self.epoch), requests=count, attempts=count,
                       outcomes=dict(self.epoch_outcomes))
        self.epoch_runs.append(run)
        self.report.setdefault("load_epochs", []).append({"epoch": self.epoch,
            "requests": count, "attempts": count, "outcomes": dict(self.epoch_outcomes)})

    def restart_epoch(self):
        self.capture_resource()
        previous = self.identities["gateway"]
        self.close_epoch()
        self.docker("start", self.compose_ids["gateway"])
        self.ready(self.compose_ids["gateway"])
        info = self.inspect(self.compose_ids["gateway"])["State"]
        identity = (info["Pid"], info["StartedAt"], process_start_ticks(info["Pid"]))
        self.require("planned_restart_created_new_process_identity", identity != previous)
        self.identities.pop("gateway")
        self.epoch += 1
        self.counters["restarts"] += 1
        self.epoch_outcomes.clear()
        self.capture_resource()

    def sustained(self):
        self.stage_start("measured-" + self.mode + "-load")
        self.load_started = time.monotonic()
        next_normal = self.load_started
        next_sample = self.load_started + SAMPLE_INTERVAL_S
        next_fault = self.load_started + self.plan["fault_interval_s"]
        next_restart = self.load_started + self.plan["restart_interval_s"]
        deadline = self.load_started + self.plan["duration_s"]
        self.report["load_started_at_utc"] = now()
        self.capture_resource()
        while time.monotonic() < deadline:
            current = time.monotonic()
            if current >= next_fault and next_fault < deadline - 10:
                self.fault_cycle()
                next_fault += self.plan["fault_interval_s"]
            current = time.monotonic()
            if current >= next_restart and next_restart < deadline - 30:
                self.restart_epoch()
                next_restart += self.plan["restart_interval_s"]
                next_sample = time.monotonic() + SAMPLE_INTERVAL_S
            current = time.monotonic()
            if current >= next_sample:
                self.capture_resource()
                next_sample = time.monotonic() + SAMPLE_INTERVAL_S
            current = time.monotonic()
            if current >= next_normal and current < deadline:
                self.normal()
                # Do not burst after a fault or restart to backfill missed load.
                next_normal = max(next_normal + NORMAL_INTERVAL_S, current + NORMAL_INTERVAL_S)
            remaining = min(next_normal, next_sample, deadline) - time.monotonic()
            if remaining > 0:
                time.sleep(min(remaining, .25))
        self.capture_resource()
        duration = time.monotonic() - self.load_started
        self.report["load_finished_at_utc"] = now()
        self.report["load_counters"] = dict(self.counters)
        self.report["load_measured_elapsed_s"] = duration
        analysis = evaluate_soak(self.samples.samples, profile=self.mode, duration_s=duration,
                                 counters=self.counters)
        self.report["soak"] = analysis
        write_json(self.output / "resource-analysis.json", analysis)
        self.require("measured_load_and_resource_envelope_passed", analysis.get("passed") is True)
        self.report["two_hour_soak_completed"] = analysis.get("two_hour_soak_completed") is True
        self.report["multi_hour_soak_performed"] = self.report["two_hour_soak_completed"]

    def record_partial_load(self):
        """Stop the measured clock before teardown when the load exits early."""
        if self.load_started is None or "load_measured_elapsed_s" in self.report:
            return
        duration = time.monotonic() - self.load_started
        self.report["load_measured_elapsed_s"] = duration
        self.report["load_finished_at_utc"] = now()
        self.report["load_interrupted"] = True
        self.report["load_counters"] = dict(self.counters)
        analysis = evaluate_soak(self.samples.samples, profile=self.mode, duration_s=duration,
                                 counters=self.counters)
        self.report["partial_resource_analysis"] = analysis
        write_json(self.output / "partial-resource-analysis.json", analysis)

    def final_monitoring(self):
        self.stage_start("final-live-monitoring-and-load-capture-reconciliation")
        completed, raw = self.assert_live_metrics()
        query = 'specpilot_service_requests_completed_total{job="' + JOB + '"}'
        path = "/api/v1/query?" + urlencode({"query": query})
        result = self.poll_api(PROMETHEUS_PORT, path,
            lambda value: vector_value(value, labels={"job": JOB}) == completed, timeout=20)
        code, backend = self.json_api(GRAFANA_PORT, "/api/ds/query", auth=self.grafana_auth,
            method="POST", body={"queries": [{"refId": "A", "datasource": {"uid": DATASOURCE_UID,
                "type": "prometheus"}, "expr": query, "instant": True, "range": False,
                "format": "time_series", "intervalMs": 5000, "maxDataPoints": 1}],
                "from": "now-5m", "to": "now"})
        value = grafana_value(backend) if code == 200 else None
        self.require("final_prometheus_and_grafana_match_current_epoch", code == 200 and value == completed)
        (self.output / "final-metrics.prom").write_bytes(raw)
        write_json(self.output / "final-monitoring.json", {"epoch": self.epoch,
            "expected_completed": completed, "prometheus": result,
            "grafana": {"endpoint": "/api/ds/query", "status": code, "numeric_sample": value}})
        self.close_epoch()
        records = self.upstream.snapshot()  # One bounded final copy, not a copy per request.
        headers = self.upstream.header_records
        total_attempts = 6 + sum(row["attempts"] for row in self.report["load_epochs"])
        self.require("every_upstream_attempt_has_one_finished_valid_fixture", len(records) == total_attempts
            and all(row["valid"] and row["finished"] and not row.get("fixture_wait_expired")
                    and not row.get("handler_exception") for row in records))
        self.require("all_credentials_and_tenant_selectors_stayed_private", len(headers) == len(records)
            and all(not any(row.values()) for row in headers))
        self.report["upstream"] = {"attempts": len(records), "finished": sum(row["finished"] for row in records),
            "modes": dict(Counter(row["mode"] for row in records)),
            "disconnected": sum(row["disconnected"] for row in records),
            "header_checks": len(headers), "header_leaks": sum(any(row.values()) for row in headers),
            "bounded_history_capacity": MAX_FIXTURE_REQUESTS, "per_request_bodies_retained": False}
        self.require("all_load_capture_counts_reconcile", sum(row["requests"] for row in self.report["load_epochs"])
            == self.counters["normal_completed"] + self.counters["fault_cycles"] * 4)
        self.report["load_protocol_complete"] = True

    def exercise(self):
        self.source_and_build()
        self.report["source_context"]["artifact_name"] = os.environ.get("SPECPILOT_SOAK_ARTIFACT")
        for port in (PORT, HTTPS_PORT, PROMETHEUS_PORT, GRAFANA_PORT):
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", port))
        self.images_and_certificates()
        with tenant_upstream() as upstream:
            self.upstream = upstream
            self.prepare(upstream)
            write_json(self.output / "soak-source-context.json", {"files": [file_record(ROOT / relative, ROOT)
                for relative in ("scripts/validate_service_soak.py", "specpilot/service_soak.py",
                                 ".github/workflows/service-soak.yml")]})
            self.runtime()
            self.require("initial_readiness_has_no_backend_attempt", not upstream.snapshot())
            self.boundaries(upstream)
            self.protocol(upstream)
            self.monitoring()
            self.alert_and_restart(upstream)
            self.epoch_runs = self.run_directories()  # These two setup captures were already audited.
            self.clients.clear()
            self.docker("start", self.compose_ids["gateway"])
            self.ready(self.compose_ids["gateway"])
            self.sustained()
            self.final_monitoring()

    def finish(self):
        # Final qualification includes all protocol, replay, cleanup and privacy
        # checks. A completed timer cannot turn a failed acceptance into a pass.
        self.report["load_counters"] = dict(self.counters)
        protect_artifacts(self.report, self.output, self.canaries)
        files = [path for path in self.output.rglob("*") if path.is_file()]
        self.report["artifact_budget"] = {"files_before_summary": len(files),
            "bytes_before_summary": sum(path.stat().st_size for path in files),
            "max_files": MAX_ARTIFACT_FILES, "max_bytes": MAX_ARTIFACT_BYTES}
        check(self.report, "retained_evidence_within_budget", len(files) + 1 <= MAX_ARTIFACT_FILES
            and self.report["artifact_budget"]["bytes_before_summary"] + 1024 * 1024 <= MAX_ARTIFACT_BYTES)
        self.report["finished_at_utc"] = now()
        self.report["checks_run"] = len(self.report["checks"])
        self.report["checks_passed"] = sum(row["passed"] for row in self.report["checks"])
        self.report["passed"] = (bool(self.report["checks"]) and all(row["passed"] for row in self.report["checks"])
            and "failure" not in self.report and self.report.get("soak", {}).get("passed") is True
            and self.report.get("load_protocol_complete") is True
            and all(self.report.get(key) is True for key in ("container_execution_verified", "tls_execution_verified",
                "prometheus_execution_verified", "grafana_execution_verified")))
        qualified = (self.report["passed"] is True and self.mode == "two-hour"
            and self.report.get("soak", {}).get("two_hour_soak_completed") is True)
        self.report["two_hour_soak_completed"] = qualified
        self.report["multi_hour_soak_performed"] = qualified
        self.report["safe_to_upload"] = True
        write_json(self.output / SUMMARY, self.report)
        if any(secret.encode() in path.read_bytes() for path in self.output.rglob("*")
               if path.is_file() for secret in self.canaries):
            raise RuntimeError("Final artifact privacy check failed")
        seal_artifacts(self.output)
        verify_artifacts(self.output)
        print("service soak: " + ("passed" if self.report["passed"] else "failed"), flush=True)
        return 0 if self.report["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-dir", help="New directory for bounded sanitized evidence")
    action.add_argument("--verify-artifacts", help="Independently verify the completed scan and hashes")
    parser.add_argument("--mode", choices=tuple(PROFILES), default="rehearsal")
    parser.add_argument("--image", default="specpilot-service:dev11-soak-acceptance")
    args = parser.parse_args(argv)
    if args.verify_artifacts:
        try:
            verify_artifacts(args.verify_artifacts)
        except (OSError, ValueError, TypeError, KeyError):
            print("Artifact upload blocked: scan missing, incomplete, changed or over budget.", file=sys.stderr)
            return 1
        print("Sanitized soak artifact manifest verified.")
        return 0
    if re.fullmatch(r"[a-z0-9][a-z0-9._/-]*(?::[A-Za-z0-9][A-Za-z0-9._-]{0,127})?", args.image) is None:
        parser.error("--image must be a local Docker image tag")
    output = Path(args.output_dir).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except OSError:
        parser.error("output directory must be new and writable")
    acceptance = SoakAcceptance(output, args.image, args.mode)
    try:
        acceptance.exercise()
    except Exception as exc:
        acceptance.report["failure"] = {"stage": acceptance.stage, "type": type(exc).__name__}
        if isinstance(exc, CommandFailure):
            acceptance.report["failure"]["exit_code"] = exc.returncode
        try:
            acceptance.record_partial_load()
        except Exception as partial_error:
            acceptance.report["partial_analysis_failure"] = {"type": type(partial_error).__name__}
    finally:
        try:
            acceptance.cleanup()
        except Exception as exc:
            acceptance.report["cleanup_failure"] = {"type": type(exc).__name__}
            check(acceptance.report, "cleanup_completed", False)
    return acceptance.finish()


if __name__ == "__main__":
    raise SystemExit(main())
