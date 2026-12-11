#!/usr/bin/env python3
"""Compare two actual gateway configurations with one fixed private workload.

Five predeclared paired repetitions exercise fresh gateway processes through
verified TLS. A bounded synthetic upstream holds work until every offered
arrival is observed. This makes admission policy effects observable without
treating fixture delays as inference performance or answer-quality evidence.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import re
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from specpilot.io import write_json
from specpilot.observability import replay_observations
from validate_application import (ApplicationAcceptance, INPUT_CANARY, TENANTS,
    application_upstream, fixture_request)
from validate_service import MODEL, now, wait_for
from validate_service_deployment import (CommandFailure, PORT, UPLOAD_MANIFEST,
    check, digest, file_record, protect_artifacts, seal_artifacts)
from validate_service_stack import GRAFANA_PORT, HTTPS_PORT, PROMETHEUS_PORT


SUMMARY = "application_comparison_validation.json"
MAX_ARTIFACT_BYTES = 48 * 1024 * 1024
MAX_ARTIFACT_FILES = 320
PAIRS = 5
OFFERED_PER_RUN = 8
TOTAL_OFFERED = PAIRS * 2 * OFFERED_PER_RUN
TOTAL_BACKEND = PAIRS * (4 + 8)


def verify_artifacts(directory):
    """An independent invocation checks the completed scan, budget and seal."""
    directory = Path(directory).resolve()
    report = json.loads((directory / SUMMARY).read_text())
    manifest = json.loads((directory / UPLOAD_MANIFEST).read_text())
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


def fixture_plan():
    """One detached private plan is reused without arm-dependent messages."""
    return {"schema_version": 1, "model": MODEL, "max_concurrency": OFFERED_PER_RUN,
            "requests": [fixture_request("paired-configurations", index, TENANTS[index % 2])
                         for index in range(OFFERED_PER_RUN)]}


def fixture_protocol():
    from specpilot.application_comparison import DEFAULT_GATE
    arms = {}
    for arm, queued in (("baseline", 1), ("candidate", 3)):
        arms[arm] = {"max_active_requests": 2, "max_queued_requests": 2 * queued,
            "tenants": [{"tenant_id": tenant, "max_active_requests": 1,
                "max_queued_requests": queued, "requests_per_minute": 6000,
                "burst": 100} for tenant in TENANTS]}
    return {"schema_version": 1, "pairs": PAIRS, "seed": 13,
            "arms": arms, "gate": copy.deepcopy(DEFAULT_GATE)}


def apply_fixture_policy(value, policy):
    """Private configuration construction, never a retained model/endpoint hash."""
    value = copy.deepcopy(value)
    for name in ("max_active_requests", "max_queued_requests"):
        value[name] = policy[name]
    for tenant, expected in zip(value["access"]["tenants"], policy["tenants"], strict=True):
        if tenant["tenant_id"] != expected["tenant_id"]:
            raise ValueError("Fixture tenant order differs from the public protocol")
        tenant.update(expected)
    return value


class ApplicationComparisonAcceptance(ApplicationAcceptance):
    def __init__(self, output, image):
        super().__init__(output, image)
        self.protocol_value = fixture_protocol()
        self.plan_value = fixture_plan()
        self.overrides, self.config_paths, self.config_values = {}, {}, {}
        self.active_arm = "baseline"
        self.first_slot = True
        self.barrier_task = None
        self.gateway_ids = set()
        self.gateway_container_ids = set()
        self.current_gateway_run_id = None
        self.comparison_directory = self.output / "comparison"
        self.report.update(validator="linux-application-comparison-cpu-acceptance",
            source="paired_application_runs_and_actual_tls_gateway_configurations",
            comparison_execution_verified=False, comparison_protocol_complete=False,
            regression_gate_verified=False, paired_application_runs=0,
            evidence_budget={"max_files": MAX_ARTIFACT_FILES, "max_bytes": MAX_ARTIFACT_BYTES,
                             "planned_pairs": PAIRS, "offered_requests": TOTAL_OFFERED,
                             "backend_requests": TOTAL_BACKEND})
        for request in self.plan_value["requests"]:
            self.canaries.extend(message["content"] for message in request["messages"])

    def compose(self, *arguments, **kwargs):
        if not self.overrides:
            return super().compose(*arguments, **kwargs)
        return self.docker("compose", "--project-name", self.project, "--file",
            str(self.stack / "compose.json"), "--file", str(self.overrides[self.active_arm]),
            *arguments, **kwargs)

    def prepare(self, upstream):
        super().prepare(upstream)
        original = json.loads((self.stack / "service.json").read_text())
        self.base_compose_bytes = (self.stack / "compose.json").read_bytes()
        self.base_config_bytes = (self.stack / "service.json").read_bytes()
        for arm, policy in self.protocol_value["arms"].items():
            value = apply_fixture_policy(original, policy)
            self.config_values[arm] = value
            config_path = self.config_dir / (arm + ".json")
            self.private_file(config_path, json.dumps(value, allow_nan=False).encode())
            config_path.chmod(0o400)
            if os.getuid() == 0:
                os.chown(config_path, self.uid, self.gid)
            self.config_paths[arm] = config_path
            override = self.private_root / (arm + "-compose.json")
            self.private_file(override, json.dumps({"services": {"gateway": {"volumes": [
                {"type": "bind", "source": str(config_path), "target": "/config/service.json",
                 "read_only": True, "bind": {"create_host_path": False}}]}}}).encode())
            override.chmod(0o400)
            self.overrides[arm] = override
        self.require("both_immutable_arm_configs_prepared_before_traffic", all(
            json.loads(path.read_text()) == self.config_values[arm]
            for arm, path in self.config_paths.items()))

    def connections(self):
        return {arm: {"base_url": f"https://127.0.0.1:{HTTPS_PORT}",
            "admin_base_url": f"http://127.0.0.1:{PORT}",
            "credentials": {TENANTS[0]: self.keys["tenant"], TENANTS[1]: self.keys["secondary"]},
            "admin_token": self.keys["admin"], "ca_file": str(self.tls / "ca.crt")}
            for arm in self.protocol_value["arms"]}

    def activate_slot(self, slot):
        """Restart from a prewritten policy; never mutate a live config file."""
        self.active_arm = slot["arm"]
        if self.first_slot:
            self.first_slot = False
        else:
            self.compose("up", "--detach", "--no-build", "--pull", "never", "--no-deps",
                         "--force-recreate", "gateway", timeout=45)
            identifier = self.compose("ps", "--all", "--quiet", "gateway").stdout.decode().strip()
            self.require(slot["slot_id"] + "_fresh_owned_gateway_container",
                         bool(re.fullmatch(r"[0-9a-f]{64}", identifier)))
            self.compose_ids["gateway"] = identifier
            self.ready(identifier)
        info = self.inspect(self.compose_ids["gateway"])
        self.require(slot["slot_id"] + "_unique_gateway_container_identity",
                     info["Id"] not in self.gateway_container_ids)
        self.gateway_container_ids.add(info["Id"])
        mounts = [row for row in info["Mounts"] if row["Destination"] == "/config/service.json"]
        self.require(slot["slot_id"] + "_actual_immutable_arm_config_mount",
            len(mounts) == 1 and mounts[0]["Type"] == "bind" and mounts[0]["RW"] is False
            and Path(mounts[0]["Source"]) == self.config_paths[slot["arm"]])
        host = info["HostConfig"]
        self.require(slot["slot_id"] + "_actual_resolved_hardened_gateway",
            info["State"]["Running"] is True and info["State"]["Pid"] > 0
            and info["Image"] == self.image_id and info["Config"]["User"] == f"{self.uid}:{self.gid}"
            and host["ReadonlyRootfs"] is True and host["NetworkMode"] == "host"
            and "ALL" in host["CapDrop"]
            and any("no-new-privileges" in option for option in host["SecurityOpt"]))
        state = self.status()
        self.require(slot["slot_id"] + "_fresh_empty_gateway_lifetime",
            state["run_id"] not in self.gateway_ids
            and state["counters"]["requests_seen"] == state["counters"]["requests_completed"]
                == state["counters"]["requests_failed"] == 0)
        self.gateway_ids.add(state["run_id"])
        self.current_gateway_run_id = state["run_id"]
        self.report.setdefault("deployments", []).append({**slot,
            "gateway_run_id": state["run_id"], "container_id": info["Id"],
            "container_image_id": info["Image"],
            "pid": info["State"]["Pid"], "user": info["Config"]["User"],
            "config_mount_readonly": True,
            "numeric_policy": copy.deepcopy(self.protocol_value["arms"][slot["arm"]]),
            "model_endpoint_credentials_and_private_config_hash_retained": False})

    async def release_slot(self, slot, upstream):
        """Release only after all eight arrivals reach observed admission."""
        expected = 4 if slot["arm"] == "baseline" else 8
        deadline = asyncio.get_running_loop().time() + 8
        while asyncio.get_running_loop().time() < deadline:
            code, raw, _ = await asyncio.to_thread(self.get, "/status", "admin")
            state = json.loads(raw)
            gate, counters = state.get("admission", {}), state.get("counters", {})
            if (code == 200 and state.get("run_id") == self.current_gateway_run_id
                    and counters.get("requests_seen") == OFFERED_PER_RUN
                    and counters.get("requests_failed") == OFFERED_PER_RUN - expected
                    and gate.get("active") == 2 and gate.get("queued") == expected - 2):
                self.require(slot["slot_id"] + "_all_offered_arrivals_observed_before_release", True)
                self.report.setdefault("barriers", []).append({**slot,
                    "offered": OFFERED_PER_RUN, "active": 2, "queued": expected - 2,
                    "rejected": OFFERED_PER_RUN - expected,
                    "release_condition": "every_offered_request_reached_gateway_admission"})
                upstream.release_current()
                return
            await asyncio.sleep(.025)
        raise TimeoutError("Fixed paired workload did not reach its observed admission barrier")

    async def before_slot(self, slot, upstream):
        self.stage_start("paired-configuration-" + slot["slot_id"] + "-" + slot["arm"])
        await asyncio.to_thread(self.activate_slot, slot)
        upstream.configure(self.plan_value, ["hold"] * OFFERED_PER_RUN)
        self.barrier_task = asyncio.create_task(self.release_slot(slot, upstream))

    def current_run(self):
        matches = [path for path in self.run_directories()
                   if json.loads((path / "run.json").read_text())["run_id"] == self.current_gateway_run_id]
        self.require("one_owned_directory_for_current_gateway_lifetime", len(matches) == 1)
        return matches[0]

    def audit_gateway_logs(self, slot):
        """Inspect each process output before force-recreate removes its container."""
        logs = self.docker("logs", self.compose_ids["gateway"], required=False)
        self.require(slot["slot_id"] + "_gateway_output_retrieved_for_privacy_scan", logs.returncode == 0)
        leaked = any(secret.encode() in logs.stdout + logs.stderr for secret in self.canaries)
        self.require(slot["slot_id"] + "_gateway_output_has_no_private_canaries", not leaked)
        self.report.setdefault("gateway_output", []).append({"slot_id": slot["slot_id"],
            "stdout_bytes": len(logs.stdout), "stdout_sha256": digest(logs.stdout),
            "stderr_bytes": len(logs.stderr), "stderr_sha256": digest(logs.stderr),
            "canary_present": leaked})

    def finish_slot(self, slot, result, upstream):
        from specpilot.application import replay_application_run
        from specpilot.service import ServiceConfig
        expected = 4 if slot["arm"] == "baseline" else 8
        directory = self.comparison_directory / "runs" / slot["slot_id"]
        self.require(slot["slot_id"] + "_independent_application_replay_matches",
                     replay_application_run(directory) == result)
        self.require(slot["slot_id"] + "_all_offered_requests_retained",
            result.get("evidence_valid") is True and result.get("accounting_complete") is True
            and result.get("capture_complete") is True and result.get("offered") == OFFERED_PER_RUN
            and result.get("good_requests") == result.get("complete") == expected
            and result.get("slo_attainment_offered") == expected / OFFERED_PER_RUN)
        client = replay_observations(directory / "observations")
        client_rows = {row["request_id"]: row for row in client["requests"]}
        client_counts = Counter(row["outcome"] for row in client_rows.values())
        expected_client = {"completed": expected}
        if expected < OFFERED_PER_RUN:
            expected_client["http_error"] = OFFERED_PER_RUN - expected
        self.require(slot["slot_id"] + "_all_client_terminal_outcomes_match",
            client.get("capture_complete") is True and dict(client_counts) == expected_client
            and client["counts"]["requests_registered"] == client["counts"]["requests_finished"]
                == client["counts"]["attempts_started"] == OFFERED_PER_RUN)
        state = self.status()
        self.require(slot["slot_id"] + "_gateway_counts_and_capacity_reconcile",
            state["run_id"] == self.current_gateway_run_id
            and state["counters"]["requests_seen"] == OFFERED_PER_RUN
            and state["counters"]["requests_completed"] == expected
            and state["counters"]["requests_failed"] == OFFERED_PER_RUN - expected
            and state["counters"]["recording_failures"] == state["counters"]["cleanup_failures"] == 0
            and all(gate[key] == 0 for gate in (state["admission"], *state["admission"]["tenants"].values())
                    for key in ("active", "queued", "live_tickets")))
        if len(self.executions) == PAIRS * 2 - 1:
            self.monitoring(completed=expected)
        run = self.current_run()
        self.stop(self.compose_ids["gateway"], slot["slot_id"])
        self.audit_gateway_logs(slot)
        final = json.loads((run / "run.json").read_text())
        self.require(slot["slot_id"] + "_process_used_exact_prepared_private_configuration",
                     final["config"] == ServiceConfig.from_dict(self.config_values[slot["arm"]]).summary())
        service = replay_observations(run / "observations")
        rows = {row["request_id"]: row for row in service["requests"]}
        outcomes = Counter(row["outcome"] for row in rows.values())
        self.require(slot["slot_id"] + "_closed_gateway_outcomes_match_admission_policy",
            outcomes["completed"] == expected
            and outcomes["quota_rejected"] + outcomes["admission_rejected"] == OFFERED_PER_RUN - expected
            and sum(outcomes.values()) == OFFERED_PER_RUN)
        schedule = json.loads((directory / "plan.json").read_text())
        planned = {row["request_id"]: row for row in schedule["requests"]}
        deliveries = json.loads((directory / "delivery.json").read_text())["requests"]
        joined = set()
        backend_requests = set()
        for delivery in deliveries:
            request_id, gateway_id = delivery["request_id"], delivery["gateway_request_id"]
            self.require(slot["slot_id"] + "_" + request_id + "_unique_gateway_identity",
                gateway_id in rows and gateway_id not in joined)
            joined.add(gateway_id)
            row, client_row = rows[gateway_id], client_rows[request_id]
            self.require(slot["slot_id"] + "_" + request_id + "_authenticated_tenant_matches",
                         row["tenant_id"] == planned[request_id]["tenant_id"])
            if client_row["outcome"] == "completed":
                self.require(slot["slot_id"] + "_" + request_id + "_complete_backend_attempt",
                             row["outcome"] == "completed" and len(row["attempts"]) == 1)
                backend_requests.add(request_id)
            else:
                self.require(slot["slot_id"] + "_" + request_id + "_rejection_never_reaches_backend",
                    client_row["attempts"][-1]["http_status"] in (429, 503)
                    and row["outcome"] in ("quota_rejected", "admission_rejected")
                    and row["attempts"] == [])
        self.require(slot["slot_id"] + "_all_gateway_requests_join_the_offered_plan",
                     joined == set(rows) and len(joined) == OFFERED_PER_RUN)
        case_index = len(self.executions)
        wait_for(lambda: all(row["finished"] for row in upstream.snapshot()
                            if row["case_index"] == case_index), label="paired fixture handlers finished")
        records = [row for row in upstream.snapshot() if row["case_index"] == case_index]
        self.require(slot["slot_id"] + "_every_backend_attempt_matches_private_expected_payload",
            len(records) == len(backend_requests) == expected
            and {row["request_id"] for row in records} == backend_requests
            and all(row["valid"] and row["finished"] and not row["disconnected"]
                    and not row.get("fixture_wait_expired") and not row.get("handler_exception")
                    for row in records))
        self.audit_run(run, "gateway-" + slot["slot_id"], requests=OFFERED_PER_RUN,
                       attempts=expected, outcomes=dict(outcomes))
        self.executions.append({"slot": dict(slot), "result": result, "gateway_run_id": state["run_id"],
                                "gateway_ids": joined, "backend_requests": backend_requests})
        self.report.setdefault("applications", []).append({**slot,
            "plan": file_record(directory / "plan.json", self.output),
            "report": file_record(directory / "report.json", self.output),
            "delivery": file_record(directory / "delivery.json", self.output),
            "offered": OFFERED_PER_RUN, "complete": expected, "good_requests": expected,
            "client_outcomes": dict(client_counts), "gateway_outcomes": dict(outcomes),
            "backend_attempts": expected, "slo_attainment_offered": expected / OFFERED_PER_RUN,
            "gateway_run_id": state["run_id"], "private_payload_hashes_retained": False})

    async def after_slot(self, slot, result, upstream):
        try:
            if self.barrier_task is not None:
                await self.barrier_task
            if result is None:
                raise ValueError("Application comparison slot did not produce sealed evidence")
            await asyncio.to_thread(self.finish_slot, slot, result, upstream)
        finally:
            upstream.release_current()
            if self.barrier_task is not None and not self.barrier_task.done():
                self.barrier_task.cancel()
                try:
                    await self.barrier_task
                except asyncio.CancelledError:
                    pass
            self.barrier_task = None

    async def dispatch_comparison(self, upstream):
        from specpilot.application_experiment import run_application_experiment
        return await run_application_experiment(self.plan_value, self.protocol_value,
            connections=self.connections(), output_dir=self.comparison_directory,
            before_run=lambda slot: self.before_slot(slot, upstream),
            after_run=lambda slot, result: self.after_slot(slot, result, upstream))

    def diagnostic_gate_reevaluations(self, result):
        """Negative controls reuse observations; they are not new executions."""
        from specpilot.application_comparison import evaluate_application_comparison
        from specpilot.application_workload import public_plan
        observations = [{"slot_id": row["slot"]["slot_id"], "status": "finished",
            "report": row["result"], "runtime_id": row["gateway_run_id"],
            "controls_verified": True} for row in self.executions]
        plan = {"schema_version": 1, "schedule": public_plan(self.plan_value),
            "gate": self.protocol_value["gate"], "seed": self.protocol_value["seed"],
            "slots": [row["slot"] for row in self.executions]}
        reversed_plan = copy.deepcopy(plan)
        for slot in reversed_plan["slots"]:
            slot["arm"] = "candidate" if slot["arm"] == "baseline" else "baseline"
        reverse = evaluate_application_comparison(reversed_plan, observations)
        missing = evaluate_application_comparison(plan, observations[:-1])
        self.require("diagnostic_reversed_arms_detect_regression",
            reverse.get("decision") == "regression" and reverse.get("passed") is False)
        self.require("diagnostic_missing_planned_run_prevents_acceptance",
            missing.get("decision") == "inconclusive" and missing.get("passed") is False
            and missing.get("coverage_complete") is False)
        diagnostics = {"schema_version": 1, "operation": "comparison_diagnostic_reevaluation",
            "additional_runs_executed": 0, "predeclared_live_acceptance_claim": False,
            "source_experiment_report": file_record(self.comparison_directory / "report.json", self.output),
            "purpose": "functional_negative_controls_reusing_verified_observations_only",
            "original_decision": result["decision"], "reversed_arms": reverse,
            "missing_last_slot": missing}
        write_json(self.output / "comparison-diagnostics.json", diagnostics)
        self.report["diagnostic_reevaluations"] = {
            "reversed_arms_decision": reverse["decision"], "missing_slot_decision": missing["decision"],
            "additional_runs_executed": 0, "predeclared_live_acceptance_claim": False,
            "evidence": file_record(self.output / "comparison-diagnostics.json", self.output)}

    def reconcile_comparison(self, result, upstream):
        from specpilot.application_experiment import replay_application_experiment
        self.stage_start("independent-paired-replay-and-complete-offered-accounting")
        replayed = replay_application_experiment(self.comparison_directory)
        self.require("comparison_replay_recomputes_the_same_gate", replayed == result)
        self.require("predeclared_paired_configuration_gate_passes",
            result.get("decision") == "pass" and result.get("passed") is True
            and result.get("coverage_complete") is True and result.get("planned_pairs") == PAIRS)
        self.diagnostic_gate_reevaluations(result)
        self.require("all_ten_predeclared_slots_used_fresh_gateway_lifetimes",
            len(self.executions) == len(self.gateway_ids) == PAIRS * 2
            and len(self.run_directories()) == len(self.gateway_container_ids) == PAIRS * 2)
        self.require("all_eighty_offered_requests_and_sixty_successful_attempts_retained",
            sum(row["result"]["offered"] for row in self.executions) == TOTAL_OFFERED
            and sum(row["result"]["complete"] for row in self.executions) == TOTAL_BACKEND
            and sum(row["result"]["good_requests"] for row in self.executions) == TOTAL_BACKEND
            and len(set().union(*(row["gateway_ids"] for row in self.executions))) == TOTAL_OFFERED)
        records = upstream.snapshot()
        self.require("all_sixty_actual_backend_payloads_match_same_private_workload",
            len(records) == TOTAL_BACKEND and all(row["valid"] and row["finished"] for row in records))
        self.require("all_credentials_and_tenant_selectors_stayed_private",
            len(upstream.header_records) == TOTAL_BACKEND
            and all(not any(row.values()) for row in upstream.header_records))
        self.require("immutable_base_bundle_and_both_arm_inputs_were_preserved",
            (self.stack / "compose.json").read_bytes() == self.base_compose_bytes
            and (self.stack / "service.json").read_bytes() == self.base_config_bytes
            and all(json.loads(path.read_text()) == self.config_values[arm]
                    for arm, path in self.config_paths.items()))
        self.report["reconciliation"] = {"planned_pairs": PAIRS, "executed_runs": PAIRS * 2,
            "offered": TOTAL_OFFERED, "client_terminal": TOTAL_OFFERED,
            "client_attempts": TOTAL_OFFERED, "gateway_registered": TOTAL_OFFERED,
            "gateway_terminal": TOTAL_OFFERED, "backend_attempts": TOTAL_BACKEND,
            "complete": TOTAL_BACKEND, "good_requests": TOTAL_BACKEND,
            "admission_rejections": TOTAL_OFFERED - TOTAL_BACKEND,
            "fresh_gateway_lifetimes": len(self.gateway_ids),
            "all_gateway_identities_bound": True, "all_backend_payloads_matched": True,
            "private_payload_hashes_retained": False}
        self.report["upstream"] = {"requests": records, "header_checks": upstream.header_records,
            "request_bodies_retained": False, "bounded_history_capacity": 64}
        self.report["comparison"] = {"decision": result["decision"], "passed": result["passed"],
            "planned_pairs": result["planned_pairs"], "report": file_record(
                self.comparison_directory / "report.json", self.output),
            "claim_scope": "controlled_synthetic_admission_policy_and_regression_gate_acceptance",
            "real_workload_independence_attested": False,
            "production_capacity_or_inference_performance_established": False}
        for key in ("comparison_execution_verified", "comparison_protocol_complete",
                    "regression_gate_verified", "application_execution_verified",
                    "offered_accounting_verified", "application_protocol_complete"):
            self.report[key] = True
        self.report["paired_application_runs"] = len(self.executions)

    def exercise(self):
        from specpilot.application_experiment import application_experiment_slots
        self.source_and_build()
        self.report["source_context"]["artifact_name"] = os.environ.get("SPECPILOT_COMPARISON_ARTIFACT")
        packages = sorted(({"name": distribution.metadata["Name"], "version": distribution.version}
            for distribution in importlib.metadata.distributions()), key=lambda value: value["name"].lower())
        write_json(self.output / "application-host-packages.json", {"packages": packages,
            "scope": "host application client; container dependencies are recorded separately"})
        self.require("host_application_client_uses_pinned_httpx",
                     importlib.metadata.version("httpx") == "0.28.1")
        for port in (PORT, HTTPS_PORT, PROMETHEUS_PORT, GRAFANA_PORT):
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", port))
        self.images_and_certificates()
        with application_upstream() as upstream:
            self.prepare(upstream)
            self.active_arm = application_experiment_slots(self.protocol_value)[0]["arm"]
            write_json(self.output / "comparison-source-context.json", {"files": [file_record(ROOT / relative, ROOT)
                for relative in ("scripts/validate_application_comparison.py", "scripts/validate_application.py",
                    "specpilot/application.py", "specpilot/application_client.py", "specpilot/application_workload.py",
                    "specpilot/application_experiment.py", "specpilot/application_comparison.py",
                    "specpilot/comparison.py", ".github/workflows/application-comparison.yml",
                    "tests/test_application_comparison_acceptance.py")]})
            self.runtime()
            self.require("comparison_readiness_has_no_backend_attempt", not upstream.snapshot())
            result = asyncio.run(self.dispatch_comparison(upstream))
            self.reconcile_comparison(result, upstream)

    def finish(self):
        protect_artifacts(self.report, self.output, self.canaries)
        files = [path for path in self.output.rglob("*") if path.is_file()]
        check(self.report, "comparison_retained_evidence_within_budget",
            len(files) + 1 <= MAX_ARTIFACT_FILES
            and sum(path.stat().st_size for path in files) + 1024 * 1024 <= MAX_ARTIFACT_BYTES)
        self.report["finished_at_utc"] = now()
        self.report["checks_run"] = len(self.report["checks"])
        self.report["checks_passed"] = sum(row["passed"] for row in self.report["checks"])
        self.report["passed"] = (bool(self.report["checks"]) and all(row["passed"] for row in self.report["checks"])
            and "failure" not in self.report and all(self.report.get(key) is True for key in (
                "comparison_protocol_complete", "comparison_execution_verified", "regression_gate_verified",
                "application_execution_verified", "offered_accounting_verified", "container_execution_verified",
                "tls_execution_verified", "prometheus_execution_verified", "grafana_execution_verified")))
        if not self.report["passed"]:
            for key in ("comparison_execution_verified", "regression_gate_verified",
                        "application_execution_verified", "offered_accounting_verified"):
                self.report[key] = False
        self.report["safe_to_upload"] = True
        write_json(self.output / SUMMARY, self.report)
        if any(secret.encode() in path.read_bytes() for path in self.output.rglob("*")
               if path.is_file() for secret in self.canaries):
            raise RuntimeError("Final artifact privacy check failed")
        seal_artifacts(self.output)
        verify_artifacts(self.output)
        print("application comparison acceptance: " + ("passed" if self.report["passed"] else "failed"), flush=True)
        return 0 if self.report["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-dir", help="New directory for bounded sanitized evidence")
    action.add_argument("--verify-artifacts", help="Independently verify the completed scan and hashes")
    parser.add_argument("--image", default="specpilot-service:dev13-application-comparison")
    args = parser.parse_args(argv)
    if args.verify_artifacts:
        try:
            verify_artifacts(args.verify_artifacts)
        except (OSError, ValueError, TypeError, KeyError):
            print("Artifact upload blocked: scan missing, incomplete, changed or over budget.", file=sys.stderr)
            return 1
        print("Sanitized application comparison artifact manifest verified.")
        return 0
    if re.fullmatch(r"[a-z0-9][a-z0-9._/-]*(?::[A-Za-z0-9][A-Za-z0-9._-]{0,127})?", args.image) is None:
        parser.error("--image must be a local Docker image tag")
    output = Path(args.output_dir).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except OSError:
        parser.error("output directory must be new and writable")
    acceptance = ApplicationComparisonAcceptance(output, args.image)
    try:
        acceptance.exercise()
    except Exception as exc:
        acceptance.report["failure"] = {"stage": acceptance.stage, "type": type(exc).__name__}
        if isinstance(exc, CommandFailure):
            acceptance.report["failure"]["exit_code"] = exc.returncode
    finally:
        try:
            acceptance.cleanup()
        except Exception as exc:
            acceptance.report["cleanup_failure"] = {"type": type(exc).__name__}
            check(acceptance.report, "cleanup_completed", False)
    return acceptance.finish()


if __name__ == "__main__":
    raise SystemExit(main())
