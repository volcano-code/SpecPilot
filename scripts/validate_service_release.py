#!/usr/bin/env python3
"""Exercise a bounded, comparison-qualified release and observed restoration.

One real five-pair campaign qualifies two immutable configurations. The same
built image and TLS/monitoring stack then exercise a healthy promotion and an
injected failed candidate followed by verified baseline restoration. All text
and inference timings are synthetic CPU fixture data.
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
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from specpilot.io import write_json
from specpilot.observability import replay_observations
from validate_application import TENANTS, application_upstream, fixture_request
from validate_application_comparison import (
    ApplicationComparisonAcceptance, PAIRS, TOTAL_BACKEND, TOTAL_OFFERED,
)
from validate_service import MODEL, now, wait_for
from validate_service_deployment import (
    CommandFailure, PORT, UPLOAD_MANIFEST, check, digest, file_record,
    protect_artifacts, seal_artifacts,
)
from validate_service_stack import GRAFANA_PORT, HTTPS_PORT, PROMETHEUS_PORT


SUMMARY = "service_release_validation.json"
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_ARTIFACT_FILES = 512
MAX_BACKEND_REQUESTS = 96
PROBE_REQUESTS = 2
RELEASE_LIFETIMES = 5
RELEASE_OFFERED = RELEASE_LIFETIMES * PROBE_REQUESTS
ADAPTER_COMMAND_BUDGET_S = 90


class UnsettledDeploymentMutation(RuntimeError):
    """The Docker client timed out; daemon-side mutation is not proven settled."""


async def settled_adapter_call(lock, function, *arguments):
    """Keep a cancelled finite adapter worker serialized until it has settled."""
    async with lock:
        worker = asyncio.create_task(asyncio.to_thread(function, *arguments))
        cancelled = None
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError as exc:
                cancelled = exc
            except Exception:
                break
        if cancelled is not None:
            # Read a late exception without allowing late mutations after the
            # caller starts restoration. The adapter separately tracks unknown
            # daemon-side settlement when an owned Docker command times out.
            if not worker.cancelled():
                worker.exception()
            raise cancelled
        return worker.result()


def verify_artifacts(directory):
    """Independently require the completed privacy scan, bounded seal and budget."""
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


def release_probe_plan():
    """A fixed low-concurrency health probe, distinct from the overload campaign."""
    return {"schema_version": 1, "model": MODEL, "max_concurrency": PROBE_REQUESTS,
        "requests": [fixture_request("release-canary", index, tenant)
                     for index, tenant in enumerate(TENANTS)]}


class ServiceReleaseAcceptance(ApplicationComparisonAcceptance):
    def __init__(self, output, image):
        super().__init__(output, image)
        self.release_directory = self.output / "release"
        self.release_private = self.private_root / "release-bindings"
        self.probe_plan = release_probe_plan()
        self.release_executions = []
        self.release_scenarios = []
        self.release_current = None
        self.release_ordinal = 0
        self.scenario = None
        self.fault_stages = frozenset()
        self.release_upstream = None
        self.mutation_settlement_unknown = False
        self._adapter_deadline = None
        self.report.update(validator="linux-service-release-cpu-acceptance",
            source="accepted_paired_campaign_and_observed_tls_release_restore",
            release_execution_verified=False, release_binding_verified=False,
            promotion_verified=False, failed_candidate_observed=False,
            baseline_restoration_verified=False, release_protocol_complete=False,
            evidence_budget={"max_files": MAX_ARTIFACT_FILES, "max_bytes": MAX_ARTIFACT_BYTES,
                "max_fixture_requests": MAX_BACKEND_REQUESTS, "planned_pairs": PAIRS,
                "comparison_offered": TOTAL_OFFERED, "release_offered": RELEASE_OFFERED,
                "release_lifetimes": RELEASE_LIFETIMES,
                "adapter_docker_command_budget_s": ADAPTER_COMMAND_BUDGET_S})
        for request in self.probe_plan["requests"]:
            self.canaries.extend(message["content"] for message in request["messages"])

    def prepare_release(self):
        """Pass private deployment receipts to the reusable product coordinator."""
        from specpilot.service_release import DEFAULT_RELEASE_LIMITS, prepare_service_release
        receipts = [{"slot_id": row["slot_id"], "runtime_id": row["gateway_run_id"],
            "container_id": row["container_id"], "image_id": row["container_image_id"],
            "config_path": str(self.config_paths[row["arm"]]),
            "config_readonly": row["config_mount_readonly"], "running": True}
            for row in self.report["deployments"]]
        context = self.report["source_context"]
        limits = {**DEFAULT_RELEASE_LIMITS, "activation_timeout_s": 120,
                  "inspection_timeout_s": 30, "hook_timeout_s": 30,
                  "rollout_timeout_s": 300, "restore_timeout_s": 180}
        manifest = prepare_service_release(self.comparison_directory, self.release_directory,
            private_dir=self.release_private, configs=self.config_paths,
            source={"git_commit": context["git_head"], "git_tree": context["git_tree"]},
            image_id=self.image_id, deployments=receipts, limits=limits)
        self.require("release_prepared_from_exact_accepted_campaign", isinstance(manifest, dict)
                     and (self.release_directory / "candidate.json").is_file())
        self.original_arm_config_paths = dict(self.config_paths)
        for arm in ("baseline", "candidate"):
            path = self.release_private / (arm + ".json")
            self.require(arm + "_private_release_snapshot_matches_compared_configuration",
                         path.read_bytes() == self.config_paths[arm].read_bytes())
            self.canaries.extend((digest(path.read_bytes()), self.config_values[arm]["upstream_base_url"]))
            if os.getuid() == 0:
                os.chown(path, self.uid, self.gid)
            override = self.private_root / (arm + "-release-compose.json")
            self.private_file(override, json.dumps({"services": {"gateway": {"volumes": [
                {"type": "bind", "source": str(path), "target": "/config/service.json",
                 "read_only": True, "bind": {"create_host_path": False}}]}}}).encode())
            override.chmod(0o400)
            self.overrides[arm] = override
            self.config_paths[arm] = path
        self.report["release_candidate"] = file_record(self.release_directory / "candidate.json", self.output)
        self.report["release_binding_verified"] = True

    def inspect_release_deployment(self, arm, config_path):
        """Read the actual Docker mount and image; never accept an adapter pass flag."""
        info = self.inspect(self.compose_ids["gateway"])
        mounts = [row for row in info["Mounts"] if row["Destination"] == "/config/service.json"]
        self.require("release_has_one_actual_configuration_mount", len(mounts) == 1)
        return {"container_id": info["Id"], "image_id": info["Image"],
            "config_path": mounts[0]["Source"],
            "config_readonly": mounts[0]["Type"] == "bind" and mounts[0]["RW"] is False,
            "running": info["State"]["Running"] is True}

    def docker(self, *arguments, **kwargs):
        if self._adapter_deadline is not None:
            remaining = self._adapter_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Owned deployment command budget exhausted")
            kwargs["timeout"] = min(kwargs.get("timeout", 30), remaining)
        return super().docker(*arguments, **kwargs)

    def activate_release(self, arm, config_path):
        """A fixed owned-Compose adapter, with no manifest-supplied shell command."""
        if self.mutation_settlement_unknown:
            raise UnsettledDeploymentMutation("A prior deployment mutation is not proven settled")
        self._adapter_deadline = time.monotonic() + ADAPTER_COMMAND_BUDGET_S
        try:
            self._activate_release(arm, config_path)
            if time.monotonic() > self._adapter_deadline:
                raise TimeoutError("Owned deployment command budget exhausted")
        except (subprocess.TimeoutExpired, TimeoutError) as exc:
            self.mutation_settlement_unknown = True
            self.report["deployment_mutation_settlement_unknown"] = True
            raise UnsettledDeploymentMutation("Deployment mutation settlement is unknown") from exc
        finally:
            self._adapter_deadline = None

    def _activate_release(self, arm, config_path):
        self.close_release_lifetime()
        self.require("release_uses_only_prepared_private_snapshot",
                     arm in self.config_paths and Path(config_path) == self.config_paths[arm])
        self.release_ordinal += 1
        slot = {"slot_id": f"d{self.release_ordinal:03d}", "arm": arm,
                "pair_id": None, "position": None}
        self.stage_start("release-" + slot["slot_id"] + "-" + arm)
        self.activate_slot(slot)
        self.release_current = {"slot": slot, "run_id": self.current_gateway_run_id,
            "container_id": self.compose_ids["gateway"], "probe": None}

    async def before_release_probe(self, arm, stage, output_dir):
        self.require("probe_uses_current_fresh_release_lifetime", self.release_current is not None
            and self.release_current["slot"]["arm"] == arm and self.release_current["probe"] is None)
        mode = "malformed" if stage in self.fault_stages else "success"
        self.release_upstream.configure(self.probe_plan, [mode] * PROBE_REQUESTS)
        self.release_current["probe"] = {"scenario": self.scenario, "stage": stage,
            "arm": arm, "mode": mode, "directory": Path(output_dir),
            "case_index": self.release_upstream.case_index}

    async def after_release_probe(self, arm, stage, result):
        from specpilot.application import replay_application_run
        probe = self.release_current["probe"]
        self.require("release_probe_identity_matches_predeclared_stage",
                     probe["arm"] == arm and probe["stage"] == stage)
        replayed = replay_application_run(probe["directory"])
        expected = 0 if probe["mode"] == "malformed" else PROBE_REQUESTS
        self.require("release_probe_independent_replay_matches", replayed == result)
        self.require("release_probe_preserves_all_offered_denominators",
            result.get("evidence_valid") is True and result.get("capture_complete") is True
            and result.get("accounting_complete") is True and result.get("delivery_accounting_complete") is True
            and result.get("offered") == PROBE_REQUESTS
            and result.get("complete") == result.get("good_requests") == expected
            and result.get("slo_attainment_offered") == expected / PROBE_REQUESTS)
        state = self.status()
        self.require("release_probe_has_actual_stable_runtime_and_counters",
            state["run_id"] == self.release_current["run_id"]
            and state["counters"]["requests_seen"] == PROBE_REQUESTS
            and state["counters"]["requests_completed"] == expected
            and state["counters"]["requests_failed"] == PROBE_REQUESTS - expected
            and state["counters"]["recording_failures"] == state["counters"]["cleanup_failures"] == 0
            and all(gate[key] == 0 for gate in (state["admission"], *state["admission"]["tenants"].values())
                    for key in ("active", "queued", "live_tickets")))
        probe["result"] = copy.deepcopy(result)
        probe["expected_completed"] = expected

    def close_release_lifetime(self):
        """Settle owned shutdown even when its diagnostic canary is incomplete."""
        if self.release_current is None:
            return
        current = self.release_current
        slot = current["slot"]
        # Shutdown is the prerequisite for replacement. A missing/partial canary
        # or an audit failure must not prevent recovery from an already-settled
        # candidate switch. Failed audit checks still fail the hosted acceptance.
        self.stop(current["container_id"], slot["slot_id"])
        self.release_current = None
        try:
            self.audit_gateway_logs(slot)
            run = self.current_run()
            probe = current["probe"]
            if probe is None or "result" not in probe:
                self.audit_partial_release_lifetime(current, run)
            else:
                self.audit_complete_release_lifetime(current, run)
        except Exception as exc:
            check(self.report, slot["slot_id"] + "_closed_lifetime_diagnostics_complete", False)
            self.report.setdefault("release_diagnostic_failures", []).append({
                "slot_id": slot["slot_id"], "type": type(exc).__name__,
                "owned_shutdown_completed": True, "replacement_blocked_by_diagnostics": False})

    def audit_partial_release_lifetime(self, current, run):
        """Retain closed partial observations without inventing a passing canary."""
        from specpilot.service import ServiceConfig
        slot, probe = current["slot"], current["probe"]
        final = json.loads((run / "run.json").read_text())
        self.require("partial_release_process_used_exact_bound_private_configuration",
            final["config"] == ServiceConfig.from_dict(self.config_values[slot["arm"]]).summary())
        gateway = replay_observations(run / "observations")
        rows = gateway["requests"]
        outcomes = dict(Counter(row["outcome"] for row in rows))
        self.audit_run(run, "gateway-" + slot["slot_id"],
            requests=gateway["counts"]["requests_registered"],
            attempts=gateway["counts"]["attempts_started"], outcomes=outcomes)
        execution = {"scenario": self.scenario if probe is None else probe["scenario"],
            "stage": current.get("stage", "unobserved") if probe is None else probe["stage"], **slot,
            "runtime_id": current["run_id"], "container_id": current["container_id"],
            "offered": PROBE_REQUESTS, "complete": None, "good_requests": None,
            "canary_evidence_complete": False, "missing_canary_outcomes": None,
            "gateway_registered": len(rows), "gateway_outcomes": outcomes,
            "all_gateway_identities_bound": False, "owned_shutdown_completed": True,
            "recovery_not_blocked_by_partial_canary": True}
        self.release_executions.append({**execution, "gateway_ids": {row["request_id"] for row in rows}})
        self.report.setdefault("partial_release_lifetimes", []).append(execution)

    def audit_complete_release_lifetime(self, current, run):
        from specpilot.service import ServiceConfig
        slot, probe = current["slot"], current["probe"]
        final = json.loads((run / "run.json").read_text())
        self.require("release_process_used_exact_bound_private_configuration",
            final["config"] == ServiceConfig.from_dict(self.config_values[slot["arm"]]).summary())
        gateway = replay_observations(run / "observations")
        client = replay_observations(probe["directory"] / "observations")
        rows = {row["request_id"]: row for row in gateway["requests"]}
        client_rows = {row["request_id"]: row for row in client["requests"]}
        outcome = "completed" if probe["expected_completed"] else "protocol_error"
        self.require("release_closed_gateway_and_client_preserve_expected_outcomes",
            gateway.get("capture_complete") is True and client.get("capture_complete") is True
            and Counter(row["outcome"] for row in rows.values()) == {outcome: PROBE_REQUESTS}
            and Counter(row["outcome"] for row in client_rows.values()) == {outcome: PROBE_REQUESTS})
        public = json.loads((probe["directory"] / "plan.json").read_text())
        planned = {row["request_id"]: row for row in public["requests"]}
        deliveries = json.loads((probe["directory"] / "delivery.json").read_text())["requests"]
        joined = set()
        for delivery in deliveries:
            request_id, gateway_id = delivery["request_id"], delivery["gateway_request_id"]
            self.require("release_probe_has_unique_gateway_join", gateway_id in rows and gateway_id not in joined)
            joined.add(gateway_id)
            self.require("release_probe_authentication_and_backend_attempt_match",
                rows[gateway_id]["tenant_id"] == planned[request_id]["tenant_id"]
                and rows[gateway_id]["outcome"] == client_rows[request_id]["outcome"] == outcome
                and len(rows[gateway_id]["attempts"]) == len(client_rows[request_id]["attempts"]) == 1)
        self.require("release_probe_joins_every_gateway_request", joined == set(rows) and len(joined) == PROBE_REQUESTS)
        wait_for(lambda: all(row["finished"] for row in self.release_upstream.snapshot()
                            if row["case_index"] == probe["case_index"]), label="release fixture handlers finished")
        records = [row for row in self.release_upstream.snapshot() if row["case_index"] == probe["case_index"]]
        self.require("release_backend_payloads_match_fixed_private_probe",
            len(records) == PROBE_REQUESTS and {row["request_id"] for row in records} == set(planned)
            and all(row["valid"] and row["finished"] and row["mode"] == probe["mode"] for row in records))
        self.audit_run(run, "gateway-" + slot["slot_id"], requests=PROBE_REQUESTS,
                       attempts=PROBE_REQUESTS, outcomes={outcome: PROBE_REQUESTS})
        execution = {"scenario": probe["scenario"], "stage": probe["stage"], **slot,
            "runtime_id": current["run_id"], "container_id": current["container_id"],
            "case_index": probe["case_index"], "offered": PROBE_REQUESTS,
            "complete": probe["expected_completed"], "good_requests": probe["expected_completed"],
            "outcomes": {outcome: PROBE_REQUESTS}, "injected_upstream_mode": probe["mode"],
            "all_gateway_identities_bound": True, "all_backend_payloads_matched": True,
            "application_report": file_record(probe["directory"] / "report.json", self.output)}
        self.release_executions.append({**execution, "gateway_ids": joined})
        self.report.setdefault("release_probes", []).append(execution)

    async def dispatch_release_scenario(self, name, upstream, *, fault_stages=()):
        from specpilot.service_release import (
            SettledActivationError, replay_service_release, run_service_release,
        )
        self.scenario, self.fault_stages, self.release_upstream = name, frozenset(fault_stages), upstream
        adapter_lock = asyncio.Lock()
        await settled_adapter_call(adapter_lock, self.activate_release, "baseline", self.config_paths["baseline"])
        (self.output / "rollouts").mkdir(mode=0o700, exist_ok=True)
        destination = self.output / "rollouts" / name

        async def activate(arm, config_path):
            try:
                await settled_adapter_call(adapter_lock, self.activate_release, arm, config_path)
            except asyncio.CancelledError:
                if not self.mutation_settlement_unknown:
                    raise SettledActivationError(cancelled=True)
                raise

        async def inspect_deployment(arm, config_path):
            return await settled_adapter_call(adapter_lock, self.inspect_release_deployment, arm, config_path)

        async def before_probe(arm, stage, output_dir):
            if self.release_current is not None:
                self.release_current["stage"] = stage
            await self.before_release_probe(arm, stage, output_dir)

        result = await run_service_release(self.release_directory, self.comparison_directory,
            private_dir=self.release_private, plan=self.probe_plan,
            connection=self.connections()["baseline"], output_dir=destination,
            activate=activate, inspect_deployment=inspect_deployment,
            before_probe=before_probe, after_probe=self.after_release_probe)
        self.require(name + "_independent_release_replay_matches",
                     replay_service_release(destination) == result)
        self.release_scenarios.append({"name": name, "result": result, "directory": destination})
        return result

    def release_protocol(self, upstream):
        self.prepare_release()
        healthy = asyncio.run(self.dispatch_release_scenario("healthy-promotion", upstream))
        self.require("healthy_candidate_promoted_only_after_observed_probe",
                     healthy.get("outcome") == "promoted" and healthy.get("passed") is True)
        self.report["promotion_verified"] = True
        recovered = asyncio.run(self.dispatch_release_scenario("failed-candidate-restored", upstream,
                                                              fault_stages=("candidate",)))
        self.require("failed_candidate_has_observed_verified_baseline_restoration",
            recovered.get("outcome") == "restored" and recovered.get("passed") is False
            and recovered.get("recovery_verified") is True)
        self.require("restored_baseline_is_the_current_actual_deployment", self.active_arm == "baseline")
        self.monitoring(completed=PROBE_REQUESTS)
        self.close_release_lifetime()
        self.report["failed_candidate_observed"] = True
        self.report["baseline_restoration_verified"] = True
        self.reconcile_release(upstream)

    def reconcile_release(self, upstream):
        self.require("bounded_release_uses_exactly_five_new_lifetimes",
            len(self.release_executions) == RELEASE_LIFETIMES
            and len(self.gateway_ids) == len(self.gateway_container_ids) == len(self.run_directories())
                == PAIRS * 2 + RELEASE_LIFETIMES)
        joined = set().union(*(row["gateway_ids"] for row in (*self.executions, *self.release_executions)))
        self.require("all_comparison_and_release_offers_have_unique_gateway_identities",
                     len(joined) == TOTAL_OFFERED + RELEASE_OFFERED)
        self.require("release_canaries_preserve_injected_failure_and_verified_recovery",
            [row["arm"] for row in self.release_executions]
                == ["baseline", "candidate", "baseline", "candidate", "baseline"]
            and [row["good_requests"] for row in self.release_executions] == [2, 2, 2, 0, 2]
            and sum(row["offered"] for row in self.release_executions) == RELEASE_OFFERED)
        records = upstream.snapshot()
        self.require("single_bounded_backend_history_covers_campaign_and_all_release_probes",
            len(records) == TOTAL_BACKEND + RELEASE_OFFERED <= MAX_BACKEND_REQUESTS
            and all(row["valid"] and row["finished"] for row in records)
            and len(upstream.header_records) == len(records)
            and all(not any(row.values()) for row in upstream.header_records))
        self.require("compared_and_release_private_inputs_remain_immutable",
            all(path.read_bytes() == self.config_paths[arm].read_bytes()
                for arm, path in self.original_arm_config_paths.items())
            and (self.stack / "compose.json").read_bytes() == self.base_compose_bytes
            and (self.stack / "service.json").read_bytes() == self.base_config_bytes)
        self.report["upstream"] = {"requests": records, "header_checks": upstream.header_records,
            "request_bodies_retained": False, "bounded_history_capacity": upstream.max_requests}
        self.report["release_reconciliation"] = {"comparison_pairs": PAIRS,
            "comparison_offered": TOTAL_OFFERED, "release_offered": RELEASE_OFFERED,
            "total_offered": TOTAL_OFFERED + RELEASE_OFFERED,
            "total_backend_attempts": len(records), "release_good_requests": 8,
            "fresh_gateway_lifetimes": len(self.gateway_ids),
            "all_gateway_identities_bound": True, "private_payload_hashes_retained": False,
            "private_configuration_hashes_retained": False, "additional_comparison_campaigns": 0,
            "scope": "controlled_cpu_release_gate_and_observed_baseline_restoration"}
        self.report["release_scenarios"] = [{"name": row["name"],
            "outcome": row["result"]["outcome"], "passed": row["result"]["passed"],
            "recovery_verified": row["result"].get("recovery_verified", False)}
            for row in self.release_scenarios]
        self.report["release_execution_verified"] = self.report["release_protocol_complete"] = True

    def exercise(self):
        from specpilot.application_experiment import application_experiment_slots
        self.source_and_build()
        self.report["source_context"]["artifact_name"] = os.environ.get("SPECPILOT_RELEASE_ARTIFACT")
        packages = sorted(({"name": distribution.metadata["Name"], "version": distribution.version}
            for distribution in importlib.metadata.distributions()), key=lambda value: value["name"].lower())
        write_json(self.output / "application-host-packages.json", {"packages": packages,
            "scope": "host application client; container dependencies are recorded separately"})
        self.require("host_release_client_uses_pinned_httpx", importlib.metadata.version("httpx") == "0.28.1")
        for port in (PORT, HTTPS_PORT, PROMETHEUS_PORT, GRAFANA_PORT):
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", port))
        self.images_and_certificates()
        with application_upstream(max_requests=MAX_BACKEND_REQUESTS) as upstream:
            self.prepare(upstream)
            self.active_arm = application_experiment_slots(self.protocol_value)[0]["arm"]
            write_json(self.output / "release-source-context.json", {"files": [file_record(ROOT / relative, ROOT)
                for relative in ("scripts/validate_service_release.py", "scripts/validate_application_comparison.py",
                    "scripts/validate_application.py", "specpilot/service_release.py", "specpilot/application.py",
                    "specpilot/application_client.py", "specpilot/application_experiment.py",
                    "specpilot/application_comparison.py", ".github/workflows/service-release.yml",
                    "tests/test_service_release_acceptance.py")]})
            self.runtime()
            self.require("release_stack_readiness_has_no_backend_attempt", not upstream.snapshot())
            result = asyncio.run(self.dispatch_comparison(upstream))
            self.reconcile_comparison(result, upstream)
            self.release_protocol(upstream)

    def finish(self):
        protect_artifacts(self.report, self.output, self.canaries)
        files = [path for path in self.output.rglob("*") if path.is_file()]
        check(self.report, "release_retained_evidence_within_budget",
            len(files) + 1 <= MAX_ARTIFACT_FILES
            and sum(path.stat().st_size for path in files) + 1024 * 1024 <= MAX_ARTIFACT_BYTES)
        self.report["finished_at_utc"] = now()
        self.report["checks_run"] = len(self.report["checks"])
        self.report["checks_passed"] = sum(row["passed"] for row in self.report["checks"])
        required = ("comparison_protocol_complete", "comparison_execution_verified", "regression_gate_verified",
            "application_execution_verified", "offered_accounting_verified", "container_execution_verified",
            "tls_execution_verified", "prometheus_execution_verified", "grafana_execution_verified",
            "release_execution_verified", "release_binding_verified", "promotion_verified",
            "failed_candidate_observed", "baseline_restoration_verified", "release_protocol_complete")
        self.report["passed"] = (bool(self.report["checks"]) and all(row["passed"] for row in self.report["checks"])
            and "failure" not in self.report and all(self.report.get(key) is True for key in required))
        if not self.report["passed"]:
            for key in required:
                self.report[key] = False
        self.report["safe_to_upload"] = True
        write_json(self.output / SUMMARY, self.report)
        if any(secret.encode() in path.read_bytes() for path in self.output.rglob("*")
               if path.is_file() for secret in self.canaries):
            raise RuntimeError("Final artifact privacy check failed")
        seal_artifacts(self.output)
        verify_artifacts(self.output)
        print("service release acceptance: " + ("passed" if self.report["passed"] else "failed"), flush=True)
        return 0 if self.report["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-dir", help="New directory for bounded sanitized evidence")
    action.add_argument("--verify-artifacts", help="Independently verify the completed privacy scan and hashes")
    parser.add_argument("--image", default="specpilot-service:dev14-release")
    args = parser.parse_args(argv)
    if args.verify_artifacts:
        try:
            verify_artifacts(args.verify_artifacts)
        except (OSError, ValueError, TypeError, KeyError):
            print("Artifact upload blocked: scan missing, incomplete, changed or over budget.", file=sys.stderr)
            return 1
        print("Sanitized service release artifact manifest verified.")
        return 0
    if re.fullmatch(r"[a-z0-9][a-z0-9._/-]*(?::[A-Za-z0-9][A-Za-z0-9._-]{0,127})?", args.image) is None:
        parser.error("--image must be a local Docker image tag")
    output = Path(args.output_dir).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except OSError:
        parser.error("output directory must be new and writable")
    acceptance = ServiceReleaseAcceptance(output, args.image)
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
