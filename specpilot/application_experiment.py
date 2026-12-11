"""Predeclared paired application runs with private inputs and bounded evidence.

A single private plan is snapshotted once and reused. Public evidence contains
numeric admission controls, opaque runtime identities and replayable client
observations; it does not bind omitted payloads or attest a remote deployment.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import re
import stat
import tempfile
from urllib.parse import urlsplit, urlunsplit
import uuid

from .application import (_FILES, _json_value, _read_regular, _unchanged_file,
                          _write_new, _signature, replay_application_run, run_application)
from .application_client import ApplicationClient, _endpoint
from .application_workload import public_plan, validate_application_plan, validate_public_plan


MAX_EXPERIMENT_REQUESTS = 128
MAX_EXPERIMENT_BYTES = 128 * 1024 * 1024
MAX_EXPERIMENT_FILES = 256
_ARMS = ("baseline", "candidate")
_POLICY_FIELDS = {"max_active_requests", "max_queued_requests", "tenants"}
_TENANT_FIELDS = {"tenant_id", "max_active_requests", "max_queued_requests", "requests_per_minute", "burst"}
_CONNECTION_FIELDS = {"base_url", "admin_base_url", "credentials", "admin_token", "ca_file"}
_RUNTIME = re.compile(r"[0-9a-f]{32}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = re.compile(r"[A-Za-z0-9_-]{16,512}\Z")
_STATUS_FIELDS = {"runtime_id", "running", "policy", "active", "queued", "live_tickets",
                  "requests_seen", "requests_completed", "requests_failed", "tenant_credentials_verified", "tenant_counters"}
_EXECUTION_FIELDS = {"slot_id", "status", "before", "after", "before_hook_complete", "after_hook_complete", "error_code"}
_ERRORS = {None, "before_hook_failed", "status_failed", "application_failed", "after_hook_failed", "cancelled", "budget_exceeded"}
_RUN_FILES = {**_FILES, "run.json": 32768, "report.json": 4 * 1024 * 1024}


def _fields(value, expected, message):
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(message)


def _integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("Invalid application experiment numeric bound")
    return value


def _policy(value):
    _fields(value, _POLICY_FIELDS, "Invalid application experiment admission policy")
    active = _integer(value["max_active_requests"], 1, 256)
    queued = _integer(value["max_queued_requests"], 0, 4096)
    if not isinstance(value["tenants"], list) or not 1 <= len(value["tenants"]) <= 32:
        raise ValueError("Invalid application experiment tenant policy")
    rows = []
    for index, row in enumerate(value["tenants"], 1):
        _fields(row, _TENANT_FIELDS, "Invalid application experiment tenant policy")
        if row["tenant_id"] != f"t{index:03d}":
            raise ValueError("Application experiment tenants must use consecutive opaque identities")
        rows.append({"tenant_id": row["tenant_id"],
            "max_active_requests": _integer(row["max_active_requests"], 1, active),
            "max_queued_requests": _integer(row["max_queued_requests"], 0, queued),
            "requests_per_minute": _integer(row["requests_per_minute"], 1, 100000),
            "burst": _integer(row["burst"], 1, 100000)})
    return {"max_active_requests": active, "max_queued_requests": queued, "tenants": rows}


def validate_application_protocol(value, schedule=None):
    """Snapshot a fixed two-arm protocol; validation performs no HTTP or writes."""
    from .application_comparison import validate_application_gate, application_guard_resolution
    _fields(value, {"schema_version", "pairs", "seed", "arms", "gate"},
            "Invalid application experiment protocol")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("Unsupported application experiment protocol version")
    pairs = _integer(value["pairs"], 5, 20)
    seed = _integer(value["seed"], 0, 2**32 - 1)
    _fields(value["arms"], set(_ARMS), "Application experiment needs baseline and candidate policies")
    arms = {arm: _policy(value["arms"][arm]) for arm in _ARMS}
    if arms["baseline"] == arms["candidate"]:
        raise ValueError("Application experiment must declare a numeric admission treatment")
    gate = validate_application_gate(value["gate"])
    if gate["min_pairs"] > pairs:
        raise ValueError("Application experiment planned pairs are below the frozen minimum")
    tenants = [row["tenant_id"] for row in arms["baseline"]["tenants"]]
    if tenants != [row["tenant_id"] for row in arms["candidate"]["tenants"]]:
        raise ValueError("Both application experiment arms must control the same tenants")
    if schedule is not None:
        schedule = validate_public_plan(schedule)
        if len(schedule["requests"]) > MAX_EXPERIMENT_REQUESTS:
            raise ValueError("Application experiments permit at most 128 requests per run")
        if not application_guard_resolution(schedule, gate)["adequate"]:
            raise ValueError("Application experiment bootstrap budget cannot resolve its frozen guard family")
        if sorted({row["tenant_id"] for row in schedule["requests"]}) != tenants:
            raise ValueError("Application experiment policy does not match the planned tenants")
    return {"schema_version": 1, "pairs": pairs, "seed": seed, "arms": arms, "gate": gate}


def load_application_protocol(path):
    raw, _, _ = _read_regular(path, 65536)
    return validate_application_protocol(_json_value(raw))


def application_experiment_slots(protocol):
    """Balance AB/BA first positions, then shuffle whole pairs with a fixed seed."""
    value = validate_application_protocol(protocol)
    rng = random.Random(value["seed"])
    first = ["baseline"] * ((value["pairs"] + 1) // 2) + ["candidate"] * (value["pairs"] // 2)
    if rng.randrange(2):
        first = ["candidate" if arm == "baseline" else "baseline" for arm in first]
    rng.shuffle(first)
    result = []
    for pair, arm in enumerate(first, 1):
        for position, side in enumerate((arm, "candidate" if arm == "baseline" else "baseline")):
            result.append({"slot_id": f"s{len(result) + 1:03d}", "pair_id": f"p{pair:03d}",
                           "arm": side, "position": position})
    return result


def _connections(value):
    _fields(value, set(_ARMS), "Application experiment connections must declare both arms")
    result = {}
    for arm in _ARMS:
        row = value[arm]
        _fields(row, _CONNECTION_FIELDS, "Invalid private application experiment connection")
        for name in ("base_url", "admin_base_url"):
            _endpoint(row[name])
        if row["ca_file"] is not None and (not isinstance(row["ca_file"], (str, Path))
                or not str(row["ca_file"]) or len(str(row["ca_file"])) > 4096):
            raise ValueError("Invalid private application experiment CA path")
        if not isinstance(row["admin_token"], str) or _TOKEN.fullmatch(row["admin_token"]) is None:
            raise ValueError("Invalid private application experiment administrator credential")
        if (not isinstance(row["credentials"], dict) or not 1 <= len(row["credentials"]) <= 32
                or any(not isinstance(alias, str) or not isinstance(token, str)
                    or _TOKEN.fullmatch(token) is None for alias, token in row["credentials"].items())):
            raise ValueError("Invalid private application experiment tenant credentials")
        result[arm] = {**row, "credentials": dict(row["credentials"]),
                       "ca_file": None if row["ca_file"] is None else str(row["ca_file"])}
    return result


def load_experiment_connections(path):
    """Read a private 0600 connection map without emitting identifiers or tokens."""
    raw, _, signature = _read_regular(path, 65536)
    if os.name == "posix" and stat.S_IMODE(signature[2]) & 0o077:
        raise ValueError("Application experiment connection file must be private")
    return _connections(_json_value(raw))


def _aliases(plan):
    return {alias: f"t{index:03d}" for index, alias in enumerate(
        dict.fromkeys(row["tenant"] for row in plan["requests"]), 1)}


async def _status_request(client, url, token):
    async with asyncio.timeout(5):
        async with client._client.stream("GET", url, headers={"Authorization": "Bearer " + token,
                "Accept-Encoding": "identity"}) as response:
            if (response.status_code != 200
                    or response.headers.get("content-encoding", "identity").lower() != "identity"):
                raise ValueError("Application experiment status observation failed")
            data = bytearray()
            async for chunk in response.aiter_raw(chunk_size=65536):
                if len(data) + len(chunk) > 262144:
                    raise ValueError("Application experiment status observation exceeds its bound")
                data.extend(chunk)
    value = _json_value(bytes(data))
    if not isinstance(value, dict):
        raise ValueError("Application experiment status observation is invalid")
    return value


async def _observe_status(connection, aliases):
    """Observe actual admin controls and authenticate each tenant's identity.

    Management may use a distinct literal-loopback HTTP endpoint because the
    deployed public TLS proxy deliberately does not publish admin routes.
    """
    scheme, _ = _endpoint(connection["admin_base_url"])
    parsed = urlsplit(connection["admin_base_url"])
    url = urlunsplit((parsed.scheme, parsed.netloc, "/status", "", ""))
    async with ApplicationClient(connection["admin_base_url"], api_key=connection["admin_token"],
            ca_file=connection["ca_file"] if scheme == "https" else None) as client:
        bindings = {}
        for alias, opaque in aliases.items():
            state = await _status_request(client, url, connection["credentials"][alias])
            actual = state.get("tenant_id")
            if (not isinstance(actual, str) or not 1 <= len(actual) <= 64 or actual in bindings
                    or state.get("status") != "running"):
                raise ValueError("Application experiment tenant identity observation failed")
            bindings[actual] = opaque
        state = await _status_request(client, url, connection["admin_token"])
    runtime = state.get("run_id")
    gate, counters = state.get("admission"), state.get("counters")
    if (not isinstance(runtime, str) or _RUNTIME.fullmatch(runtime) is None
            or not isinstance(gate, dict) or not isinstance(counters, dict)
            or not isinstance(gate.get("tenants"), dict) or set(gate["tenants"]) != set(bindings)):
        raise ValueError("Application experiment administrator observation failed")
    tenants = []
    for actual, opaque in bindings.items():
        row = gate["tenants"][actual]
        if not isinstance(row, dict):
            raise ValueError("Invalid application experiment observed tenant policy")
        tenants.append({"tenant_id": opaque, "max_active_requests": row.get("max_active"),
            "max_queued_requests": row.get("max_queued"), "requests_per_minute": row.get("requests_per_minute"),
            "burst": row.get("burst")})
    policy = _policy({"max_active_requests": gate.get("max_active"),
        "max_queued_requests": gate.get("max_queued"), "tenants": sorted(tenants, key=lambda row: row["tenant_id"])})
    raw_counts = state.get("tenant_counters")
    if not isinstance(raw_counts, dict) or set(raw_counts) != set(bindings):
        raise ValueError("Application experiment tenant counters are unavailable")
    tenant_counts = {opaque: {name: _integer(raw_counts[actual].get(name), 0, 100000000)
        for name in ("requests_seen", "requests_completed", "requests_failed")}
        for actual, opaque in bindings.items()}
    result = {"runtime_id": runtime, "running": state.get("status") == "running", "policy": policy,
              "tenant_credentials_verified": True, "tenant_counters": tenant_counts}
    for name in ("active", "queued", "live_tickets"):
        result[name] = _integer(gate.get(name), 0, 100000)
    for name in ("requests_seen", "requests_completed", "requests_failed"):
        result[name] = _integer(counters.get(name), 0, 100000000)
    return result


def _validate_observation(value):
    if value is None:
        return None
    _fields(value, _STATUS_FIELDS, "Invalid application experiment retained status")
    if not isinstance(value["runtime_id"], str) or _RUNTIME.fullmatch(value["runtime_id"]) is None:
        raise ValueError("Invalid application experiment retained runtime identity")
    for name in ("running", "tenant_credentials_verified"):
        if type(value[name]) is not bool:
            raise ValueError("Invalid application experiment retained status flag")
    result = {**value, "policy": _policy(value["policy"])}
    for name in ("active", "queued", "live_tickets", "requests_seen", "requests_completed", "requests_failed"):
        _integer(value[name], 0, 100000000)
    counters = value["tenant_counters"]
    if not isinstance(counters, dict) or set(counters) != {row["tenant_id"] for row in result["policy"]["tenants"]}:
        raise ValueError("Invalid application experiment retained tenant counters")
    for row in counters.values():
        _fields(row, {"requests_seen", "requests_completed", "requests_failed"},
                "Invalid application experiment retained tenant counters")
        for number in row.values():
            _integer(number, 0, 100000000)
    return result


def _controls(record, policy, report):
    before, after = record["before"], record["after"]
    if before is None or after is None or report is None:
        return False
    seen_ids = [row["gateway_request_id"] for row in report.get("deliveries", [])
                if row["gateway_request_id"] is not None]
    request_tenants = {row["request_id"]: row["tenant_id"] for row in report.get("per_request", [])}
    delivered = {row["tenant_id"]: 0 for row in policy["tenants"]}
    for row in report.get("deliveries", []):
        if row["gateway_request_id"] is not None:
            delivered[request_tenants[row["request_id"]]] += 1
    tenant_controls = all(
        all(number == 0 for number in before["tenant_counters"][tenant].values())
        and after["tenant_counters"][tenant]["requests_seen"] == delivered[tenant]
        and after["tenant_counters"][tenant]["requests_completed"] == report["per_tenant"][tenant]["complete"]
        and sum(after["tenant_counters"][tenant][name] for name in ("requests_completed", "requests_failed")) == delivered[tenant]
        for tenant in delivered)
    return bool(tenant_controls and record["before_hook_complete"] and record["after_hook_complete"]
        and all(row["running"] and row["tenant_credentials_verified"] and row["policy"] == policy
                and row["active"] == row["queued"] == row["live_tickets"] == 0 for row in (before, after))
        and before["runtime_id"] == after["runtime_id"]
        and before["requests_seen"] == before["requests_completed"] == before["requests_failed"] == 0
        and after["requests_seen"] == len(seen_ids)
        and after["requests_completed"] == report["complete"]
        and after["requests_completed"] + after["requests_failed"] == after["requests_seen"])


def _empty_record(slot):
    return {"slot_id": slot["slot_id"], "status": "missing", "before": None, "after": None,
            "before_hook_complete": False, "after_hook_complete": False, "error_code": None}


def _limits(slots):
    result = {"experiment.json": 1024 * 1024, "execution.json": 1024 * 1024}
    for slot in slots:
        result.update({f"runs/{slot['slot_id']}/{name}": maximum for name, maximum in _RUN_FILES.items()})
    return result


def _records(root, slots):
    _directory_states(root, slots)
    records = []
    total = 0
    limits = _limits(slots)
    # Only the fixed namespace may enter this seal. Derived root report is
    # deliberately excluded: replay computes it again from retained evidence.
    for name, maximum in sorted(limits.items()):
        path = root / name
        if path.exists() or path.is_symlink():
            _, facts, _ = _read_regular(path, maximum, retain=False)
            total += facts["bytes"]
            records.append({"path": name, **facts})
    if len(records) > MAX_EXPERIMENT_FILES or total > MAX_EXPERIMENT_BYTES:
        raise ValueError("Application experiment evidence exceeds its budget")
    return records


def _validate_execution(value, slots):
    _fields(value, {"schema_version", "operation", "slots"}, "Invalid application experiment execution")
    if (type(value["schema_version"]) is not int or value["schema_version"] != 1
            or value["operation"] != "application_experiment_execution"
            or not isinstance(value["slots"], list) or len(value["slots"]) != len(slots)):
        raise ValueError("Invalid application experiment execution inventory")
    for planned, record in zip(slots, value["slots"]):
        _fields(record, _EXECUTION_FIELDS, "Invalid application experiment slot record")
        if (record["slot_id"] != planned["slot_id"] or not isinstance(record["status"], str)
                or record["status"] not in {"finished", "missing", "failed", "interrupted"}
                or (record["error_code"] is not None and not isinstance(record["error_code"], str))
                or record["error_code"] not in _ERRORS
                or any(type(record[name]) is not bool for name in ("before_hook_complete", "after_hook_complete"))):
            raise ValueError("Invalid application experiment slot outcome")
        _validate_observation(record["before"])
        _validate_observation(record["after"])
        if record["status"] == "missing" and record != _empty_record(planned):
            raise ValueError("A missing application experiment slot cannot claim observations")
        if record["status"] == "finished" and (record["error_code"] is not None
                or not record["before_hook_complete"] or not record["after_hook_complete"]):
            raise ValueError("A finished application experiment slot has incomplete lifecycle")
    return value["slots"]


def _directory_states(root, slots):
    directories = [root, root / "runs"]
    for slot in slots:
        directories.extend((root / "runs" / slot["slot_id"],
                            root / "runs" / slot["slot_id"] / "observations"))
    result = {}
    for path in directories:
        if path.exists() or path.is_symlink():
            information = path.lstat()
            if not stat.S_ISDIR(information.st_mode):
                raise ValueError("Application experiment directories must be regular directories")
            result[path] = _signature(information)
    return result


def _snapshot_regular(source, target, maximum):
    """Copy a bounded stable regular file and hash exactly the copied bytes."""
    before = source.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
        raise ValueError("Application experiment source is not a bounded regular file")
    signature = _signature(before)
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    digest, size = hashlib.sha256(), 0
    descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                         | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0))
    with os.fdopen(descriptor, "rb") as incoming:
        if _signature(os.fstat(incoming.fileno())) != signature:
            raise ValueError("Application experiment source changed while opening")
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as outgoing:
            while block := incoming.read(65536):
                size += len(block)
                if size > maximum:
                    raise ValueError("Application experiment source exceeds its bound")
                digest.update(block)
                outgoing.write(block)
        if size != before.st_size or _signature(os.fstat(incoming.fileno())) != signature:
            raise ValueError("Application experiment source changed while reading")
    _unchanged_file(source, signature)
    return {"bytes": size, "sha256": digest.hexdigest()}, signature


def _frozen_plan(raw):
    frozen = _json_value(raw)
    _fields(frozen, {"schema_version", "operation", "experiment_id", "schedule", "protocol", "slots", "deployment_hooks_used"},
            "Invalid application experiment frozen plan")
    if (type(frozen["schema_version"]) is not int or frozen["schema_version"] != 1
            or frozen["operation"] != "application_experiment_plan"
            or type(frozen["deployment_hooks_used"]) is not bool):
        raise ValueError("Invalid application experiment frozen plan")
    try:
        if str(uuid.UUID(frozen["experiment_id"])) != frozen["experiment_id"]:
            raise ValueError
    except (ValueError, TypeError, AttributeError):
        raise ValueError("Invalid application experiment identity") from None
    schedule = validate_public_plan(frozen["schedule"])
    protocol = validate_application_protocol(frozen["protocol"], schedule)
    slots = application_experiment_slots(protocol)
    if frozen["slots"] != slots:
        raise ValueError("Application experiment pair order changed")
    return frozen, schedule, protocol, slots


def _inventory(root, slots, records):
    files = {row["path"] for row in records}
    allowed_files = files | {"experiment_run.json", "report.json"}
    allowed_dirs = {"runs"}
    for slot in slots:
        allowed_dirs.update({f"runs/{slot['slot_id']}", f"runs/{slot['slot_id']}/observations"})
    seen, count = set(), 0
    for path in root.rglob("*"):
        count += 1
        if count > MAX_EXPERIMENT_FILES + 100:
            raise ValueError("Application experiment filesystem inventory exceeds its bound")
        name = path.relative_to(root).as_posix()
        mode = path.lstat().st_mode
        if stat.S_ISREG(mode) and name in allowed_files:
            if name in files:
                seen.add(name)
        elif not (stat.S_ISDIR(mode) and name in allowed_dirs):
            raise ValueError("Application experiment contains an unplanned filesystem entry")
    if seen != files:
        raise ValueError("Application experiment inventory changed")


def replay_application_experiment(root):
    """Replay a bounded private snapshot of the exact outer-sealed source bytes.

    Streaming copies bind inner replay to the outer seal even if an attacker
    swaps a run directory during replay and restores its original inode later.
    No whole event file is eagerly loaded into memory.
    """
    from .application_comparison import evaluate_application_comparison
    root = Path(root).expanduser().absolute()
    _directory_states(root, [])
    raw, _, seal_signature = _read_regular(root / "experiment_run.json", 262144)
    seal = _json_value(raw)
    _fields(seal, {"schema_version", "operation", "files"}, "Invalid application experiment seal")
    if (type(seal["schema_version"]) is not int or seal["schema_version"] != 1
            or seal["operation"] != "application_experiment_run"
            or not isinstance(seal["files"], list) or not 2 <= len(seal["files"]) <= MAX_EXPERIMENT_FILES):
        raise ValueError("Invalid application experiment seal")
    saved, names, total = seal["files"], set(), 0
    for record in saved:
        _fields(record, {"path", "bytes", "sha256"}, "Invalid application experiment file record")
        name = record["path"]
        if (not isinstance(name, str) or not isinstance(record["sha256"], str)
                or _SHA256.fullmatch(record["sha256"]) is None or type(record["bytes"]) is not int
                or not 0 <= record["bytes"] <= MAX_EXPERIMENT_BYTES or name in names):
            raise ValueError("Invalid application experiment file binding")
        names.add(name)
        total += record["bytes"]
    if total > MAX_EXPERIMENT_BYTES or not {"experiment.json", "execution.json"} <= names:
        raise ValueError("Application experiment evidence exceeds its budget or misses its plan")
    if saved != sorted(saved, key=lambda row: row["path"]):
        raise ValueError("Invalid application experiment canonical inventory")
    # The one known plan path is verified before learning any further allowed
    # path. Untrusted seal entries cannot cause arbitrary file reads.
    expected = next(row for row in saved if row["path"] == "experiment.json")
    raw, facts, plan_signature = _read_regular(root / "experiment.json", 1024 * 1024)
    if facts != {name: expected[name] for name in ("bytes", "sha256")}:
        raise ValueError("Application experiment frozen plan changed after sealing")
    frozen, schedule, protocol, slots = _frozen_plan(raw)
    limits = _limits(slots)
    for record in saved:
        if record["path"] not in limits or record["bytes"] > limits[record["path"]]:
            raise ValueError("Application experiment contains an unplanned file")
    directory_states = _directory_states(root, slots)
    _inventory(root, slots, saved)
    signatures, observations, client_ids, gateway_ids = {}, [], set(), set()
    with tempfile.TemporaryDirectory(prefix="specpilot-application-replay-") as temporary:
        snapshot = Path(temporary)
        for record in saved:
            name = record["path"]
            facts, signature = _snapshot_regular(root / name, snapshot / name, limits[name])
            if facts != {key: record[key] for key in ("bytes", "sha256")}:
                raise ValueError("Application experiment evidence changed after sealing")
            signatures[name] = signature
        if signatures["experiment.json"] != plan_signature:
            raise ValueError("Application experiment frozen plan changed during replay")
        raw, _, _ = _read_regular(snapshot / "execution.json", limits["execution.json"])
        records = _validate_execution(_json_value(raw), slots)
        for slot, record in zip(slots, records):
            destination = snapshot / "runs" / slot["slot_id"]
            report = None
            if (destination / "run.json").exists():
                report = replay_application_run(destination)
                if report["run_id"] in client_ids:
                    raise ValueError("Application experiment reused a client run identity")
                client_ids.add(report["run_id"])
                ids = {row["gateway_request_id"] for row in report["deliveries"] if row["gateway_request_id"] is not None}
                if gateway_ids & ids:
                    raise ValueError("Application experiment reused gateway request identities")
                gateway_ids.update(ids)
            if record["status"] == "missing" and destination.exists():
                raise ValueError("A missing application experiment slot contains run evidence")
            if record["status"] == "finished" and report is None:
                raise ValueError("A finished application experiment slot is missing its client evidence")
            observations.append({"slot_id": slot["slot_id"], "status": record["status"], "report": report,
                "runtime_id": record["before"]["runtime_id"] if record["before"] is not None else None,
                "controls_verified": _controls(record, protocol["arms"][slot["arm"]], report)})
    for name, signature in signatures.items():
        _unchanged_file(root / name, signature)
    for path, signature in directory_states.items():
        _unchanged_file(path, signature)
    _unchanged_file(root / "experiment_run.json", seal_signature)
    _inventory(root, slots, saved)
    result = evaluate_application_comparison({"schema_version": 1, "schedule": schedule,
        "gate": protocol["gate"], "seed": protocol["seed"], "slots": slots}, observations)
    result.update(operation="application_experiment_report", experiment_id=frozen["experiment_id"],
        protocol=protocol, planned_slots=slots, execution=records,
        experiment_plan_sha256=next(row["sha256"] for row in saved if row["path"] == "experiment.json"),
        evidence_files=len(saved), evidence_bytes=total, deployment_hooks_used=frozen["deployment_hooks_used"],
        private_inputs_reused_by_runner=True, private_payloads_independently_attested=False,
        observed_control_scope="numeric_admission_limits_and_authenticated_tenant_mapping",
        full_deployment_configuration_attested=False, deployment_action_taken=False,
        gpu_execution_verified=False, performance_claims_allowed=False)
    return result


async def _hook(callback, *args):
    if callback is None:
        return
    result = callback(*copy.deepcopy(args))
    if not inspect.isawaitable(result):
        raise ValueError("Application experiment hooks must return awaitables")
    await result


async def run_application_experiment(plan, protocol, *, connections, output_dir,
                                     before_run=None, after_run=None):
    """Run one fixed private workload across predeclared paired deployment slots.

    Optional Python hooks own deployment lifecycle; no shell commands are
    accepted. A hook or operational failure stops new slots and leaves every
    unstarted slot visible. HTTP failures remain measured completed runs.
    Caller cancellation seals available evidence and is re-raised.
    """
    plan = validate_application_plan(plan)
    schedule = public_plan(plan)
    protocol = validate_application_protocol(protocol, schedule)
    slots = application_experiment_slots(protocol)
    connections = _connections(connections)
    aliases = _aliases(plan)
    for connection in connections.values():
        if set(connection["credentials"]) != set(aliases):
            raise ValueError("Application experiment credentials must match the fixed plan")
    for callback in (before_run, after_run):
        if callback is not None and not callable(callback):
            raise ValueError("Application experiment hooks must be async callables")
    root = Path(output_dir).expanduser().absolute()
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    (root / "runs").mkdir(mode=0o700)
    _write_new(root / "experiment.json", {"schema_version": 1, "operation": "application_experiment_plan",
        "experiment_id": str(uuid.uuid4()), "schedule": schedule, "protocol": protocol, "slots": slots,
        "deployment_hooks_used": before_run is not None or after_run is not None})
    records = [_empty_record(slot) for slot in slots]
    cancelled = None
    try:
        for slot, record in zip(slots, records):
            connection = connections[slot["arm"]]
            report = None
            stage = "before_hook_failed"
            record["status"] = "failed"
            try:
                await _hook(before_run, slot)
                record["before_hook_complete"] = True
                stage = "status_failed"
                record["before"] = await _observe_status(connection, aliases)
                if (not record["before"]["running"]
                        or record["before"]["policy"] != protocol["arms"][slot["arm"]]
                        or any(record["before"][name] != 0 for name in ("active", "queued", "live_tickets"))):
                    raise ValueError("Application experiment observed controls do not match the frozen arm")
                stage = "application_failed"
                report = await run_application(plan, base_url=connection["base_url"],
                    credentials=connection["credentials"], ca_file=connection["ca_file"],
                    output_dir=root / "runs" / slot["slot_id"])
                stage = "status_failed"
                record["after"] = await _observe_status(connection, aliases)
                record["status"] = "finished"
            except asyncio.CancelledError as exc:
                cancelled = exc
                record.update(status="interrupted", error_code="cancelled")
            except Exception:
                record["error_code"] = stage
            finally:
                try:
                    await _hook(after_run, slot, report)
                    record["after_hook_complete"] = True
                except asyncio.CancelledError as exc:
                    cancelled = exc
                    record.update(status="interrupted", error_code="cancelled")
                except Exception:
                    record.update(status="failed", error_code="after_hook_failed")
            if record["status"] != "finished":
                break
            # Check cumulative fixed-namespace evidence after every slot. The
            # complete inventory is sealed once, after execution ends.
            try:
                _records(root, slots)
            except ValueError:
                record.update(status="failed", error_code="budget_exceeded")
                break
    finally:
        _write_new(root / "execution.json", {"schema_version": 1,
            "operation": "application_experiment_execution", "slots": records})
        _write_new(root / "experiment_run.json", {"schema_version": 1,
            "operation": "application_experiment_run", "files": _records(root, slots)})
    result = replay_application_experiment(root)
    _write_new(root / "report.json", result)
    if cancelled is not None:
        raise cancelled
    return result
