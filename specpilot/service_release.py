"""Reviewable configuration candidates and bounded, observed rollout/restore.

Only admission-policy changes within one source/image identity are supported.
Private configuration bytes stay in an operator-owned binding directory. Hooks
are trusted, async deployment adapters, not commands accepted from a manifest.
Their observations are consistency evidence, not cryptographic attestation.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time
from urllib.parse import urlsplit, urlunsplit
import uuid

from .application import (_FILES, _json_value, _read_regular, _signature,
                          _unchanged_file, _write_new, replay_application_run,
                          run_application)
from .application_experiment import (_aliases, _connections, _observe_status,
    _policy, _snapshot_regular, _validate_observation, replay_application_experiment)
from .application_workload import public_plan, validate_application_plan, validate_public_plan


DEFAULT_RELEASE_LIMITS = {"activation_timeout_s": 60, "inspection_timeout_s": 10,
    "probe_timeout_s": 45, "hook_timeout_s": 10, "rollout_timeout_s": 180,
    "restore_timeout_s": 120, "candidate_ttl_s": 86400}
MAX_RELEASE_BYTES = 32 * 1024 * 1024
MAX_RELEASE_FILES = 32
_ARMS = ("baseline", "candidate")
_STAGES = ("baseline", "candidate", "restore")
_HEX32 = re.compile(r"[0-9a-f]{32}\Z")
_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_IMAGE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_ERRORS = {None, "activate_failed", "before_probe_failed", "inspect_failed",
    "status_failed", "readiness_failed", "application_failed", "canary_failed",
    "after_probe_failed", "bindings_changed", "cancelled", "timeout"}
_PROBE_FILES = {**_FILES, "run.json": 32768, "report.json": 4 * 1024 * 1024}
_RUN_FILES = {"release.json": 1024 * 1024, "execution.json": 1024 * 1024,
    **{f"probes/{stage}/{name}": min(limit, MAX_RELEASE_BYTES)
       for stage in _STAGES for name, limit in _PROBE_FILES.items()}}


class SettledActivationError(Exception):
    """A trusted adapter failed *after* all its deployment mutation work ended.

    Only raise this after draining owned subprocesses/background workers and
    establishing that none can later race a restore. Ordinary exceptions and
    timeouts deliberately do not make that guarantee. Messages are never saved.
    """

    def __init__(self, *, cancelled=False):
        if type(cancelled) is not bool:
            raise ValueError("Invalid activation cancellation flag")
        self.cancelled = cancelled
        super().__init__("Deployment activation settled without success")


def _fields(value, expected, message="Invalid service release fields"):
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError(message)


def _integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("Invalid service release numeric bound")
    return value


def _match(value, pattern):
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise ValueError("Invalid service release immutable identity")
    return value


def _path(value):
    target = Path(value).expanduser().absolute()
    if ".." in target.parts:
        raise ValueError("Service release paths must not contain parent traversal")
    return target


def _directory(path, *, private=False):
    """Check every directory component; no symlink ancestor is accepted."""
    target = _path(path)
    try:
        for component in (target, *target.parents):
            info = component.lstat()
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError("Service release directories must be regular directories")
        info = target.lstat()
        if private and (info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700):
            raise ValueError("Service release private directory must be owned and mode 0700")
    except OSError:
        raise ValueError("Service release directory could not be inspected") from None
    return target


def _read(path, maximum, *, private=False, readonly=False):
    target = _path(path)
    _directory(target.parent)
    raw, facts, signature = _read_regular(target, maximum)
    info = target.lstat()
    if _signature(info) != signature:
        raise ValueError("Service release input changed before its permission check")
    if info.st_nlink != 1:
        raise ValueError("Service release inputs cannot have multiple hard links")
    if private and stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError("Service release private input permissions are too broad")
    if readonly and stat.S_IMODE(info.st_mode) & 0o222:
        raise ValueError("Service release configuration snapshots must be read-only")
    return raw, facts, signature


def _source(value):
    _fields(value, {"git_commit", "git_tree"})
    return {key: _match(value[key], _HEX40) for key in ("git_commit", "git_tree")}


def _limits(value):
    value = DEFAULT_RELEASE_LIMITS if value is None else value
    _fields(value, DEFAULT_RELEASE_LIMITS)
    result = {}
    for key, maximum in (("activation_timeout_s", 120), ("inspection_timeout_s", 30),
        ("probe_timeout_s", 120), ("hook_timeout_s", 30), ("rollout_timeout_s", 600),
        ("restore_timeout_s", 300), ("candidate_ttl_s", 604800)):
        result[key] = _integer(value[key], 1, maximum)
    return result


def _configuration(raw):
    from .service import ServiceConfig
    config = ServiceConfig.from_dict(_json_value(raw))
    if config.access is None or config.access.mode != "bearer" or config.operational_log is None:
        raise ValueError("Service release requires authenticated managed-service configurations")
    normalized = config.as_dict()
    policy = {name: normalized[name] for name in ("max_active_requests", "max_queued_requests")}
    policy["tenants"] = [{"tenant_id": f"t{index:03d}", **{key: row[key] for key in
        ("max_active_requests", "max_queued_requests", "requests_per_minute", "burst")}}
        for index, row in enumerate(normalized["access"]["tenants"], 1)]
    invariant = copy.deepcopy(normalized)
    for key in ("max_active_requests", "max_queued_requests"):
        invariant.pop(key)
    for tenant in invariant["access"]["tenants"]:
        for key in ("max_active_requests", "max_queued_requests", "requests_per_minute", "burst"):
            tenant.pop(key)
    return _policy(policy), invariant


def _accepted(comparison_dir):
    root = _directory(comparison_dir)
    raw, facts, signature = _read(root / "experiment_run.json", 262144)
    report = replay_application_experiment(root)
    _unchanged_file(root / "experiment_run.json", signature)
    if (report.get("passed") is not True or report.get("decision") != "pass"
            or report.get("baseline_qualified") is not True or report.get("coverage_complete") is not True):
        raise ValueError("Service release requires a complete passing comparison and qualified baseline")
    return report, facts["sha256"]


def _public_receipt(value, arm, config_id, image_id, expected_raw):
    _fields(value, {"container_id", "image_id", "config_path", "config_readonly", "running"})
    container = _match(value["container_id"], _HEX64)
    if value["image_id"] != image_id or value["config_readonly"] is not True or value["running"] is not True:
        raise ValueError("Service release deployment does not match the prepared immutable identity")
    raw, _, _ = _read(value["config_path"], 262144, private=True, readonly=True)
    if raw != expected_raw:
        raise ValueError("Service release actual mounted configuration differs from its private snapshot")
    return {"arm": arm, "container_id": container, "image_id": image_id, "config_id": config_id,
            "config_readonly": True, "config_bytes_match": True, "running": True}


def _validate_receipt(value, arm, candidate):
    _fields(value, {"arm", "container_id", "image_id", "config_id", "config_readonly", "config_bytes_match", "running"})
    if (value["arm"] != arm or value["image_id"] != candidate["image_id"]
            or value["config_id"] != candidate["arms"][arm]["config_id"]
            or any(value[key] is not True for key in ("config_readonly", "config_bytes_match", "running"))):
        raise ValueError("Service release observed deployment identity is inconsistent")
    _match(value["container_id"], _HEX64)
    return value


def _manifest(value):
    _fields(value, {"schema_version", "operation", "release_id", "source", "image_id", "created_at_ns",
        "expires_at_ns", "limits", "comparison", "arms", "deployments", "scope"})
    if (type(value["schema_version"]) is not int or value["schema_version"] != 1
            or value["operation"] != "service_release_candidate"
            or value["scope"] != "same_source_image_admission_configuration"):
        raise ValueError("Unsupported service release candidate")
    _match(value["release_id"], _HEX32)
    _source(value["source"])
    _match(value["image_id"], _IMAGE)
    limits = _limits(value["limits"])
    created = _integer(value["created_at_ns"], 1, 2**63 - 1)
    _integer(value["expires_at_ns"], 1, 2**63 - 1)
    if value["expires_at_ns"] != created + limits["candidate_ttl_s"] * 1000000000:
        raise ValueError("Invalid service release expiry")
    _fields(value["comparison"], {"experiment_id", "seal_sha256", "plan_sha256"})
    try:
        if str(uuid.UUID(value["comparison"]["experiment_id"])) != value["comparison"]["experiment_id"]:
            raise ValueError
    except (ValueError, TypeError, AttributeError):
        raise ValueError("Invalid service release comparison identity") from None
    for key in ("seal_sha256", "plan_sha256"):
        _match(value["comparison"][key], _HEX64)
    _fields(value["arms"], _ARMS)
    for arm in _ARMS:
        _fields(value["arms"][arm], {"config_id", "policy"})
        _match(value["arms"][arm]["config_id"], _HEX32)
        _policy(value["arms"][arm]["policy"])
    if (value["arms"]["baseline"]["config_id"] == value["arms"]["candidate"]["config_id"]
            or value["arms"]["baseline"]["policy"] == value["arms"]["candidate"]["policy"]):
        raise ValueError("Service release must distinguish its two compared configurations")
    deployments = value["deployments"]
    if type(deployments) is not list or not 10 <= len(deployments) <= 40:
        raise ValueError("Service release needs every comparison deployment receipt")
    runtimes, containers = set(), set()
    for index, row in enumerate(deployments, 1):
        _fields(row, {"slot_id", "runtime_id", "deployment"})
        if row["slot_id"] != f"s{index:03d}":
            raise ValueError("Service release deployment slots are not canonical")
        runtime = _match(row["runtime_id"], _HEX32)
        arm = row["deployment"].get("arm") if type(row["deployment"]) is dict else None
        if arm not in _ARMS:
            raise ValueError("Invalid service release deployment arm")
        receipt = _validate_receipt(row["deployment"], arm, value)
        if runtime in runtimes or receipt["container_id"] in containers:
            raise ValueError("Service release comparison reused a deployment identity")
        runtimes.add(runtime); containers.add(receipt["container_id"])
    return copy.deepcopy(value)


def prepare_service_release(comparison_dir, output_dir, *, private_dir, configs,
                            source, image_id, deployments, limits=None):
    """Freeze a new candidate and private exact-byte configuration snapshots.

    ``deployments`` contains trusted adapter observations for every comparison
    slot. Private mount paths are read and then omitted from public receipts.
    Source/image linkage is an operator/adapter declaration, not an attestation.
    """
    _fields(configs, _ARMS)
    source, image_id, limits = _source(source), _match(image_id, _IMAGE), _limits(limits)
    destination, private = _path(output_dir), _path(private_dir)
    _directory(destination.parent); _directory(private.parent)
    if destination.is_relative_to(private) or private.is_relative_to(destination):
        raise ValueError("Public release and private binding directories must be separate")
    comparison = _path(comparison_dir)
    if any(path.is_relative_to(comparison) or comparison.is_relative_to(path)
           for path in (destination, private)):
        raise ValueError("Service release destinations must be separate from accepted comparison evidence")
    if any(path.exists() or path.is_symlink() for path in (destination, private)):
        raise ValueError("Service release destinations must both be new")
    report, seal = _accepted(comparison_dir)
    raw_configs, arms, invariants = {}, {}, []
    for arm in _ARMS:
        raw, _, _ = _read(configs[arm], 262144, private=True, readonly=True)
        policy, invariant = _configuration(raw)
        if policy != report["protocol"]["arms"][arm]:
            raise ValueError("Service release private configuration does not match its comparison arm")
        raw_configs[arm] = raw
        arms[arm] = {"config_id": uuid.uuid4().hex, "policy": policy}
        invariants.append(invariant)
    if invariants[0] != invariants[1]:
        raise ValueError("Service release configurations differ outside the compared numeric treatment")
    if type(deployments) is not list or len(deployments) != len(report["planned_slots"]):
        raise ValueError("Service release requires exactly every comparison deployment")
    rows = []
    for slot, execution, receipt in zip(report["planned_slots"], report["execution"], deployments, strict=True):
        _fields(receipt, {"slot_id", "runtime_id", "container_id", "image_id", "config_path", "config_readonly", "running"})
        if (receipt["slot_id"] != slot["slot_id"] or receipt["runtime_id"] != execution["before"]["runtime_id"]
                or receipt["runtime_id"] != execution["after"]["runtime_id"]):
            raise ValueError("Service release deployment receipt does not match its observed comparison runtime")
        arm = slot["arm"]
        row = _public_receipt({key: value for key, value in receipt.items()
            if key not in {"slot_id", "runtime_id"}}, arm, arms[arm]["config_id"], image_id, raw_configs[arm])
        rows.append({"slot_id": slot["slot_id"], "runtime_id": receipt["runtime_id"], "deployment": row})
    created = time.time_ns()
    candidate = _manifest({"schema_version": 1, "operation": "service_release_candidate", "release_id": uuid.uuid4().hex,
        "source": source, "image_id": image_id, "created_at_ns": created,
        "expires_at_ns": created + limits["candidate_ttl_s"] * 1000000000, "limits": limits,
        "comparison": {"experiment_id": report["experiment_id"], "seal_sha256": seal,
                       "plan_sha256": report["experiment_plan_sha256"]},
        "arms": arms, "deployments": rows, "scope": "same_source_image_admission_configuration"})
    private.mkdir(mode=0o700)
    records = {}
    for arm, raw in raw_configs.items():
        descriptor = os.open(private / (arm + ".json"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        records[arm] = {"config_id": arms[arm]["config_id"], "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    destination.mkdir(mode=0o700)
    _write_new(destination / "candidate.json", candidate)
    _, facts, _ = _read(destination / "candidate.json", 1024 * 1024)
    _write_new(private / "binding.json", {"schema_version": 1, "release_id": candidate["release_id"],
        "candidate_sha256": facts["sha256"], "configs": records})
    descriptor = os.open(private / "rollout.lock", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    return candidate


def _binding(private_dir, candidate, candidate_sha256):
    root = _directory(private_dir, private=True)
    raw, _, _ = _read(root / "binding.json", 16384, private=True)
    value = _json_value(raw)
    _fields(value, {"schema_version", "release_id", "candidate_sha256", "configs"})
    if (type(value["schema_version"]) is not int or value["schema_version"] != 1
            or value["release_id"] != candidate["release_id"] or value["candidate_sha256"] != candidate_sha256):
        raise ValueError("Service release private binding belongs to a different candidate")
    _fields(value["configs"], _ARMS)
    result, invariants = {}, []
    for arm in _ARMS:
        record = value["configs"][arm]
        _fields(record, {"config_id", "bytes", "sha256"})
        raw, facts, _ = _read(root / (arm + ".json"), 262144, private=True, readonly=True)
        if (facts != {key: record[key] for key in ("bytes", "sha256")}
                or record["config_id"] != candidate["arms"][arm]["config_id"]):
            raise ValueError("Service release private configuration changed after preparation")
        policy, invariant = _configuration(raw)
        if policy != candidate["arms"][arm]["policy"]:
            raise ValueError("Service release private policy differs from its public treatment")
        invariants.append(invariant); result[arm] = raw
    if invariants[0] != invariants[1]:
        raise ValueError("Service release private non-treatment fields differ")
    return result


def validate_service_release(release_dir, comparison_dir, *, private_dir=None):
    """Read-only eligibility check; no HTTP, deployment or private output."""
    root = _directory(release_dir)
    if {path.name for path in root.iterdir()} != {"candidate.json"}:
        raise ValueError("Service release candidate directory contains unknown files")
    raw, facts, signature = _read(root / "candidate.json", 1024 * 1024)
    candidate = _manifest(_json_value(raw))
    report, seal = _accepted(comparison_dir)
    if candidate["comparison"] != {"experiment_id": report["experiment_id"], "seal_sha256": seal,
                                  "plan_sha256": report["experiment_plan_sha256"]}:
        raise ValueError("Service release comparison evidence differs from its frozen binding")
    if len(candidate["deployments"]) != len(report["planned_slots"]):
        raise ValueError("Service release comparison deployment inventory differs")
    for arm in _ARMS:
        if candidate["arms"][arm]["policy"] != report["protocol"]["arms"][arm]:
            raise ValueError("Service release policy differs from its accepted comparison")
    for receipt, slot, record in zip(candidate["deployments"], report["planned_slots"], report["execution"], strict=True):
        if (receipt["slot_id"] != slot["slot_id"] or receipt["deployment"]["arm"] != slot["arm"]
                or receipt["runtime_id"] != record["before"]["runtime_id"]
                or receipt["runtime_id"] != record["after"]["runtime_id"]):
            raise ValueError("Service release deployment inventory does not match accepted observations")
    if private_dir is not None:
        _binding(private_dir, candidate, facts["sha256"])
    _unchanged_file(root / "candidate.json", signature)
    eligible = candidate["created_at_ns"] <= time.time_ns() < candidate["expires_at_ns"]
    return {"schema_version": 1, "operation": "service_release_validate", "eligible": eligible,
        "candidate": candidate, "candidate_sha256": facts["sha256"], "comparison_replayed": True,
        "private_bindings_verified": private_dir is not None, "source_image_link_attested": False,
        "private_configuration_attested": False, "deployment_action_taken": False,
        "gpu_execution_verified": False, "performance_claims_allowed": False}


@contextmanager
def _lock(private_dir):
    import fcntl
    root = _directory(private_dir, private=True)
    descriptor = os.open(root / "rollout.lock", os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(descriptor)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o600):
            raise ValueError("Service release lock must be an owned private regular file")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Service release already has an active rollout owner") from None
        yield
    finally:
        os.close(descriptor)


def _save_execution(root, value):
    """Durable action intent before each external mutation; retain all events."""
    temporary = root / "execution.pending.json"
    _write_new(temporary, value)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, root / "execution.json")
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _empty_stage(stage):
    return {"stage": stage, "arm": "candidate" if stage == "candidate" else "baseline",
        "attempted": False, "activation_started": False, "activation_completed": False,
        "activation_settled": False, "probe_started": False,
        "before_hook_complete": False, "after_hook_complete": False,
        "before": None, "after": None, "deployment_before": None, "deployment_after": None,
        "ready_before": False, "ready_after": False, "error_code": None, "finished": False}


async def _invoke(callback, *args):
    value = callback(*args)
    if not inspect.isawaitable(value):
        raise ValueError("Service release adapters must be async callables")
    return await value


async def _bounded(awaitable, seconds, deadline):
    loop = asyncio.get_running_loop()
    end = min(loop.time() + seconds, deadline)
    remaining = end - loop.time()
    if remaining <= 0:
        if inspect.iscoroutine(awaitable):
            awaitable.close()
        raise TimeoutError
    async with asyncio.timeout(remaining):
        result = await awaitable
    # A hook that swallows cancellation must not turn an elapsed bound into success.
    if loop.time() > end:
        raise TimeoutError
    return result


async def _readiness(connection):
    from .application_client import ApplicationClient
    parsed = urlsplit(connection["base_url"])
    url = urlunsplit((parsed.scheme, parsed.netloc, "/readyz", "", ""))
    async with ApplicationClient(connection["base_url"], api_key=connection["admin_token"],
                                 ca_file=connection["ca_file"]) as client:
        async with client._client.stream("GET", url, headers={"Accept-Encoding": "identity"}) as response:
            if response.status_code != 200 or response.headers.get("content-encoding", "identity").lower() != "identity":
                raise ValueError("Service release admission readiness failed")
            raw = bytearray()
            async for block in response.aiter_raw(chunk_size=4096):
                raw.extend(block)
                if len(raw) > 4096:
                    raise ValueError("Service release readiness response exceeds its bound")
    value = _json_value(bytes(raw))
    if (type(value) is not dict or value.get("status") != "ready"
            or value.get("scope") != "gateway_admission" or value.get("upstream_verified") is not False):
        raise ValueError("Service release readiness response is invalid")
    return True


def _canary_schedule(schedule, candidate):
    schedule = validate_public_plan(schedule)
    tenants = [row["tenant_id"] for row in candidate["arms"]["baseline"]["policy"]["tenants"]]
    rows = schedule["requests"]
    if (len(rows) != len(tenants) or [row["tenant_id"] for row in rows] != tenants
            or schedule["max_concurrency"] > len(rows) or any(row["arrival_s"] != 0
                or row["deadline_s"] > candidate["limits"]["probe_timeout_s"] for row in rows)):
        raise ValueError("Release canary requires one bounded zero-arrival request per compared tenant")
    return schedule


def _idle(status, policy):
    return bool(status and status["running"] and status["tenant_credentials_verified"]
        and status["policy"] == policy and status["active"] == status["queued"] == status["live_tickets"] == 0)


def _probe_pass(record, report, candidate):
    if report is None:
        return False
    before, after = record["before"], record["after"]
    policy = candidate["arms"][record["arm"]]["policy"]
    if (not _idle(before, policy) or not _idle(after, policy) or before["runtime_id"] != after["runtime_id"]
            or not record["ready_before"] or not record["ready_after"]
            or not record["before_hook_complete"] or not record["after_hook_complete"]
            or record["deployment_before"] is None or record["deployment_after"] != record["deployment_before"]):
        return False
    ids = [row["gateway_request_id"] for row in report["deliveries"]]
    if None in ids or len(ids) != len(set(ids)) or len(ids) != report["offered"]:
        return False
    if not all(report.get(name) is True for name in ("evidence_valid", "accounting_complete", "capture_complete", "all_requests_slo_passed")):
        return False
    if report["complete"] != report["good_requests"] or report["complete"] != report["offered"]:
        return False
    expected = {"requests_seen": report["offered"], "requests_completed": report["complete"], "requests_failed": 0}
    if any(after[key] - before[key] != value for key, value in expected.items()):
        return False
    for tenant in policy["tenants"]:
        alias = tenant["tenant_id"]
        for key, number in (("requests_seen", 1), ("requests_completed", 1), ("requests_failed", 0)):
            if after["tenant_counters"][alias][key] - before["tenant_counters"][alias][key] != number:
                return False
    return True


def _inventory(root):
    allowed_dirs = {"probes", *(f"probes/{stage}" for stage in _STAGES),
                    *(f"probes/{stage}/observations" for stage in _STAGES)}
    allowed_files = set(_RUN_FILES) | {"release_run.json", "report.json"}
    directories, files = {root: _signature(root.lstat())}, []
    total = 0
    def visit(directory):
        nonlocal total
        for path in directory.iterdir():
            name = path.relative_to(root).as_posix()
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode) and name in allowed_dirs:
                directories[path] = _signature(info); visit(path)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and name in allowed_files:
                total += info.st_size; files.append(name)
                if info.st_size > _RUN_FILES.get(name, 1024 * 1024):
                    raise ValueError("Service release evidence file exceeds its budget")
            else:
                raise ValueError("Service release evidence contains an unknown or non-regular path")
    visit(root)
    if len(files) > MAX_RELEASE_FILES or total > MAX_RELEASE_BYTES:
        raise ValueError("Service release evidence exceeds its fixed budget")
    return directories, sorted(name for name in files if name not in {"release_run.json", "report.json"})


def _seal(root):
    _, names = _inventory(root)
    records = []
    for name in names:
        _, facts, _ = _read(root / name, _RUN_FILES[name])
        records.append({"path": name, **facts})
    _write_new(root / "release_run.json", {"schema_version": 1, "operation": "service_release_run", "files": records})


async def run_service_release(release_dir, comparison_dir, *, private_dir, plan,
    connection, output_dir, activate, inspect_deployment, before_probe=None, after_probe=None):
    """Run one candidate attempt and, if needed, one observed baseline restore.

    ``activate(arm, snapshot_path)`` and ``inspect_deployment(arm, snapshot_path)``
    are trusted async adapters. The latter returns the actual image, container,
    mount path, read-only flag and running flag. Hooks must cooperate with
    cancellation and bound subprocesses themselves. A normal return establishes
    mutation settlement. A failed adapter must explicitly raise
    ``SettledActivationError`` after draining its mutation work to allow restore;
    an ordinary activation error/timeout leaves an unresolved deployment.
    The controller owns HTTP
    readiness, authenticated runtime/policy observations and actual canaries.
    No untrusted manifest can supply commands, callback names or filesystem paths.
    """
    if not all(callable(hook) for hook in (activate, inspect_deployment)) or any(
            hook is not None and not callable(hook) for hook in (before_probe, after_probe)):
        raise ValueError("Service release requires callable deployment adapters")
    validation = validate_service_release(release_dir, comparison_dir, private_dir=private_dir)
    if validation["eligible"] is not True:
        raise ValueError("Service release candidate is stale or not yet valid")
    candidate = validation["candidate"]
    private = _path(private_dir)
    plan = validate_application_plan(plan)
    schedule = _canary_schedule(public_plan(plan), candidate)
    connection = _connections({arm: connection for arm in _ARMS})["baseline"]
    aliases = _aliases(plan)
    if set(connection["credentials"]) != set(aliases):
        raise ValueError("Service release credentials do not cover its private canary tenants")
    root = _path(output_dir)
    _directory(root.parent)
    if any(root.is_relative_to(_path(path)) or _path(path).is_relative_to(root)
           for path in (release_dir, comparison_dir, private_dir)):
        raise ValueError("Service release run directory must be separate from its immutable inputs")
    limits = candidate["limits"]
    cancellation = None
    with _lock(private):
        # A queued caller cannot rely on the pre-lock validation or a changed binding.
        raw_configs = _binding(private, candidate, validation["candidate_sha256"])
        if not candidate["created_at_ns"] <= time.time_ns() < candidate["expires_at_ns"]:
            raise ValueError("Service release candidate expired before execution")
        root.mkdir(mode=0o700)
        (root / "probes").mkdir(mode=0o700)
        frozen = {"schema_version": 1, "operation": "service_release_execution", "run_id": uuid.uuid4().hex,
            "candidate": candidate, "candidate_sha256": validation["candidate_sha256"],
            "canary_schedule": schedule, "started_at_ns": time.time_ns()}
        _write_new(root / "release.json", frozen)
        execution = {"schema_version": 1, "events": [], "stages": [_empty_stage(stage) for stage in _STAGES],
                     "cancelled": False, "finished_at_ns": None}
        _save_execution(root, execution)
        seen_runtimes, seen_containers = set(), set()
        rollout_deadline = asyncio.get_running_loop().time() + limits["rollout_timeout_s"]

        def event(name):
            execution["events"].append({"sequence": len(execution["events"]) + 1, "event": name})
            _save_execution(root, execution)

        def check_binding(*, expiry):
            raw, facts, _ = _read(_path(release_dir) / "candidate.json", 1024 * 1024)
            if facts["sha256"] != validation["candidate_sha256"] or _json_value(raw) != candidate:
                raise ValueError("Service release candidate changed during execution")
            if _binding(private, candidate, validation["candidate_sha256"]) != raw_configs:
                raise ValueError("Service release private snapshots changed during execution")
            if expiry and not candidate["created_at_ns"] <= time.time_ns() < candidate["expires_at_ns"]:
                raise ValueError("Service release candidate expired during execution")

        async def probe(stage, deadline):
            nonlocal cancellation
            record = execution["stages"][_STAGES.index(stage)]
            arm = record["arm"]
            config_path = private / (arm + ".json")
            report = None
            operation = "bindings_changed"
            record["attempted"] = True
            try:
                check_binding(expiry=stage != "restore")
                if stage != "baseline":
                    record["activation_started"] = True
                    event(stage + "_switch_started")
                    operation = "activate_failed"
                    await _bounded(_invoke(activate, arm, config_path), limits["activation_timeout_s"], deadline)
                    record["activation_completed"] = record["activation_settled"] = True
                record["probe_started"] = True
                event(stage + "_probe_started")
                operation = "before_probe_failed"
                if before_probe is not None:
                    await _bounded(_invoke(before_probe, arm, stage, root / "probes" / stage), limits["hook_timeout_s"], deadline)
                record["before_hook_complete"] = True
                operation = "inspect_failed"
                value = await _bounded(_invoke(inspect_deployment, arm, config_path), limits["inspection_timeout_s"], deadline)
                record["deployment_before"] = _public_receipt(value, arm, candidate["arms"][arm]["config_id"], candidate["image_id"], raw_configs[arm])
                operation = "status_failed"
                record["before"] = _validate_observation(await _bounded(_observe_status(connection, aliases), limits["inspection_timeout_s"], deadline))
                if not _idle(record["before"], candidate["arms"][arm]["policy"]):
                    raise ValueError("Service release starting controls are not idle and matched")
                runtime, container = record["before"]["runtime_id"], record["deployment_before"]["container_id"]
                if runtime in seen_runtimes or container in seen_containers:
                    raise ValueError("Service release switch did not produce a fresh deployment lifetime")
                seen_runtimes.add(runtime); seen_containers.add(container)
                operation = "readiness_failed"
                record["ready_before"] = await _bounded(_readiness(connection), limits["inspection_timeout_s"], deadline)
                operation = "application_failed"
                await _bounded(run_application(plan, base_url=connection["base_url"], credentials=connection["credentials"],
                    ca_file=connection["ca_file"], output_dir=root / "probes" / stage), limits["probe_timeout_s"], deadline)
                report = replay_application_run(root / "probes" / stage)
                operation = "after_probe_failed"
                if after_probe is not None:
                    await _bounded(_invoke(after_probe, arm, stage, copy.deepcopy(report)), limits["hook_timeout_s"], deadline)
                record["after_hook_complete"] = True
                operation = "status_failed"
                record["after"] = _validate_observation(await _bounded(_observe_status(connection, aliases), limits["inspection_timeout_s"], deadline))
                operation = "readiness_failed"
                record["ready_after"] = await _bounded(_readiness(connection), limits["inspection_timeout_s"], deadline)
                operation = "inspect_failed"
                value = await _bounded(_invoke(inspect_deployment, arm, config_path), limits["inspection_timeout_s"], deadline)
                record["deployment_after"] = _public_receipt(value, arm, candidate["arms"][arm]["config_id"], candidate["image_id"], raw_configs[arm])
                operation = "bindings_changed"
                check_binding(expiry=stage != "restore")
                operation = "canary_failed"
                if not _probe_pass(record, report, candidate):
                    raise ValueError("Service release actual canary did not satisfy its fixed gate")
                record["finished"] = True
            except SettledActivationError as exc:
                if operation == "activate_failed":
                    record["activation_settled"] = True
                record["error_code"] = "cancelled" if exc.cancelled else operation
                if exc.cancelled:
                    cancellation = asyncio.CancelledError(); execution["cancelled"] = True
            except asyncio.CancelledError as exc:
                cancellation = exc; execution["cancelled"] = True; record["error_code"] = "cancelled"
            except TimeoutError:
                record["error_code"] = "timeout"
            except Exception:
                record["error_code"] = operation
            event(stage + ("_verified" if record["finished"] else "_failed"))
            return record["finished"]

        try:
            if await probe("baseline", rollout_deadline):
                if not await probe("candidate", rollout_deadline):
                    # A failed activation may already have changed the deployment.
                    # Recovery gets an independent finite budget, including after cancellation.
                    if execution["stages"][1]["activation_settled"]:
                        await probe("restore", asyncio.get_running_loop().time() + limits["restore_timeout_s"])
        finally:
            execution["finished_at_ns"] = time.time_ns()
            _save_execution(root, execution)
            _seal(root)
        result = replay_service_release(root)
        _write_new(root / "report.json", result)
    if cancellation is not None:
        raise cancellation
    return result


def _validate_execution(value, candidate, reports):
    _fields(value, {"schema_version", "events", "stages", "cancelled", "finished_at_ns"})
    if type(value["schema_version"]) is not int or value["schema_version"] != 1 or type(value["cancelled"]) is not bool:
        raise ValueError("Invalid service release execution version or cancellation flag")
    _integer(value["finished_at_ns"], 1, 2**63 - 1)
    if type(value["stages"]) is not list or len(value["stages"]) != 3:
        raise ValueError("Invalid service release stage inventory")
    expected_events, good, runtimes, containers = [], {}, set(), set()
    for stage, record in zip(_STAGES, value["stages"], strict=True):
        _fields(record, _empty_stage(stage))
        if record["stage"] != stage or record["arm"] != ("candidate" if stage == "candidate" else "baseline"):
            raise ValueError("Invalid service release stage order")
        for name in ("attempted", "activation_started", "activation_completed", "activation_settled", "probe_started", "before_hook_complete",
                     "after_hook_complete", "ready_before", "ready_after", "finished"):
            if type(record[name]) is not bool:
                raise ValueError("Invalid service release stage flag")
        if (record["error_code"] is not None and type(record["error_code"]) is not str) or record["error_code"] not in _ERRORS:
            raise ValueError("Invalid service release error code")
        if not record["attempted"]:
            if record != _empty_stage(stage) or reports[stage] is not None:
                raise ValueError("An unattempted service release stage contains evidence")
            good[stage] = False
            continue
        if stage == "baseline" and (record["activation_started"] or record["activation_completed"] or record["activation_settled"]):
            raise ValueError("Baseline preflight must not activate a deployment")
        if record["activation_started"]:
            expected_events.append(stage + "_switch_started")
        if record["activation_completed"] and not record["activation_started"]:
            raise ValueError("Service release activation completion lacks an attempt")
        if record["activation_settled"] and not record["activation_started"]:
            raise ValueError("Service release activation settlement lacks an attempt")
        if record["activation_completed"] and not record["activation_settled"]:
            raise ValueError("Service release activation completion lacks settlement")
        if record["probe_started"]:
            if stage != "baseline" and not record["activation_completed"]:
                raise ValueError("Service release probe preceded activation completion")
            expected_events.append(stage + "_probe_started")
        dependencies = ((record["before_hook_complete"], record["probe_started"]),
            (record["deployment_before"] is not None, record["before_hook_complete"]),
            (record["before"] is not None, record["deployment_before"] is not None),
            (record["ready_before"], record["before"] is not None),
            (reports[stage] is not None, record["ready_before"]),
            (record["after_hook_complete"], reports[stage] is not None),
            (record["after"] is not None, record["after_hook_complete"]),
            (record["ready_after"], record["after"] is not None),
            (record["deployment_after"] is not None, record["ready_after"]))
        if any(observed and not prerequisite for observed, prerequisite in dependencies):
            raise ValueError("Service release observations precede their required actions")
        for key in ("before", "after"):
            _validate_observation(record[key])
        for key in ("deployment_before", "deployment_after"):
            if record[key] is not None:
                _validate_receipt(record[key], record["arm"], candidate)
        if record["before"] is not None:
            runtime = record["before"]["runtime_id"]
            if runtime in runtimes:
                # A failed freshness observation is retained, but never qualifies.
                if record["finished"]:
                    raise ValueError("Service release reused a runtime identity")
            runtimes.add(runtime)
        if record["deployment_before"] is not None:
            container = record["deployment_before"]["container_id"]
            if container in containers and record["finished"]:
                raise ValueError("Service release reused a container identity")
            containers.add(container)
        passed = _probe_pass(record, reports[stage], candidate)
        good[stage] = bool(record["finished"] and record["probe_started"]
            and (stage == "baseline" or record["activation_completed"])
            and record["error_code"] is None and passed)
        if record["finished"] and not good[stage]:
            raise ValueError("Service release success lacks observed canary and identity evidence")
        if not record["finished"] and record["error_code"] is None:
            raise ValueError("Service release failed stage lacks a bounded reason")
        expected_events.append(stage + ("_verified" if record["finished"] else "_failed"))
    baseline, candidate_stage, restore = value["stages"]
    if not baseline["attempted"]:
        raise ValueError("Service release lacks its baseline preflight")
    if candidate_stage["attempted"] != good["baseline"]:
        raise ValueError("Service release candidate attempt is not justified by its baseline gate")
    need_restore = candidate_stage["activation_settled"] and not good["candidate"]
    if restore["attempted"] != need_restore or (restore["attempted"] and not restore["activation_started"]
                                               and restore["error_code"] != "bindings_changed"):
        raise ValueError("Service release restore does not match its failed candidate attempt")
    if value["events"] != [{"sequence": index, "event": name} for index, name in enumerate(expected_events, 1)]:
        raise ValueError("Service release transition log is missing or reordered")
    if value["cancelled"] != any(row["error_code"] == "cancelled" for row in value["stages"]):
        raise ValueError("Service release cancellation evidence disagrees")
    if good["candidate"]:
        return "promoted"
    if good["restore"]:
        return "restored"
    return "unresolved" if candidate_stage["activation_started"] else "blocked"


def replay_service_release(root):
    """Recompute one sealed rollout from an exact bounded snapshot of its bytes.

    The accepted comparison is identified by its immutable seal; requalifying
    it requires ``validate_service_release`` and its original comparison files.
    Stored derived report.json files are never trusted as metric truth.
    """
    root = _directory(root)
    directories, names = _inventory(root)
    raw, _, seal_signature = _read(root / "release_run.json", 262144)
    seal = _json_value(raw)
    _fields(seal, {"schema_version", "operation", "files"})
    if type(seal["schema_version"]) is not int or seal["schema_version"] != 1 or seal["operation"] != "service_release_run":
        raise ValueError("Invalid service release evidence seal")
    records = seal["files"]
    if type(records) is not list or not 2 <= len(records) <= MAX_RELEASE_FILES:
        raise ValueError("Invalid service release evidence inventory")
    bound_names, total = [], 0
    for record in records:
        _fields(record, {"path", "bytes", "sha256"})
        name = record["path"]
        if type(name) is not str or name not in _RUN_FILES:
            raise ValueError("Service release seal contains an unplanned path")
        _match(record["sha256"], _HEX64)
        total += _integer(record["bytes"], 0, _RUN_FILES[name])
        bound_names.append(name)
    if (bound_names != names or len(set(bound_names)) != len(bound_names)
            or not {"release.json", "execution.json"} <= set(names) or total > MAX_RELEASE_BYTES):
        raise ValueError("Service release seal differs from its bounded inventory")
    signatures, reports = {}, {stage: None for stage in _STAGES}
    with tempfile.TemporaryDirectory(prefix="specpilot-release-replay-") as temporary:
        snapshot = Path(temporary)
        for record in records:
            name = record["path"]
            facts, signature = _snapshot_regular(root / name, snapshot / name, _RUN_FILES[name])
            if facts != {key: record[key] for key in ("bytes", "sha256")}:
                raise ValueError("Service release evidence changed after sealing")
            signatures[name] = signature
        raw, _, _ = _read(snapshot / "release.json", 1024 * 1024)
        frozen = _json_value(raw)
        _fields(frozen, {"schema_version", "operation", "run_id", "candidate", "candidate_sha256", "canary_schedule", "started_at_ns"})
        if type(frozen["schema_version"]) is not int or frozen["schema_version"] != 1 or frozen["operation"] != "service_release_execution":
            raise ValueError("Invalid frozen service release execution")
        _match(frozen["run_id"], _HEX32); _match(frozen["candidate_sha256"], _HEX64)
        candidate = _manifest(frozen["candidate"])
        candidate_bytes = (json.dumps(candidate, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
        if hashlib.sha256(candidate_bytes).hexdigest() != frozen["candidate_sha256"]:
            raise ValueError("Service release candidate fingerprint does not bind the frozen manifest")
        started = _integer(frozen["started_at_ns"], 1, 2**63 - 1)
        if not candidate["created_at_ns"] <= started < candidate["expires_at_ns"]:
            raise ValueError("Service release started outside its candidate validity period")
        schedule = _canary_schedule(frozen["canary_schedule"], candidate)
        client_ids, gateway_ids = set(), set()
        for stage in _STAGES:
            destination = snapshot / "probes" / stage
            if (destination / "run.json").exists():
                report = replay_application_run(destination)
                raw, _, _ = _read(destination / "plan.json", 1024 * 1024)
                if _json_value(raw) != schedule:
                    raise ValueError("Service release canary schedule changed between stages")
                ids = {row["gateway_request_id"] for row in report["deliveries"] if row["gateway_request_id"] is not None}
                if report["run_id"] in client_ids or gateway_ids & ids:
                    raise ValueError("Service release reused canary client or gateway identities")
                client_ids.add(report["run_id"]); gateway_ids.update(ids); reports[stage] = report
        raw, _, _ = _read(snapshot / "execution.json", 1024 * 1024)
        execution = _json_value(raw)
        outcome = _validate_execution(execution, candidate, reports)
        for stage, record in zip(_STAGES, execution["stages"], strict=True):
            if not record["attempted"] and any(name.startswith(f"probes/{stage}/") for name in names):
                raise ValueError("An unattempted service release stage contains retained files")
        if execution["finished_at_ns"] < started:
            raise ValueError("Service release completion predates its start")
    for name, signature in signatures.items():
        _unchanged_file(root / name, signature)
    for path, signature in directories.items():
        _unchanged_file(path, signature)
    _unchanged_file(root / "release_run.json", seal_signature)
    if _inventory(root)[1] != names:
        raise ValueError("Service release inventory changed during replay")
    planned_canaries = len(schedule["requests"]) * sum(row["attempted"] for row in execution["stages"])
    observed_canaries = sum(report["offered"] for report in reports.values() if report is not None)
    return {"schema_version": 1, "operation": "service_release_report", "run_id": frozen["run_id"],
        "release_id": candidate["release_id"], "outcome": outcome, "passed": outcome == "promoted",
        "recovery_verified": outcome == "restored", "candidate_rejected": outcome in {"restored", "unresolved"},
        "deployment_action_taken": execution["stages"][1]["activation_started"],
        "restore_attempted": execution["stages"][2]["activation_started"], "cancelled": execution["cancelled"],
        "candidate": candidate, "execution": execution, "probes": reports,
        "canary_planned": planned_canaries, "canary_offered": planned_canaries,
        "canary_observed_offered": observed_canaries, "canary_missing": planned_canaries - observed_canaries,
        "canary_completed": sum(report["complete"] for report in reports.values() if report is not None),
        "evidence_files": len(records), "evidence_bytes": total,
        "comparison_replayed_during_execution": True, "comparison_replayed_by_this_report": False,
        "adapter_observations_attested": False, "source_image_link_attested": False,
        "private_configuration_attested": False, "private_payloads_attested": False,
        "lock_scope": "one_operator_owned_private_binding_directory",
        "time_budget_independently_replayed": False,
        "time_budget_scope": "cooperative_controller_deadlines_and_adapter_owned_cleanup",
        "readiness_scope": "gateway_admission_plus_bounded_application_canaries",
        "production_capacity_established": False, "gpu_execution_verified": False,
        "performance_claims_allowed": False}
