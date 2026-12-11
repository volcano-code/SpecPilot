"""Bounded private response capture tied to frozen application inputs.

Only the optional explicitly private bundle contains text. Public summaries
contain fixed enums and counts. Capture reuses the existing HTTP/SSE runner;
replay derives terminal facts from its journal rather than saved summaries.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import os
from pathlib import Path
import stat
import tempfile

from .application import (_json_value, _read_regular, _signature, _unchanged_file,
                          _write_new, replay_application_run, run_application)
from .application_dataset import (_canonical, _read_private,
                                  validate_application_dataset)
from .application_workload import public_plan, validate_application_plan
from .observability import replay_observations


_MIB = 1024 * 1024
_DATASET_FILES = {"manifest.json": _MIB, "plan.json": 16 * _MIB,
                  "labels.json": 64 * _MIB, "records.jsonl": 64 * _MIB}
_TRANSPORT_FILES = {"plan.json": _MIB, "delivery.json": _MIB,
    "observations/journal.json": 32768, "observations/events.jsonl": 64 * _MIB,
    "run.json": 32768, "report.json": 16 * _MIB}
_FILE_LIMITS = {**{"dataset/" + k: v for k, v in _DATASET_FILES.items()},
                **{"transport/" + k: v for k, v in _TRANSPORT_FILES.items()},
                "responses.json": 49 * _MIB}
_MAX_BUNDLE_BYTES = 320 * _MIB
_RESPONSE_FIELDS = {"request_id", "outcome", "finish_reason", "capture_complete", "text",
    "observed_bytes", "retained_bytes", "limit_exceeded", "completion_tokens", "attempted",
    "done_received"}
_DEFAULT_LIMITS = {"max_response_bytes": 65536, "max_total_response_bytes": 8 * _MIB}


def _fields(value, names):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError("Invalid private application output fields")


def _limits(value, count):
    value = dict(_DEFAULT_LIMITS) if value is None else value
    _fields(value, _DEFAULT_LIMITS)
    for key, maximum in (("max_response_bytes", 262144), ("max_total_response_bytes", 8 * _MIB)):
        if type(value[key]) is not int or not 1 <= value[key] <= maximum:
            raise ValueError("Invalid private response byte limits")
    # Reserve each request's allowance before traffic, so faster responses
    # cannot consume a slower request's share of the total budget.
    if count * value["max_response_bytes"] > value["max_total_response_bytes"]:
        raise ValueError("Response budget must reserve every offered request's full allowance")
    return dict(value)


def _write_bytes(path, data, maximum):
    if len(data) > maximum:
        raise ValueError("Private application output exceeds its serialized byte budget")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)


def _private_layout(root, files):
    """Check the exact namespace and remember directory identities."""
    root = Path(root)
    directories = {"."}
    for name in files:
        parent = Path(name).parent
        while str(parent) != ".":
            directories.add(parent.as_posix())
            parent = parent.parent
    signatures, actual = {}, set()
    try:
        for path in (root, *root.rglob("*")):
            relative = "." if path == root else path.relative_to(root).as_posix()
            value = path.lstat()
            if os.name == "posix" and stat.S_IMODE(value.st_mode) & 0o077:
                raise ValueError("Private application output must not be group/world accessible")
            if relative in directories:
                if not stat.S_ISDIR(value.st_mode):
                    raise ValueError("Private application output directories must be regular")
                signatures[relative] = _signature(value)
            elif relative in files and stat.S_ISREG(value.st_mode):
                actual.add(relative)
            else:
                raise ValueError("Unexpected private application output entry")
        if actual != set(files) or set(signatures) != directories:
            raise ValueError("Private application output inventory is incomplete")
    except OSError:
        raise ValueError("Private application output directory could not be inspected") from None
    return signatures


def _check_directories(root, signatures):
    for name, signature in signatures.items():
        _unchanged_file(Path(root) / name, signature)


def _restrict_owned_transport(root):
    # The legacy runner's public journals may be mode 0644. Their newly owned
    # parent is already 0700; restrict the embedded files as well before sealing
    # a self-contained private collection. Never alter a caller's source files.
    for directory in (root, root / "observations"):
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise ValueError("Private transport directory is not regular")
        os.chmod(directory, 0o700, follow_symlinks=False)
    for name in _TRANSPORT_FILES:
        target = root / name
        if not stat.S_ISREG(target.lstat().st_mode):
            raise ValueError("Private transport file is not regular")
        fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)


def _copy_dataset(source, destination, *, allow_fixture):
    """Copy stable original bytes, then validate only our owned snapshot."""
    source, destination = Path(source), Path(destination)
    signatures = _private_layout(source, _DATASET_FILES)
    destination.mkdir(mode=0o700)
    records, identities = {}, {}
    for name, maximum in _DATASET_FILES.items():
        raw, digest, identity = _read_private(source / name, maximum)
        _write_bytes(destination / name, raw, maximum)
        records[name], identities[name] = digest, identity
    for name, identity in identities.items():
        _unchanged_file(source / name, identity)
    _check_directories(source, signatures)
    summary = validate_application_dataset(destination, allow_fixture=allow_fixture)
    if not summary["plan_ready"]:
        raise ValueError("Private output collection requires a nonempty prepared dataset")
    return records["manifest.json"]["sha256"]


def _inputs(root, *, allow_fixture):
    dataset = root / "dataset"
    summary = validate_application_dataset(dataset, allow_fixture=allow_fixture)
    if not summary["plan_ready"]:
        raise ValueError("Private output collection requires a nonempty prepared dataset")
    plan = validate_application_plan(_json_value(_read_private(dataset / "plan.json", 16 * _MIB)[0]))
    labels = _json_value(_read_private(dataset / "labels.json", 64 * _MIB)[0])["records"]
    from .application_quality import validate_quality_inputs
    validate_quality_inputs(plan, labels)
    return plan, labels, summary


def _journal_facts(schedule, journal):
    if journal.get("valid") is not True or journal.get("producer") != "application_client":
        raise ValueError("Private output collection requires valid application-client observations")
    indexed = {row["request_id"]: row for row in journal["requests"]}
    expected_ids = {row["request_id"] for row in schedule["requests"]}
    if set(indexed) != expected_ids or len(indexed) != len(journal["requests"]):
        raise ValueError("Private output journal does not cover the frozen offered plan")
    facts = []
    for row in schedule["requests"]:
        observed = indexed[row["request_id"]]
        attempts = observed["attempts"]
        if len(attempts) > 1 or (attempts and observed["outcome"] is None):
            raise ValueError("Private output evidence has unexpected attempts or missing terminals")
        attempt = attempts[0] if attempts else {}
        facts.append({"request_id": row["request_id"],
            "outcome": observed["outcome"] or "not_started",
            "finish_reason": attempt.get("finish_reason"),
            "observed_bytes": attempt.get("content_bytes", 0),
            "completion_tokens": attempt.get("completion_tokens"),
            "attempted": bool(attempts), "done_received": attempt.get("done_observed", False)})
    return facts


def _response_rows(facts, buffers, limited):
    rows = []
    for fact in facts:
        identifier = fact["request_id"]
        text = bytes(buffers[identifier]).decode("utf-8")
        size = len(buffers[identifier])
        complete = bool(fact["outcome"] == "completed" and fact["done_received"]
            and fact["finish_reason"] in {"stop", "length"}
            and size == fact["observed_bytes"] and not limited[identifier])
        rows.append({**fact, "text": text, "retained_bytes": size,
                     "limit_exceeded": limited[identifier], "capture_complete": complete})
    return rows


def _summary(rows, dataset_summary, transport, limits):
    status = Counter(row["outcome"] for row in rows)
    return {"schema_version": 1, "operation": "application_outputs_report", "evidence_valid": True,
        "run_completed": transport["capture_complete"],
        "accounting_complete": transport["accounting_complete"],
        "offered": len(rows), "attempted": sum(row["attempted"] for row in rows),
        "status_counts": dict(sorted(status.items())),
        "captured_complete": sum(row["capture_complete"] for row in rows),
        "finished_stop": sum(row["capture_complete"] and row["finish_reason"] == "stop" for row in rows),
        "truncated": sum(row["finish_reason"] == "length" for row in rows),
        "response_limit_exceeded": sum(row["limit_exceeded"] for row in rows),
        "partial_text_requests": sum(bool(row["retained_bytes"]) and not row["capture_complete"] for row in rows),
        "observed_bytes": sum(row["observed_bytes"] for row in rows),
        "retained_bytes": sum(row["retained_bytes"] for row in rows), "limits": limits,
        "contains_fixture_data": dataset_summary["contains_fixture_data"],
        "private_text_saved": True, "public_content_included": False,
        "scope": "private_text_bound_to_local_dataset_and_http_observations",
        "remote_service_identity_verified": False, "serving_template_verified": False,
        "real_model_execution_verified": False, "gpu_validated": False,
        "performance_claims_allowed": False}


def _load_snapshot(root, manifest, *, allow_fixture):
    plan, labels, dataset_summary = _inputs(root, allow_fixture=allow_fixture)
    limits = _limits(manifest["limits"], len(plan["requests"]))
    if hashlib.sha256((root / "dataset/manifest.json").read_bytes()).hexdigest() != manifest["dataset_manifest_sha256"]:
        raise ValueError("Private dataset identity differs from the frozen collection identity")
    transport = replay_application_run(root / "transport")
    if transport.get("evidence_valid") is not True:
        raise ValueError("Private output transport evidence is invalid")
    schedule = public_plan(plan)
    if _canonical(_json_value((root / "transport/plan.json").read_bytes())) != _canonical(schedule):
        raise ValueError("Private output transport schedule differs from its frozen input")
    if type(manifest["run_completed"]) is not bool or manifest["run_completed"] != transport["capture_complete"]:
        raise ValueError("Private output run-completion declaration differs from observed evidence")
    journal = replay_observations(root / "transport/observations", max_bytes=64 * _MIB,
                                  max_events=100000, max_requests=1000)
    facts = _journal_facts(schedule, journal)
    value = _json_value((root / "responses.json").read_bytes())
    _fields(value, {"schema_version", "records"})
    if (type(value["schema_version"]) is not int or value["schema_version"] != 1
            or not isinstance(value["records"], list) or len(value["records"]) != len(facts)):
        raise ValueError("Private responses do not cover the frozen offered plan")
    rows = value["records"]
    total = 0
    for row, fact in zip(rows, facts):
        _fields(row, _RESPONSE_FIELDS)
        if _canonical({key: row[key] for key in fact}) != _canonical(fact):
            raise ValueError("Private response facts disagree with observed transport evidence")
        if (not isinstance(row["text"], str) or type(row["retained_bytes"]) is not int
                or type(row["limit_exceeded"]) is not bool or type(row["capture_complete"]) is not bool):
            raise ValueError("Invalid private response fields")
        try:
            size = len(row["text"].encode("utf-8"))
        except UnicodeError:
            raise ValueError("Invalid private response text encoding") from None
        if not 0 <= size == row["retained_bytes"] <= min(limits["max_response_bytes"], fact["observed_bytes"]):
            raise ValueError("Private response byte accounting is inconsistent")
        if row["limit_exceeded"] and (fact["observed_bytes"] <= limits["max_response_bytes"]
                                      or fact["outcome"] != "internal_error"):
            raise ValueError("Private response limit declaration is inconsistent")
        complete = bool(fact["outcome"] == "completed" and fact["done_received"]
            and fact["finish_reason"] in {"stop", "length"}
            and size == fact["observed_bytes"] and not row["limit_exceeded"])
        if row["capture_complete"] != complete or (fact["outcome"] == "completed" and not complete):
            raise ValueError("Private response completeness differs from transport and stored bytes")
        total += size
    if total > limits["max_total_response_bytes"]:
        raise ValueError("Private response total byte budget exceeded")
    return {"plan": plan, "labels": labels, "responses": rows,
            "summary": _summary(rows, dataset_summary, transport, limits)}


def load_application_outputs(run_dir, *, allow_fixture=False):
    """Verify into an owned private snapshot and return detached private values.

    The returned plan, labels, responses and capture hash are private. Only the
    nested summary is suitable for normal command output. Hashes establish byte
    consistency, not signed provenance or proof of the remote model's identity.
    """
    root = Path(run_dir).expanduser().absolute()
    signatures = _private_layout(root, {*_FILE_LIMITS, "capture.json"})
    raw, digest, manifest_identity = _read_private(root / "capture.json", 32768)
    manifest = _json_value(raw)
    _fields(manifest, {"schema_version", "kind", "limits", "dataset_manifest_sha256", "run_completed", "files"})
    if (type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
            or manifest["kind"] != "private_application_outputs"
            or not isinstance(manifest["files"], dict) or set(manifest["files"]) != set(_FILE_LIMITS)):
        raise ValueError("Invalid private application output identity")
    total, identities = 0, {}
    with tempfile.TemporaryDirectory(prefix="specpilot-output-review-") as temporary:
        snapshot = Path(temporary)
        for name, maximum in _FILE_LIMITS.items():
            data, record, identity = _read_private(root / name, maximum)
            if _canonical(record) != _canonical(manifest["files"][name]):
                raise ValueError("Private output evidence changed after collection")
            total += len(data)
            if total > _MAX_BUNDLE_BYTES:
                raise ValueError("Private output bundle exceeds its total byte budget")
            _write_bytes(snapshot / name, data, maximum)
            identities[name] = identity
        for name, identity in identities.items():
            _unchanged_file(root / name, identity)
        _unchanged_file(root / "capture.json", manifest_identity)
        _check_directories(root, signatures)
        result = _load_snapshot(snapshot, manifest, allow_fixture=allow_fixture)
    result["capture_sha256"] = digest["sha256"]
    return result


def replay_application_outputs(run_dir, *, allow_fixture=False):
    return load_application_outputs(run_dir, allow_fixture=allow_fixture)["summary"]


async def collect_application_outputs(dataset_dir, *, base_url, credentials, output_dir,
                                      ca_file=None, limits=None, allow_fixture=False):
    """Freeze a private dataset before HTTP and retain every offered outcome.

    One response reaching its fixed byte limit aborts that request and retains
    its earlier prefix with an explicit limit flag. There are no retries. Caller
    cancellation preserves observed partial evidence when it can be sealed,
    then propagates cancellation. An unsealed interrupted directory is not valid
    replay evidence and cannot be resumed or overwritten by this command.
    """
    source = Path(dataset_dir).expanduser().absolute()
    root = Path(output_dir).expanduser().absolute()
    if source.resolve() == root.resolve() or source.resolve() in root.resolve().parents:
        raise ValueError("Private output must use a new directory outside its source dataset")
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    dataset_digest = _copy_dataset(source, root / "dataset", allow_fixture=allow_fixture)
    plan, _, _ = _inputs(root, allow_fixture=allow_fixture)
    policy = _limits(limits, len(plan["requests"]))
    schedule = public_plan(plan)
    buffers = {row["request_id"]: bytearray() for row in schedule["requests"]}
    limited = {key: False for key in buffers}

    async def sink(identifier, text):
        data = text.encode("utf-8")
        if len(buffers[identifier]) + len(data) > policy["max_response_bytes"]:
            limited[identifier] = True
            raise RuntimeError("Private response byte limit exceeded")
        buffers[identifier].extend(data)

    try:
        await run_application(plan, base_url=base_url, credentials=credentials,
            output_dir=root / "transport", ca_file=ca_file, on_content=sink)
    finally:
        # The existing runner closes its journal before propagating cancellation.
        # A recorder/storage failure may leave no valid run; never invent one.
        if (root / "transport/run.json").is_file():
            _restrict_owned_transport(root / "transport")
            transport = replay_application_run(root / "transport")
            journal = replay_observations(root / "transport/observations", max_bytes=64 * _MIB,
                                          max_events=100000, max_requests=1000)
            rows = _response_rows(_journal_facts(schedule, journal), buffers, limited)
            _write_bytes(root / "responses.json", _canonical({"schema_version": 1, "records": rows}),
                         _FILE_LIMITS["responses.json"])
            files, total = {}, 0
            for name, maximum in _FILE_LIMITS.items():
                _, record, _ = _read_private(root / name, maximum)
                files[name] = record
                total += record["bytes"]
            if total > _MAX_BUNDLE_BYTES:
                raise ValueError("Private output bundle exceeds its total byte budget")
            _write_new(root / "capture.json", {"schema_version": 1, "kind": "private_application_outputs",
                "limits": policy, "dataset_manifest_sha256": dataset_digest,
                "run_completed": transport["capture_complete"], "files": files})
    return replay_application_outputs(root, allow_fixture=allow_fixture)


def report_application_quality(run_dir, *, allow_fixture=False, private_output=None):
    """Recompute quality from verified private inputs; never trust saved scores."""
    from .application_quality import QUALITY_PROTOCOL, score_application_quality
    loaded = load_application_outputs(run_dir, allow_fixture=allow_fixture)
    scored = score_application_quality(loaded["plan"], loaded["labels"], loaded["responses"])
    summary = {**scored["summary"], "operation": "application_quality_report",
               "capture": loaded["summary"], "contains_fixture_data": loaded["summary"]["contains_fixture_data"]}
    if private_output is not None:
        target = Path(private_output).expanduser().absolute()
        source = Path(run_dir).expanduser().absolute().resolve()
        if target.resolve() == source or source in target.resolve().parents:
            raise ValueError("Private quality report must be outside the sealed collection")
        data = {"schema_version": 1, "kind": "private_application_quality",
                "capture_sha256": loaded["capture_sha256"], "quality_protocol": QUALITY_PROTOCOL,
                "summary": summary, "records": scored["records"]}
        _write_bytes(target, _canonical(data), 2 * _MIB)
    return summary
