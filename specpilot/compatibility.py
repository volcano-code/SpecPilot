"""CPU-only contracts for candidate serving profiles.

These contracts describe a deployment, not an engine adapter or a hardware
certification.  In particular, they do not relax the v0.5.22 worker bridge's
separate version/source guards.  Installed distribution metadata is declared
provenance: matching it does not verify source-file integrity, execute kernels,
or establish model correctness or performance.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
from importlib import metadata
import json
from pathlib import Path
import re
import sys
from typing import Any

from .rounds import strict_json_loads

SCHEMA_VERSION = 2
_REVISION = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_TOKEN = re.compile(r"[a-z][a-z0-9_-]*\Z")
_VERSION = re.compile(
    r"(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*"
    r"(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?"
    r"(?:\+[a-z0-9]+(?:[._-][a-z0-9]+)*)?\Z")
_FIELDS = {"schema_version", "profile_id", "status", "engine", "model", "python",
           "packages", "method", "hardware", "execution"}


def _object(value: Any, field: str, fields: set[str] | None = None) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    if fields is not None and set(value) != fields:
        missing, unknown = fields - value.keys(), value.keys() - fields
        raise ValueError(f"{field}: missing fields {sorted(missing)}; unknown fields {sorted(map(str, unknown))}")
    return value


def _text(value: Any, field: str) -> str:
    if (not isinstance(value, str) or not value or value != value.strip()
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ValueError(f"{field} must be nonempty text without surrounding whitespace or controls")
    return value


def _integer(value: Any, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _revision(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _REVISION.fullmatch(value):
        raise ValueError(f"{field} must be an immutable 40- or 64-hex revision")
    return value.lower()


def _version(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _VERSION.fullmatch(value):
        raise ValueError(f"{field} must be a concrete version, not a range or floating tag")
    return value


def _repo(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _REPO.fullmatch(value):
        raise ValueError(f"{field} must be an owner/repository identifier")
    return value


def _token(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _TOKEN.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase identifier")
    return value


def _version_tuple(value: Any, field: str, length: int) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{field} must contain {length} integers")
    for index, number in enumerate(value):
        _integer(number, f"{field}[{index}]")
    return tuple(value)


def _model(value: Any, field: str, *, quantization: bool = False) -> dict:
    fields = {"repo", "revision"} | ({"quantization"} if quantization else set())
    result = deepcopy(_object(value, field, fields))
    _repo(result["repo"], f"{field}.repo")
    result["revision"] = _revision(result["revision"], f"{field}.revision")
    if quantization:
        _token(result["quantization"], f"{field}.quantization")
    return result


def _method(value: Any) -> dict:
    result = deepcopy(_object(value, "method", {"name", "parameters", "draft_model"}))
    name = _token(result["name"], "method.name")
    schemas = {"target_only": set(),
               "mtp": {"algorithm", "num_steps", "topk", "num_draft_tokens"},
               "eagle3": {"algorithm", "num_steps", "topk", "num_draft_tokens"},
               "dspark": {"gamma"}, "dflash": {"block_size"}}
    if name not in schemas:
        raise ValueError(f"Unsupported method.name: {name}")
    parameters = _object(result["parameters"], "method.parameters", schemas[name])
    if name in {"target_only", "mtp"}:
        if result["draft_model"] is not None:
            raise ValueError(f"{name} requires draft_model=null (MTP uses the target checkpoint)")
    else:
        result["draft_model"] = _model(result["draft_model"], "method.draft_model")
    if name in {"mtp", "eagle3"}:
        expected_algorithm = "EAGLE" if name == "mtp" else "EAGLE3"
        if parameters["algorithm"] != expected_algorithm:
            raise ValueError(f"{name} requires algorithm={expected_algorithm}")
        steps = _integer(parameters["num_steps"], "method.parameters.num_steps", 1)
        if _integer(parameters["topk"], "method.parameters.topk", 1) != 1:
            raise ValueError("This schema supports single-branch topk=1 profiles only")
        if _integer(parameters["num_draft_tokens"], "method.parameters.num_draft_tokens", 2) != steps + 1:
            raise ValueError("Single-branch num_draft_tokens must equal num_steps + 1")
    elif name == "dspark":
        _integer(parameters["gamma"], "method.parameters.gamma", 1)
    elif name == "dflash":
        _integer(parameters["block_size"], "method.parameters.block_size", 2)
    return result


def validate_compatibility_manifest(value: dict) -> dict:
    """Validate and copy a schema-2 candidate without inspecting the host.

    Candidate methods are separate parameter contracts.  Accepting a method's
    schema is not evidence that the selected engine/model implements it.  The
    execution settings bind future evidence even when they do not affect package
    versions.  Unknown settings are rejected rather than silently left unbound.
    """
    result = deepcopy(_object(value, "manifest", _FIELDS))
    if _integer(result["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Expected compatibility schema_version={SCHEMA_VERSION}")
    _token(result["profile_id"], "profile_id")
    if result["status"] != "candidate":
        raise ValueError("Manifest status must be candidate; a manifest cannot self-certify GPU validation")
    engine = _object(result["engine"], "engine", {"repo", "version", "revision"})
    if engine["repo"] != "sgl-project/sglang":
        raise ValueError("This compatibility contract currently describes sgl-project/sglang only")
    _version(engine["version"], "engine.version")
    engine["revision"] = _revision(engine["revision"], "engine.revision")
    result["model"] = _model(result["model"], "model", quantization=True)
    python = _object(result["python"], "python", {"min", "max_exclusive"})
    minimum = _version_tuple(python["min"], "python.min", 2)
    maximum = _version_tuple(python["max_exclusive"], "python.max_exclusive", 2)
    if minimum < (3, 11) or maximum <= minimum:
        raise ValueError("python range must start at >=3.11 and max_exclusive must exceed min")
    packages = _object(result["packages"], "packages")
    if not {"sglang", "torch"}.issubset(packages):
        raise ValueError("packages must pin at least sglang and torch")
    for package, version in packages.items():
        if (not isinstance(package, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", package)):
            raise ValueError("packages keys must use canonical lowercase distribution names")
        _version(version, f"packages.{package}")
    if packages["sglang"] != engine["version"]:
        raise ValueError("packages.sglang must equal engine.version")
    result["method"] = _method(result["method"])
    hardware = _object(result["hardware"], "hardware",
                       {"gpu_name", "compute_capability", "min_memory_bytes", "gpu_count"})
    _text(hardware["gpu_name"], "hardware.gpu_name")
    capability = _version_tuple(hardware["compute_capability"], "hardware.compute_capability", 2)
    if capability[0] < 1:
        raise ValueError("hardware.compute_capability major must be positive")
    _integer(hardware["min_memory_bytes"], "hardware.min_memory_bytes", 1)
    if _integer(hardware["gpu_count"], "hardware.gpu_count", 1) != 1:
        raise ValueError("This compatibility contract currently supports one GPU only")
    execution = _object(result["execution"], "execution", {
        "dtype", "kv_cache_dtype", "attention_backend", "cuda_graph", "context_length",
        "max_running_requests", "mem_fraction_static", "ssm_dtype",
        "chunked_prefill_size", "enable_linear_replayssm_spec", "cuda_graph_max_bs_decode"})
    for field in ("dtype", "kv_cache_dtype", "attention_backend"):
        _token(execution[field], f"execution.{field}")
    if type(execution["cuda_graph"]) is not bool:
        raise ValueError("execution.cuda_graph must be boolean")
    if execution["ssm_dtype"] not in ("bfloat16", "float32"):
        raise ValueError("execution.ssm_dtype must be bfloat16 or float32")
    if type(execution["enable_linear_replayssm_spec"]) is not bool:
        raise ValueError("execution.enable_linear_replayssm_spec must be boolean")
    if result["method"]["name"] == "target_only" and execution["enable_linear_replayssm_spec"]:
        raise ValueError("target_only must disable speculative linear-state replay")
    for field in ("context_length", "max_running_requests", "chunked_prefill_size"):
        _integer(execution[field], f"execution.{field}", 1)
    graph_cap = _integer(execution["cuda_graph_max_bs_decode"], "execution.cuda_graph_max_bs_decode")
    if execution["cuda_graph"]:
        if graph_cap < execution["max_running_requests"]:
            raise ValueError("cuda_graph_max_bs_decode must cover the declared max_running_requests")
    elif graph_cap != 0:
        raise ValueError("Disabled CUDA Graph requires cuda_graph_max_bs_decode=0")
    fraction = execution["mem_fraction_static"]
    if type(fraction) not in (int, float) or not 0 < fraction < 1:
        raise ValueError("execution.mem_fraction_static must be finite and strictly between 0 and 1")
    execution["mem_fraction_static"] = float(fraction)
    return result


def load_compatibility_manifest(path: str | Path) -> dict:
    return validate_compatibility_manifest(strict_json_loads(Path(path).read_text(encoding="utf-8")))


def manifest_sha256(manifest: dict) -> str:
    """Hash every validated profile field; formatting and dictionary order do not matter."""
    normalized = validate_compatibility_manifest(manifest)
    serialized = json.dumps(normalized, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def inspect_runtime(manifest: dict) -> dict:
    """Read this interpreter's installed distribution metadata, without importing CUDA.

    A wheel often has no VCS commit metadata.  In that case engine_revision is
    null, and evaluation reports that immutable source identity is unresolved.
    No package installation, network request, source patch or GPU probe occurs.
    """
    profile = validate_compatibility_manifest(manifest)
    packages: dict[str, str | None] = {}
    engine_revision = None
    for package in sorted(profile["packages"]):
        try:
            distribution = metadata.distribution(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
            continue
        packages[package] = distribution.version
        if package == "sglang":
            try:
                direct_url = distribution.read_text("direct_url.json")
                record = strict_json_loads(direct_url) if direct_url else {}
                vcs = record.get("vcs_info", {}) if isinstance(record, dict) else {}
                revision = vcs.get("commit_id") if isinstance(vcs, dict) else None
                if (isinstance(vcs, dict) and vcs.get("vcs") == "git"
                        and isinstance(revision, str) and _REVISION.fullmatch(revision)):
                    engine_revision = revision.lower()
            except (OSError, UnicodeError, ValueError):
                # Missing or invalid metadata cannot be upgraded into source evidence.
                engine_revision = None
    return {"schema_version": 1, "source": "importlib.metadata",
            "manifest_sha256": manifest_sha256(profile),
            "python_executable": sys.executable,
            "python_version": list(sys.version_info[:3]),
            "packages": packages, "engine_revision": engine_revision}


def _snapshot(value: dict, profile: dict) -> dict:
    result = deepcopy(_object(value, "runtime snapshot", {"schema_version", "source",
        "manifest_sha256", "python_executable", "python_version", "packages", "engine_revision"}))
    if _integer(result["schema_version"], "snapshot.schema_version") != 1:
        raise ValueError("Unsupported runtime snapshot schema")
    if result["source"] != "importlib.metadata":
        raise ValueError("Runtime snapshots must describe importlib.metadata observations")
    if not isinstance(result["manifest_sha256"], str) or not _SHA256.fullmatch(result["manifest_sha256"]):
        raise ValueError("snapshot.manifest_sha256 must be a SHA-256 digest")
    _text(result["python_executable"], "snapshot.python_executable")
    _version_tuple(result["python_version"], "snapshot.python_version", 3)
    packages = _object(result["packages"], "snapshot.packages", set(profile["packages"]))
    for package, version in packages.items():
        if version is not None:
            _version(version, f"snapshot.packages.{package}")
    if result["engine_revision"] is not None:
        result["engine_revision"] = _revision(result["engine_revision"], "snapshot.engine_revision")
    return result


def evaluate_compatibility(manifest: dict, snapshot: dict | None = None) -> dict:
    """Return an auditable configuration/metadata report; never certify GPU execution.

    A caller may provide a previously saved snapshot.  The digest prevents
    accidental reuse with a different method/configuration, but neither the
    digest nor the declared source authenticates a caller-supplied report.
    """
    profile = validate_compatibility_manifest(manifest)
    digest = manifest_sha256(profile)
    checks = [{"id": "manifest", "status": "pass", "expected": SCHEMA_VERSION,
               "observed": profile["schema_version"], "reason": "Candidate schema and action contract are valid."}]
    report = {"schema_version": 1, "profile_id": profile["profile_id"],
              "manifest_sha256": digest, "status": "manifest_valid",
              "configuration_valid": True, "metadata_matches": None,
              "source_independently_attested": False, "source_integrity_verified": False,
              "gpu_validated": False, "performance_claims_allowed": False,
              "checks": checks}
    if snapshot is not None:
        observed = _snapshot(snapshot, profile)
        runtime_checks = []

        def check(identifier: str, expected: Any, actual: Any, reason: str, *, match: bool | None = None) -> None:
            status = "missing" if actual is None else "pass" if (actual == expected if match is None else match) else "mismatch"
            runtime_checks.append({"id": identifier, "status": status,
                                   "expected": expected, "observed": actual, "reason": reason})

        check("manifest_binding", digest, observed["manifest_sha256"],
              "Saved metadata must bind this exact model, method, hardware and execution profile.")
        version = tuple(observed["python_version"][:2])
        python_ok = tuple(profile["python"]["min"]) <= version < tuple(profile["python"]["max_exclusive"])
        check("python", profile["python"], observed["python_version"],
              "Run the command with an interpreter inside the profile's Python range.", match=python_ok)
        for package, expected in sorted(profile["packages"].items()):
            check(f"package:{package}", expected, observed["packages"][package],
                  "Use an isolated environment with the exact profile distribution version.")
        check("engine_revision", profile["engine"]["revision"], observed["engine_revision"],
              "The installed distribution must record the pinned Git commit; a matching wheel version alone is insufficient.")
        checks.extend(runtime_checks)
        report["metadata_matches"] = all(item["status"] == "pass" for item in runtime_checks)
        report["status"] = "metadata_match" if report["metadata_matches"] else "blocked"
        report["python_executable"] = observed["python_executable"]
    else:
        checks.append({"id": "runtime_metadata", "status": "pending", "expected": "installed metadata",
                       "observed": None, "reason": "Run compatibility inspect in the isolated engine interpreter."})
    checks.extend([
        {"id": "source_integrity", "status": "pending", "expected": "pinned source-file verification",
         "observed": None, "reason": "Distribution metadata does not prove installed source bytes or patch state."},
        {"id": "gpu_execution", "status": "pending", "expected": "bound target-device smoke and correctness evidence",
         "observed": None, "reason": "CPU checks do not execute the model or validate memory, kernels, correctness or speed."},
    ])
    return report
