"""Portable, bounded single-host GPU smoke jobs with retained failure evidence.

This module never provisions compute. Preparation needs only the standard
library; execution uses the existing launcher and its actual owned process.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import re
import socket
import subprocess
import time
from urllib.error import URLError
import uuid

from . import __version__
from .benchmark import run_benchmark
from .capture import audit_capture
from .capture_control import start_capture
from .cloud_preflight import preflight
from .cloud_process import assert_listener_owned
from .integrations.sglang import build_launch_command, load_engine_config, server_info, smoke_http
from .io import read_json, write_json
from .launcher import launch_engine, prepare_bridge_config
from .reporting import write_report
from .rounds import strict_json_loads
from .trace import generate_trace, load_trace, write_trace


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _new_directory(path: str | Path) -> Path:
    target = Path(path).expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError("Cloud output must be a new directory; preserve previous evidence")
    target.mkdir(parents=True, exist_ok=False)
    return target.resolve()


def _bounded_number(value: object, name: str, maximum: float) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 < value <= maximum):
        raise ValueError(f"{name} must be finite and in (0, {maximum}]")
    return float(value)


def _validate_execution(value: object) -> dict:
    """Formal jobs carry their measurement contract, separate from smoke."""
    required = {"max_workers", "slo", "warmup_requests", "timeout_s",
                "expected_patch_state", "dataset_manifest_sha256", "tokenizer_versions", "fixture"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("Formal execution fields do not match the supported schema")
    for name, high in (("max_workers", 256), ("warmup_requests", 256)):
        if type(value[name]) is not int or not 1 <= value[name] <= high:
            raise ValueError(f"Formal {name} must be an integer from 1 to {high}")
    if not isinstance(value["slo"], dict) or set(value["slo"]) != {"ttft_s", "gap_s"}:
        raise ValueError("Formal execution requires explicit TTFT and gap SLOs")
    for name, number in value["slo"].items():
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number < 0:
            raise ValueError(f"Formal {name} SLO must be finite and nonnegative")
    _bounded_number(value["timeout_s"], "timeout_s", 600)
    if value["expected_patch_state"] not in {"clean", "applied"}:
        raise ValueError("Formal jobs require an explicit pristine or patched source state")
    if not isinstance(value["dataset_manifest_sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", value["dataset_manifest_sha256"]) is None:
        raise ValueError("Formal jobs require a dataset manifest SHA256")
    if type(value["fixture"]) is not bool:
        raise ValueError("Formal fixture flag must be boolean")
    versions = value["tokenizer_versions"]
    if not isinstance(versions, dict) or set(versions) != {"transformers", "tokenizers"}:
        raise ValueError("Formal jobs require the frozen tokenizer library versions")
    if not value["fixture"] and any(not isinstance(v, str) or not v.strip() for v in versions.values()):
        raise ValueError("Formal tokenizer library versions must be concrete")
    return value


def _validate_workload(rows: list[dict], config: dict, bridge: dict | None,
                       execution: dict | None = None) -> None:
    # Larger experiments already have a dedicated benchmark command. A cloud
    # acceptance job is deliberately finite even when its input is user supplied.
    if execution is None and (len(rows) > 256 or rows[-1]["arrival_s"] > 300):
        raise ValueError("Cloud smoke is limited to 256 requests and 300 seconds of planned arrivals")
    if execution is not None:
        _validate_execution(execution)
        if execution["warmup_requests"] > len(rows):
            raise ValueError("Formal warmup_requests cannot exceed the trace request count")
        if len(rows) > 10000 or rows[-1]["arrival_s"] > 3600:
            raise ValueError("Formal jobs are bounded to 10000 requests and 3600 seconds of arrivals")
        for key in ("model_revision", "draft_model_revision"):
            if not isinstance(config.get(key), str) or re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", config[key]) is None:
                raise ValueError("Formal jobs require immutable target and draft model revisions")
        if not config["disable_overlap_schedule"]:
            raise ValueError("Formal controlled comparisons require the same non-overlap profile")
        for row in rows:
            meta = row["metadata"]
            tokens = meta.get("input_tokens")
            if type(tokens) is not int or tokens < 1 or tokens > config["max_input_tokens"]:
                raise ValueError("Formal trace needs tokenizer-measured input_tokens within the profile")
            if tokens + row["max_tokens"] > config["context_length"]:
                raise ValueError("Formal tokenized context exceeds the engine profile")
            if meta.get("dataset_manifest_sha256") != execution["dataset_manifest_sha256"]:
                raise ValueError("Formal trace dataset identity differs from the job")
            source = meta.get("source")
            if not execution["fixture"] and (not isinstance(source, str) or not source.strip()
                                               or source.strip() in {"fixture", "unspecified"}):
                raise ValueError("Formal jobs require real, declared dataset sources")
    if any(row["temperature"] != 0 for row in rows):
        raise ValueError("Cloud smoke requires a greedy temperature=0 trace")
    if any(row["max_tokens"] > config["max_output_tokens"] for row in rows):
        raise ValueError("Trace output budget exceeds the engine profile")
    if bridge is not None and any(row["split"] != bridge["split"] for row in rows):
        raise ValueError("Every trace split must equal the bridge capture split")


def prepare_job(config_path: str, output_dir: str, *, mode: str,
                step: int | None = None, bridge_config_path: str | None = None,
                trace_path: str | None = None, request_count: int = 8,
                execution: dict | None = None) -> dict:
    """Snapshot a small job without installing packages or contacting a model.

    The bundle stores relative config references and hashes of all its inputs.
    Model weights remain external; an absolute local model path is not made
    portable by packaging these small files.
    """
    config = load_engine_config(config_path)
    if execution is not None:
        _validate_execution(execution)
        if trace_path is None:
            raise ValueError("Formal execution requires a prepared, tokenized trace")
    build_launch_command(config_path, mode, step)
    if config["host"] != "127.0.0.1":
        raise ValueError("Cloud jobs require host=127.0.0.1 and run beside their engine")
    bridge = prepare_bridge_config(config, mode, bridge_config_path)
    if bridge is not None and bridge["start_paused"] is not True:
        raise ValueError("Cloud bridge jobs require start_paused=true to exclude warmup")
    if type(request_count) is not int or not 1 <= request_count <= 256:
        raise ValueError("request_count must be an integer from 1 to 256")
    rows = (load_trace(trace_path) if trace_path is not None else
            generate_trace("steady", request_count, 1.0, 0,
                           bridge["split"] if bridge else "smoke",
                           max_tokens=min(64, config["max_output_tokens"]), temperature=0.0))
    _validate_workload(rows, config, bridge, execution)
    adaptive = read_json(config["adaptive_config"])
    policy = Path(bridge["model_path"]).read_bytes() if bridge and bridge["model_path"] else None
    destination = _new_directory(output_dir)
    config["adaptive_config"] = "adaptive.json"
    write_json(destination / "engine.json", config)
    write_json(destination / "adaptive.json", adaptive)
    # Preserve supplied trace bytes so comparison with the original trace uses
    # the same SHA256, rather than merely equivalent parsed records.
    if trace_path is not None:
        data = Path(trace_path).read_bytes()
        (destination / "trace.jsonl").write_bytes(data)
        _validate_workload(load_trace(destination / "trace.jsonl"), config, bridge, execution)
    else:
        write_trace(destination / "trace.jsonl", rows)
    names = ["engine.json", "adaptive.json", "trace.jsonl"]
    if bridge is not None:
        bridge["output_dir"] = "capture"
        bridge["model_path"] = "policy.json" if policy is not None else None
        write_json(destination / "bridge.json", bridge)
        names.append("bridge.json")
        if policy is not None:
            (destination / "policy.json").write_bytes(policy)
            names.append("policy.json")
    manifest = {
        "schema_version": 1, "kind": "specpilot_cloud_job", "specpilot_version": __version__,
        "created_at_utc": _now(), "scope": "functional_smoke", "mode": mode,
        "step": step, "engine_config": "engine.json", "trace": "trace.jsonl",
        "bridge_config": "bridge.json" if bridge else None,
        "inputs": {name: _digest((destination / name).read_bytes()) for name in sorted(names)},
    }
    if execution is not None:
        manifest.update(scope="formal_experiment", execution=execution)
    write_json(destination / "job.json", manifest)
    loaded = load_job(destination / "job.json")
    return {"schema_version": 1, "job_path": str(destination / "job.json"),
            "mode": mode, "bridge_mode": bridge["mode"] if bridge else None,
            "requests": len(loaded["rows"]), "workload_fixture": loaded["workload_fixture"],
            "input_sha256": manifest["inputs"], "executed": False,
            "model_weights_included": False, "gpu_model_execution_verified": False}


def load_job(job_path: str | Path) -> dict:
    """Validate a portable job, including its config dependencies and hashes."""
    path = Path(job_path).expanduser()
    if path.is_dir():
        path = path / "job.json"
    if path.is_symlink():
        raise ValueError("Cloud job manifest must not be a symlink")
    path = path.resolve()
    manifest = strict_json_loads(path.read_text(encoding="utf-8"))
    keys = {"schema_version", "kind", "specpilot_version", "created_at_utc", "scope",
            "mode", "step", "engine_config", "trace", "bridge_config", "inputs"}
    if isinstance(manifest, dict) and manifest.get("scope") == "formal_experiment":
        keys.add("execution")
    if not isinstance(manifest, dict) or set(manifest) != keys:
        raise ValueError("Cloud job manifest fields do not match the supported schema")
    if (type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
            or manifest["kind"] != "specpilot_cloud_job" or manifest["scope"] not in {"functional_smoke", "formal_experiment"}
            or manifest["specpilot_version"] != __version__):
        raise ValueError("Cloud job schema, scope or SpecPilot version does not match")
    if (manifest["engine_config"] != "engine.json" or manifest["trace"] != "trace.jsonl"
            or manifest["bridge_config"] not in (None, "bridge.json")):
        raise ValueError("Cloud job inputs must use the supported relative filenames")
    names = {"engine.json", "adaptive.json", "trace.jsonl"}
    if manifest["bridge_config"] is not None:
        names.add("bridge.json")
    hashes = manifest["inputs"]
    if not isinstance(hashes, dict) or set(hashes) not in (names, names | {"policy.json"}):
        raise ValueError("Cloud job input inventory is invalid")
    for name, digest in hashes.items():
        source = path.parent / name
        if (source.is_symlink() or not source.is_file() or not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                or _digest(source.read_bytes()) != digest):
            raise ValueError(f"Cloud job input SHA256 or file type differs: {name}")
    raw_engine = read_json(path.parent / "engine.json")
    if not isinstance(raw_engine, dict) or raw_engine.get("adaptive_config") != "adaptive.json":
        raise ValueError("Cloud adaptive config must be the hashed local input")
    config = load_engine_config(path.parent / "engine.json")
    build_launch_command(path.parent / "engine.json", manifest["mode"], manifest["step"])
    if config["host"] != "127.0.0.1":
        raise ValueError("Cloud jobs require host=127.0.0.1")
    bridge_path = path.parent / "bridge.json" if manifest["bridge_config"] else None
    if bridge_path:
        raw_bridge = read_json(bridge_path)
        if (not isinstance(raw_bridge, dict) or raw_bridge.get("output_dir") != "capture"
                or raw_bridge.get("model_path") != ("policy.json" if "policy.json" in hashes else None)):
            raise ValueError("Cloud bridge dependencies must be the hashed local inputs")
    elif "policy.json" in hashes:
        raise ValueError("A policy artifact requires an explicit bridge")
    bridge = prepare_bridge_config(config, manifest["mode"], str(bridge_path) if bridge_path else None)
    if bridge is not None and bridge["start_paused"] is not True:
        raise ValueError("Cloud bridge capture must start paused")
    rows = load_trace(path.parent / "trace.jsonl")
    execution = _validate_execution(manifest["execution"]) if "execution" in manifest else None
    _validate_workload(rows, config, bridge, execution)
    return {"manifest": manifest, "job_path": path, "root": path.parent,
            "config": config, "bridge": bridge, "rows": rows,
            "workload_fixture": any(row["metadata"].get("source") == "fixture" for row in rows)}


def preflight_job(job_path: str | Path) -> dict:
    job = load_job(job_path)
    result = preflight(str(job["root"] / "engine.json"), mode=job["manifest"]["mode"],
                       bridge_config_path=(str(job["root"] / "bridge.json") if job["bridge"] else None),
                       workdir=str(job["root"]))
    result["job_manifest_sha256"] = _digest(job["job_path"].read_bytes())
    result["workload_fixture"] = job["workload_fixture"]
    execution = job["manifest"].get("execution")
    if execution is not None:
        observed = ((result.get("api_probe") or {}).get("bridge_source_patch") or {}).get("state")
        expected = execution["expected_patch_state"]
        passed = observed == expected
        result["checks"].append({"name": "formal_source_state", "passed": passed,
                                 "detail": f"Expected {expected}; observed {observed}. No source is modified by this runner."})
        if not passed:
            result["blockers"].append(f"formal_source_state: expected {expected}, observed {observed}")
        if execution["fixture"]:
            result["blockers"].append("formal_dataset: fixture plans are software-validation-only and cannot execute GPU jobs")
        elif result.get("tokenizer_versions") != execution["tokenizer_versions"]:
            result["blockers"].append("formal_tokenizer: engine library versions differ from the dataset tokenizer")
        result["ready"] = not result["blockers"]
        result["status"] = "ready" if result["ready"] else "blocked"
    return result


def _assert_free_port(port: int) -> None:
    # No requests are sent to a service that was already using this endpoint.
    # The following close/bind interval is not an independent PID attestation.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError("Cloud engine port is unavailable; choose a free port in the source profile") from exc


def _verify_server(info: dict, config: dict, mode: str, step: int | None) -> None:
    expected_mode = "adaptive_engine_policy_unattested" if mode == "adaptive" else mode
    if (info.get("version") != config["sglang_version"]
            or info.get("version_matches_reference") is not True
            or info.get("observed_mode") != expected_mode):
        raise RuntimeError("Running server version or speculative mode differs from this job")
    observed = info.get("configuration")
    if not isinstance(observed, dict):
        raise RuntimeError("Running server configuration is unavailable")
    expected = {"model_path": config["model_path"], "served_model_name": config["served_model_name"]}
    if mode != "target":
        expected["speculative_draft_model_path"] = config["draft_model_path"]
        expected["speculative_algorithm"] = "EAGLE3"
    if mode == "static":
        expected["speculative_num_steps"] = step if step is not None else config["initial_steps"]
    if any(observed.get(name) != value for name, value in expected.items()):
        raise RuntimeError("Running server model identity or static step differs from this job")


def _verify_formal_server(info: dict, config: dict, mode: str) -> None:
    """Require the declared runtime profile for formal comparisons."""
    observed = dict(info.get("configuration", {}))
    # The pinned engine leaves graph buckets unset when graphs are explicitly
    # disabled. This is the only permitted null/default normalization.
    if config["cuda_graph_backend"] == "disabled" and observed.get("cuda_graph_backend_decode") == "disabled":
        if "cuda_graph_bs_decode" in observed and observed["cuda_graph_bs_decode"] is None:
            observed["cuda_graph_bs_decode"] = []
        if "cuda_graph_max_bs_decode" in observed and observed["cuda_graph_max_bs_decode"] is None:
            observed["cuda_graph_max_bs_decode"] = 0
    expected = {key: config[key] for key in (
        "dtype", "kv_cache_dtype", "context_length", "max_total_tokens",
        "max_running_requests", "mem_fraction_static", "chunked_prefill_size", "disable_overlap_schedule")}
    expected["revision"] = config["model_revision"]
    expected.update(cuda_graph_backend_decode=config["cuda_graph_backend"],
                    cuda_graph_bs_decode=config["cuda_graph_bs"],
                    cuda_graph_max_bs_decode=config["cuda_graph_max_bs"],
                    disable_cuda_graph_padding=False,
                    tp_size=config["tensor_parallel_size"])
    if mode != "target":
        expected["speculative_draft_model_revision"] = config["draft_model_revision"]
    mismatches = sorted(key for key, value in expected.items() if observed.get(key) != value)
    if mismatches:
        raise RuntimeError("Formal runtime profile differs or lacks evidence: " + ", ".join(mismatches))
    backend = observed.get("attention_backend")
    if (not isinstance(backend, str) or not backend.strip()
            or backend.strip().lower() in {"auto", "default", "unknown", "unresolved", "none"}):
        raise RuntimeError("Formal runtime must report a resolved attention backend")


def _wait_ready(process: subprocess.Popen, base_url: str, config: dict, mode: str,
                step: int | None, timeout_s: float) -> dict:
    started = time.monotonic()
    deadline = started + timeout_s
    attempts, last_error = 0, None
    while True:
        if process.poll() is not None:
            raise RuntimeError(f"Engine exited during startup with code {process.returncode}; inspect launch/server.log")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Engine startup exceeded {timeout_s:g} seconds; last readiness error: {last_error}")
        attempts += 1
        try:
            info = server_info(base_url, timeout_s=min(2.0, remaining))
        except (OSError, URLError, ValueError) as exc:
            last_error = type(exc).__name__
        else:
            _verify_server(info, config, mode, step)
            return {"server_info": info, "attempts": attempts,
                    "elapsed_s": time.monotonic() - started, "inference_sent": False}
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))


def _evidence_index(directory: Path) -> None:
    files = []
    for path in sorted(directory.rglob("*")):
        if path.name == "evidence_index.json":
            continue
        if path.is_symlink():
            raise ValueError("Evidence contains an unexpected symlink")
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            files.append({"path": path.relative_to(directory).as_posix(),
                          "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    write_json(directory / "evidence_index.json", {
        "schema_version": 1, "files": files, "source_independently_attested": False,
        "note": "Hashes support later integrity checks; they do not authenticate hardware or model execution.",
    })


def run_job(job_path: str | Path, output_dir: str, *, startup_timeout_s: float = 900,
            request_timeout_s: float = 120) -> dict:
    """Run one prepared job beside its GPU, retaining failed/blocked outcomes.

    Warmup and benchmark request deadlines are explicit. Shutdown is delegated
    to the launcher's bounded parent-first path. No paid instance is created or
    stopped, no source patch is applied, and no package is installed here.
    """
    startup_timeout_s = _bounded_number(startup_timeout_s, "startup_timeout_s", 3600)
    request_timeout_s = _bounded_number(request_timeout_s, "request_timeout_s", 600)
    job = load_job(job_path)
    execution = job["manifest"].get("execution")
    if execution is not None and request_timeout_s != execution["timeout_s"]:
        raise ValueError("Formal request timeout must equal the frozen job contract")
    destination = _new_directory(output_dir)
    result = {
        "schema_version": 1, "specpilot_version": __version__, "run_id": uuid.uuid4().hex,
        "scope": "single_host_functional_smoke", "status": "running", "passed": False,
        "started_at_utc": _now(), "finished_at_utc": None, "stages": [], "error": None,
        "finalization_errors": [],
        "output_dir": str(destination), "mode": job["manifest"]["mode"],
        "bridge_mode": job["bridge"]["mode"] if job["bridge"] else None,
        "workload_fixture": job["workload_fixture"], "engine_process_started": False,
        "owned_process_http_smoke_passed": False, "gpu_model_execution_verified": False,
        "source_independently_attested": False, "performance_speedup_measured": False,
        "evidence_index": "evidence_index.json", "startup_timeout_s": startup_timeout_s,
        "request_timeout_s": request_timeout_s,
        "limitations": [
            "This finite smoke is not a performance comparison or representative workload.",
            "CUDA visibility, owned process lifetime, server identity and HTTP artifacts are separate observations, not independent GPU attestation.",
            "A published START marker is not a worker acknowledgment; inspect closed capture events and audit.",
            "Input token length is not measured by this client; retain server rejections and verify corpus token budgets before formal runs.",
        ],
    }
    if execution is not None:
        result["scope"] = "single_host_formal_experiment"
        result["execution"] = execution
        result["limitations"] = [
            "Finite open-loop traces include queueing and tail drain; they do not establish saturated steady-state capacity.",
            "Input token counts come from the hashed dataset tokenizer; verify the server resolves the same tokenizer revision.",
            "Source state and device metadata are observed declarations, not independent hardware attestation.",
            "Compare only matching frozen conditions with independent repeated runs; this result alone is not a speedup claim.",
        ]
    write_json(destination / "result.json", result)
    capture_dir = destination / "capture"

    def stage(name: str, **details: object) -> None:
        result["stages"].append({"name": name, "at_utc": _now(), **details})
        write_json(destination / "result.json", result)

    try:
        snapshot = destination / "job"
        snapshot.mkdir()
        for name, digest in job["manifest"]["inputs"].items():
            payload = (job["root"] / name).read_bytes()
            if _digest(payload) != digest:
                raise ValueError("A cloud job input changed while taking the run snapshot")
            (snapshot / name).write_bytes(payload)
        write_json(snapshot / "job.json", job["manifest"])
        job = load_job(snapshot / "job.json")
        stage("input_snapshot", passed=True)
        readiness = preflight_job(snapshot / "job.json")
        write_json(destination / "preflight.json", readiness)
        stage("preflight", passed=readiness["ready"])
        if not readiness["ready"]:
            result["status"] = "blocked"
            result["error"] = "Cloud prerequisites failed; see preflight.json blockers"
            return result

        config = dict(job["config"])
        config["adaptive_config"] = "../job/adaptive.json"
        runtime = destination / "runtime"
        write_json(runtime / "engine.json", config)
        bridge_path = None
        if job["bridge"]:
            bridge = dict(job["bridge"])
            bridge.update(output_dir="../capture", run_id=result["run_id"])
            if bridge["model_path"]:
                bridge["model_path"] = "../job/policy.json"
            bridge_path = str(runtime / "bridge.json")
            write_json(bridge_path, bridge)
        _assert_free_port(config["port"])
        stage("port_available", passed=True)
        base_url = f"http://127.0.0.1:{config['port']}"

        def supervise(process: subprocess.Popen) -> None:
            result["engine_process_started"] = True
            stage("engine_started", pid=process.pid)
            ready = _wait_ready(process, base_url, config, job["manifest"]["mode"],
                                job["manifest"]["step"], startup_timeout_s)
            write_json(destination / "readiness.json", ready)
            if execution is not None:
                _verify_formal_server(ready["server_info"], config, job["manifest"]["mode"])
            ownership = {"schema_version": 1, "checks": [
                {"phase": "after_readiness", **assert_listener_owned(process, config["port"])}]}
            write_json(destination / "listener_ownership.json", ownership)
            stage("server_ready", passed=True)
            warmup = smoke_http(base_url, config["served_model_name"], timeout_s=request_timeout_s)
            write_json(destination / "smoke.json", warmup)
            if not warmup["ok"]:
                raise RuntimeError("Engine warmup smoke failed; see smoke.json")
            _verify_server(warmup["server_info"], config, job["manifest"]["mode"], job["manifest"]["step"])
            if execution is not None:
                _verify_formal_server(warmup["server_info"], config, job["manifest"]["mode"])
            if process.poll() is not None:
                raise RuntimeError("Owned engine exited before completing warmup")
            if execution is not None:
                # Representative warmup runs outside the bridge capture window.
                # Replaying a prefix does not add any calibration/test labels.
                warm_rows = []
                for index, row in enumerate(job["rows"][:execution["warmup_requests"]]):
                    warm_rows.append({**row, "request_id": f"warmup-{index}", "arrival_s": 0.0})
                write_trace(destination / "warmup_trace.jsonl", warm_rows)
                warm_report = run_benchmark(
                    destination / "warmup_trace.jsonl", base_url, config["served_model_name"],
                    destination / "warmup_requests", max_workers=execution["max_workers"],
                    timeout_s=request_timeout_s, slo_ttft_s=execution["slo"]["ttft_s"],
                    slo_gap_s=execution["slo"]["gap_s"])
                if warm_report["error"] or warm_report["complete"] != len(warm_rows):
                    raise RuntimeError("Representative workload warmup was incomplete")
                warmed_info = server_info(base_url, timeout_s=min(request_timeout_s, 10))
                write_json(destination / "warmup_server_info.json", warmed_info)
                _verify_server(warmed_info, config, job["manifest"]["mode"], job["manifest"]["step"])
                _verify_formal_server(warmed_info, config, job["manifest"]["mode"])
                if warmed_info["configuration"] != ready["server_info"]["configuration"]:
                    raise RuntimeError("Formal server configuration changed during warmup")
            ownership["checks"].append({"phase": "after_warmup",
                                        **assert_listener_owned(process, config["port"])})
            write_json(destination / "listener_ownership.json", ownership)
            result["owned_process_http_smoke_passed"] = True
            stage("warmup", passed=True)
            if bridge_path is not None:
                arm = start_capture(capture_dir)
                write_json(destination / "capture_start.json", arm)
                stage("capture_arm_requested", worker_acknowledged=False)
            report = run_benchmark(snapshot / "trace.jsonl", base_url, config["served_model_name"],
                                   destination / "requests", max_workers=execution["max_workers"] if execution else 1,
                                   timeout_s=request_timeout_s,
                                   **({"slo_ttft_s": execution["slo"]["ttft_s"],
                                       "slo_gap_s": execution["slo"]["gap_s"]} if execution else {}))
            write_report(destination / "requests", destination / "report.html")
            ownership["checks"].append({"phase": "after_requests",
                                        **assert_listener_owned(process, config["port"])})
            write_json(destination / "listener_ownership.json", ownership)
            if execution is not None:
                final_info = server_info(base_url, timeout_s=min(request_timeout_s, 10))
                write_json(destination / "final_server_info.json", final_info)
                _verify_server(final_info, config, job["manifest"]["mode"], job["manifest"]["step"])
                _verify_formal_server(final_info, config, job["manifest"]["mode"])
                if final_info["configuration"] != ready["server_info"]["configuration"]:
                    raise RuntimeError("Formal server configuration changed during measurement")
            stage("requests", passed=report["error"] == 0, complete=report["complete"],
                  offered=report["offered"])
            if report["error"] or report["complete"] != len(job["rows"]):
                raise RuntimeError("Cloud requests were incomplete; inspect requests and report.html")

        code = launch_engine(str(runtime / "engine.json"), job["manifest"]["mode"],
                             str(destination / "launch"), step=job["manifest"]["step"],
                             bridge_config_path=bridge_path, supervisor=supervise)
        launch = read_json(destination / "launch/launch.json")
        shutdown = launch.get("shutdown") or {}
        stage("shutdown", passed=code == 0 and not shutdown.get("forced_group_kill", False),
              exit_code=code, shutdown=shutdown)
        if code == 130:
            result["status"] = "interrupted"
            result["error"] = "Cloud job was interrupted"
        elif code != 0 or shutdown.get("forced_group_kill", False) or not launch.get("log_relay_complete"):
            raise RuntimeError("Engine shutdown or log drain was incomplete; inspect launch/launch.json")
        else:
            result["status"] = "passed"
            result["passed"] = True
    except KeyboardInterrupt:
        result["status"], result["error"] = "interrupted", "Cloud job was interrupted"
    except Exception as exc:
        result["status"], result["error"] = "failed", f"{type(exc).__name__}: {exc}"
    finally:
        # Even failed inference can leave useful closed captures. Audit only
        # after launcher cleanup; never convert a partial capture into success.
        if capture_dir.exists():
            try:
                audit = audit_capture(capture_dir)
                write_json(destination / "capture_audit.json", audit)
                observer = read_json(capture_dir / "observer.json")
                events = [strict_json_loads(line) for line in
                          (capture_dir / "events.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
                starts = [event for event in events if event.get("event") == "capture_started"]
                acknowledged = (len(starts) == 1 and starts[0].get("run_id") == result["run_id"]
                                and starts[0].get("source") == "engine")
                provenance = observer.get("provenance", {})
                recorded_config = provenance.get("config", {}) if isinstance(provenance, dict) else {}
                expected = {key: job["bridge"][key] for key in ("mode", "timing", "fixed_step", "split")}
                expected["run_id"] = result["run_id"]
                identity_matches = (isinstance(recorded_config, dict)
                                    and all(recorded_config.get(key) == value for key, value in expected.items()))
                measured = job["bridge"] and job["bridge"]["timing"] == "cuda_sync"
                collect_steps_match = (job["bridge"]["mode"] != "collect" or
                                       {str(key) for key in audit["steps"]} == {str(job["bridge"]["fixed_step"])})
                valid = (audit["valid"] and audit["source"] == "engine"
                         and observer.get("status") == "closed" and acknowledged and identity_matches
                         and audit["bridge_summary_present"] and not audit["bridge_disabled"]
                         and collect_steps_match
                         and (not measured or (audit["complete_rows"] > 0 and audit["eligible_for_training"])))
                result["stages"].append({"name": "capture_audit", "at_utc": _now(),
                                         "passed": bool(valid), "worker_acknowledged": acknowledged,
                                         "identity_matches": identity_matches,
                                         "complete_rows": audit["complete_rows"]})
                if not valid and result["passed"]:
                    result.update(status="failed", passed=False,
                                  error="Closed capture did not pass the cloud capture gate")
            except Exception as exc:
                result["stages"].append({"name": "capture_audit", "at_utc": _now(),
                                         "passed": False, "error": f"{type(exc).__name__}: {exc}"})
                if result["passed"]:
                    result.update(status="failed", passed=False, error="Capture audit failed")
        elif job["bridge"] and result["passed"]:
            result.update(status="failed", passed=False, error="Bridge job produced no capture")
        result["finished_at_utc"] = _now()

        def finalization_failure(where: str, exc: Exception) -> None:
            result["finalization_errors"].append(f"{where}: {type(exc).__name__}")
            if result["error"] is None:
                result["error"] = f"{where} failed ({type(exc).__name__})"
            if result["status"] in {"running", "passed"}:
                result["status"] = "failed"
            result["passed"] = False

        try:
            write_json(destination / "result.json", result)
        except Exception as exc:
            finalization_failure("Final result write", exc)
        else:
            try:
                _evidence_index(destination)
            except Exception as exc:
                finalization_failure("Evidence index", exc)
                try:
                    write_json(destination / "result.json", result)
                except Exception as save_exc:
                    finalization_failure("Final result retry", save_exc)
    return result
