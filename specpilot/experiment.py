"""Frozen, resumable single-GPU experiments with validation-before-test gates.

Preparation and status are CPU-only. Execution delegates to the owned-process
cloud runner, never installs dependencies, provisions compute or mutates SGLang.
Pristine and patched controls use two explicitly configured interpreters.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean
import tempfile

from . import __version__
from .bridge_config import DEFAULTS, validate_bridge_config
from .capture import merge_captures
from .cloud import load_job, prepare_job, preflight_job, run_job
from .comparison import compare_runs, write_comparison
from .correctness import check_greedy_text
from .dataset import check_dataset
from .integrations.sglang import load_engine_config
from .io import read_json, write_json
from .modeling import fit_ridge, fit_table, load_predictor
from .trace import generate_trace, load_trace, write_trace

STAGES = ("calibration", "validation", "test")
POLICY_FIELDS = {"history_alpha", "fallback_step", "min_support", "max_uncertainty",
                 "min_dwell_rounds", "switch_penalty_ms", "min_relative_gain"}
PROFILE_FIELDS = ("sglang_version", "model_path", "model_revision", "draft_model_path",
                  "draft_model_revision", "dtype", "kv_cache_dtype", "context_length",
                  "max_input_tokens", "max_output_tokens", "max_total_tokens",
                  "max_running_requests", "mem_fraction_static", "chunked_prefill_size",
                  "cuda_graph_backend", "cuda_graph_bs", "cuda_graph_max_bs",
                  "tensor_parallel_size", "disable_overlap_schedule")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _inside(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("Experiment paths must be relative and contained in the bundle")
    path = root / relative
    if any(item.is_symlink() for item in [path, *path.parents] if item != root.parent):
        raise ValueError("Experiment evidence and inputs cannot use symlinks")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Experiment path escapes its bundle")
    return path


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", value) is None:
        raise ValueError(f"{name} must be a short lowercase identifier")
    return value


def _int(value: object, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _number(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite in [{low}, {high}]")
    return float(value)


def _path(base: Path, value: object, name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a path")
    candidate = Path(value).expanduser()
    return candidate if candidate.is_absolute() else base / candidate


def _spec(path: str | Path) -> tuple[dict, dict, dict]:
    source = Path(path).expanduser().resolve()
    value = read_json(source)
    required = {"schema_version", "engine_config", "dataset", "pristine_python", "patched_python",
                "seed", "repetitions", "calibration_repetitions", "requests_per_run",
                "calibration_requests", "max_tokens", "warmup_requests", "slo", "timeout_s",
                "startup_timeout_s", "conditions", "native_candidates", "policy"}
    if not isinstance(value, dict) or set(value) != required or type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("Experiment specification fields do not match schema 1")
    value = dict(value)
    config = load_engine_config(_path(source.parent, value["engine_config"], "engine_config"))
    if not config["disable_overlap_schedule"] or config["host"] != "127.0.0.1":
        raise ValueError("Formal engine must be a loopback, non-overlap profile")
    for key in ("pristine_python", "patched_python"):
        if not isinstance(value[key], str) or not value[key].strip() or any(ord(c) < 32 for c in value[key]):
            raise ValueError(f"{key} must name an explicit interpreter")
        if "/" in value[key]:
            value[key] = str(_path(source.parent, value[key], key).absolute())
    if value["pristine_python"] == value["patched_python"]:
        raise ValueError("Use separate pristine and patched interpreters; the runner never changes source state")
    _int(value["seed"], "seed", 0, 2**31 - 1)
    _int(value["repetitions"], "repetitions", 3, 100)
    _int(value["calibration_repetitions"], "calibration_repetitions", 1, 20)
    for name in ("requests_per_run", "calibration_requests"):
        _int(value[name], name, 1, 10000)
    _int(value["max_tokens"], "max_tokens", 1, config["max_output_tokens"])
    _int(value["warmup_requests"], "warmup_requests", 1, min(256, value["requests_per_run"], value["calibration_requests"]))
    _number(value["timeout_s"], "timeout_s", 0.001, 600)
    _number(value["startup_timeout_s"], "startup_timeout_s", 0.001, 3600)
    if not isinstance(value["slo"], dict) or set(value["slo"]) != {"ttft_s", "gap_s"}:
        raise ValueError("Declare the shared TTFT and stream-gap SLO before selecting a policy")
    for name, number in value["slo"].items():
        _number(number, name, 0, 600)
    conditions = value["conditions"]
    if not isinstance(conditions, list) or not 1 <= len(conditions) <= 100:
        raise ValueError("Specify between 1 and 100 explicit conditions")
    for item in conditions:
        if not isinstance(item, dict) or set(item) != {"id", "length_bucket", "kind", "rate", "max_workers"}:
            raise ValueError("Each condition needs id, length_bucket, kind, rate and max_workers")
        _identifier(item["id"], "condition id")
        if not isinstance(item["length_bucket"], str) or not item["length_bucket"]:
            raise ValueError("Choose a prepared tokenizer length bucket")
        if item["kind"] not in {"steady", "step", "burst"}:
            raise ValueError("Condition kind must be steady, step or burst")
        _number(item["rate"], "rate", 0.001, 10000)
        _int(item["max_workers"], "max_workers", 1, 256)
    if len({c["id"] for c in conditions}) != len(conditions):
        raise ValueError("Condition ids must be unique")
    if {c["kind"] for c in conditions} != {"steady", "step", "burst"}:
        raise ValueError("Formal plans must include steady, step and burst conditions")
    candidates = value["native_candidates"]
    if not isinstance(candidates, list) or not 2 <= len(candidates) <= 20:
        raise ValueError("Predeclare at least two native adaptive candidates for validation tuning")
    adapted = {}
    for item in candidates:
        if not isinstance(item, dict) or set(item) != {"id", "config"}:
            raise ValueError("Native candidates need id and config")
        key = _identifier(item["id"], "native candidate id")
        if key in {"base", "selected"}:
            raise ValueError("Native candidate id is reserved for an internal experiment role")
        if key in adapted:
            raise ValueError("Native candidate ids must be unique")
        adapted[key] = read_json(_path(source.parent, item["config"], "native candidate config"))
    if len({_canonical(item) for item in adapted.values()}) != len(adapted):
        raise ValueError("Native candidates must differ; duplicate settings are not tuning")
    policy = value["policy"]
    if not isinstance(policy, dict) or set(policy) - POLICY_FIELDS:
        raise ValueError("Unknown policy setting; policy controls must be predeclared")
    bridge = validate_bridge_config({**policy, "mode": "collect", "run_id": "prepare",
                                    "output_dir": "capture", "start_paused": True})
    value["policy"] = {key: bridge[key] for key in sorted(POLICY_FIELDS)}
    value["dataset"] = str(_path(source.parent, value["dataset"], "dataset").resolve())
    return value, config, adapted


def _arms(stage: str, candidates: list[str]) -> list[dict]:
    if stage == "calibration":
        return [{"label": f"collect{s}", "mode": "adaptive", "step": None,
                 "bridge": "collect", "fixed_step": s, "source_state": "applied",
                 "adaptive_variant": "base"} for s in (1, 3, 5)]
    arms = [{"label": "target", "mode": "target", "step": None, "bridge": None,
             "source_state": "clean", "adaptive_variant": "base"}]
    arms += [{"label": f"static{s}", "mode": "static", "step": s, "bridge": None,
              "source_state": "clean", "adaptive_variant": "base"} for s in (1, 3, 5)]
    if stage == "validation":
        arms += [{"label": f"native_{key}", "mode": "adaptive", "step": None, "bridge": None,
                  "source_state": "clean", "adaptive_variant": key} for key in candidates]
    else:
        arms += [{"label": label, "mode": "adaptive", "step": None, "bridge": bridge,
                  "source_state": source, "adaptive_variant": "selected"}
                 for label, bridge, source in (("native_pristine", None, "clean"),
                                                ("native_patched", None, "applied"),
                                                ("noop", "noop", "applied"),
                                                ("observe", "observe", "applied"))]
    arms += [{"label": kind, "mode": "adaptive", "step": None, "bridge": kind,
              "source_state": "applied", "adaptive_variant": "base"} for kind in ("table", "ridge")]
    return arms


def prepare_experiment(spec_path: str | Path, output_dir: str | Path, *, allow_fixture: bool = False) -> dict:
    spec, config, adapted = _spec(spec_path)
    dataset = check_dataset(spec["dataset"], allow_fixture=allow_fixture)
    manifest = dataset["manifest"]
    fixture = manifest["contains_fixture_data"]
    if not fixture and manifest["formal_ready"] is not True:
        raise ValueError("Dataset is not ready for formal experiments")
    for role, model_key, revision_key in (("target", "model_path", "model_revision"),
                                          ("draft", "draft_model_path", "draft_model_revision")):
        pin = manifest["models"][role]
        if config[model_key] != pin["id"] or config.get(revision_key) not in (None, pin["revision"]):
            raise ValueError("Engine identity differs from the dataset model lock")
        config[revision_key] = pin["revision"]
    if spec["max_tokens"] > manifest["budgets"]["max_output_tokens"]:
        raise ValueError("Experiment output budget exceeds the tokenized dataset budget")
    root = Path(output_dir).expanduser().absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError("Experiment preparation needs a new directory")
    # Validate availability before writing a partial plan.
    for condition in spec["conditions"]:
        for split in ("train", "val", "test"):
            rows = [row for row in dataset["splits"][split] if row["length_bucket"] == condition["length_bucket"]]
            count = spec["calibration_requests"] if split == "train" else max(spec["calibration_requests"], spec["requests_per_run"])
            if len(rows) < count:
                raise ValueError(f"Insufficient {split}/{condition['length_bucket']} prompts: {len(rows)} available, {count} required")
            if any(row["input_tokens"] > config["max_input_tokens"] or row["input_tokens"] + spec["max_tokens"] > config["context_length"] for row in rows):
                raise ValueError("Prepared tokenized prompts exceed the engine profile")
    root.mkdir(parents=True)
    root = root.resolve()
    adaptive_base = read_json(config["adaptive_config"])
    config["adaptive_config"] = "adaptive.json"
    config["served_model_name"] = "specpilot-formal"
    write_json(root / "engine.json", config)
    write_json(root / "adaptive.json", adaptive_base)
    for key, adaptive in adapted.items():
        write_json(root / f"native/{key}.json", adaptive)
        # Reuse the engine's strict native config validation.
        check = dict(config, adaptive_config=f"native/{key}.json")
        write_json(root / "check-native.json", check)
        load_engine_config(root / "check-native.json")
    (root / "check-native.json").unlink()
    (root / "dataset").mkdir()
    for name in ("manifest.json", *manifest["files"]):
        source = dataset["root"] / name
        if source.is_symlink():
            raise ValueError("Dataset snapshot cannot contain symlinks")
        (root / "dataset" / name).write_bytes(source.read_bytes())
    copied = check_dataset(root / "dataset", allow_fixture=allow_fixture)
    if copied["manifest_sha256"] != dataset["manifest_sha256"]:
        raise ValueError("Dataset changed during preparation")
    spec["dataset"], spec["engine_config"] = "dataset/manifest.json", "engine.json"
    spec["native_candidates"] = [{"id": key, "config": f"native/{key}.json"} for key in adapted]
    plan = {"schema_version": 1, "kind": "specpilot_experiment", "specpilot_version": __version__,
            "created_at_utc": _now(), "fixture": fixture, "spec": spec,
            "dataset_manifest_sha256": dataset["manifest_sha256"],
            "jobs": {stage: [] for stage in STAGES}, "traces": {}, "inputs": {},
            "order_method": "Seeded arm permutation with cyclic rotations across condition/repetition blocks; all source environments stay installed.",
            "selection": {"metric": "goodput_rps", "direction": "higher", "scope": "equal_weight_condition_means",
                          "tie_break": "lexicographic label", "test_used_for_selection": False},
            "performance_claims_allowed": False}
    for stage_index, stage in enumerate(STAGES):
        splits = ("train", "val") if stage == "calibration" else (("val",) if stage == "validation" else ("test",))
        repetitions = spec["calibration_repetitions"] if stage == "calibration" else spec["repetitions"]
        count = spec["calibration_requests"] if stage == "calibration" else spec["requests_per_run"]
        arms = _arms(stage, list(adapted))
        rng = random.Random(spec["seed"] + stage_index * 100003)
        rng.shuffle(arms)
        conditions = list(spec["conditions"])
        rng.shuffle(conditions)
        block = 0
        for replicate in range(1, repetitions + 1):
            start = (replicate - 1) % len(conditions)
            round_conditions = conditions[start:] + conditions[:start]
            for split in splits:
                for condition in round_conditions:
                    trace_id = f"{stage}/{split}/{condition['id']}/r{replicate:03d}"
                    trace_name = f"traces/{trace_id}.jsonl"
                    trace_seed = int(hashlib.sha256(f"{spec['seed']}:{trace_id}".encode()).hexdigest()[:8], 16)
                    choices = [row for row in dataset["splits"][split] if row["length_bucket"] == condition["length_bucket"]]
                    rows = generate_trace(condition["kind"], count, condition["rate"], trace_seed, split,
                                          prompts=choices, max_tokens=spec["max_tokens"], temperature=0)
                    by_prompt = {row["prompt_id"]: row for row in choices}
                    for row in rows:
                        original = by_prompt[row["metadata"]["prompt_id"]]
                        row["metadata"].update(dataset_manifest_sha256=dataset["manifest_sha256"],
                                               dataset_group_id=original["group_id"], input_tokens=original["input_tokens"],
                                               length_bucket=original["length_bucket"],
                                               source="fixture" if fixture else original["source"])
                    if rows[-1]["arrival_s"] > 3600:
                        raise ValueError("Condition trace exceeds one hour of arrivals; increase its rate or lower count")
                    write_trace(root / trace_name, rows)
                    plan["traces"][trace_id] = {"path": trace_name, "sha256": _sha(root / trace_name), "offered": len(rows)}
                    offset = block % len(arms)
                    for arm in arms[offset:] + arms[:offset]:
                        job_id = f"{stage}-{split}-{condition['id']}-r{replicate:03d}-{arm['label']}"
                        plan["jobs"][stage].append({**arm, "job_id": job_id, "stage": stage, "split": split,
                                                   "condition_id": condition["id"], "replicate_id": f"r{replicate:03d}",
                                                   "trace_id": trace_id, "max_workers": condition["max_workers"]})
                    block += 1
    plan["inputs"] = {p.relative_to(root).as_posix(): _sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
    write_json(root / "plan.json", plan)
    write_json(root / "state.json", {"schema_version": 1, "plan_sha256": _sha(root / "plan.json"), "jobs": {}})
    return experiment_status(root / "plan.json")


def load_experiment(path: str | Path) -> tuple[Path, dict, dict]:
    file = Path(path).expanduser()
    if file.is_dir():
        file = file / "plan.json"
    if file.is_symlink():
        raise ValueError("Experiment plan cannot be a symlink")
    file = file.resolve()
    root, plan = file.parent, read_json(file)
    if not isinstance(plan, dict) or plan.get("schema_version") != 1 or plan.get("kind") != "specpilot_experiment" or plan.get("specpilot_version") != __version__:
        raise ValueError("Experiment plan schema or SpecPilot release differs")
    inputs = plan.get("inputs")
    if not isinstance(inputs, dict) or not {"engine.json", "adaptive.json", "dataset/manifest.json"}.issubset(inputs):
        raise ValueError("Experiment input inventory is incomplete")
    for name, digest in inputs.items():
        if _sha(_inside(root, name)) != digest:
            raise ValueError(f"Experiment input changed: {name}")
    state_path = _inside(root, "state.json")
    state = read_json(state_path)
    if not isinstance(state, dict) or state.get("plan_sha256") != _sha(file) or not isinstance(state.get("jobs"), dict):
        raise ValueError("Plan changed after preparation or journal is invalid")
    return root, plan, state


@contextmanager
def _locked(root: Path):
    import fcntl
    with _inside(root, "experiment.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another experiment command owns this bundle; only one GPU service may run") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _last(state: dict, job: dict) -> dict | None:
    history = state["jobs"].get(job["job_id"], [])
    return history[-1] if history else None


def _verify_attempt(root: Path, attempt: dict, *, require_passed: bool = False,
                    plan: dict | None = None, job: dict | None = None) -> Path:
    directory = _inside(root, attempt["path"])
    digest = attempt.get("evidence_index_sha256")
    if require_passed and (attempt["status"] != "passed" or digest is None):
        raise ValueError("Every required experiment job must have passed with retained evidence")
    if digest is not None:
        index = directory / "evidence_index.json"
        if _sha(index) != digest:
            raise ValueError("Run evidence index changed after the attempt")
        entries = read_json(index).get("files")
        if not isinstance(entries, list):
            raise ValueError("Run evidence index is incomplete")
        seen = set()
        for entry in entries:
            name = entry["path"]
            if name in seen:
                raise ValueError("Duplicate evidence index path")
            seen.add(name)
            path = _inside(directory, name)
            if _sha(path) != entry["sha256"] or path.stat().st_size != entry["bytes"]:
                raise ValueError(f"Run evidence changed: {name}")
        actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
        if actual != seen | {"evidence_index.json"}:
            raise ValueError("Run evidence inventory changed")
        result = read_json(directory / "result.json")
        snapshot = directory / "job/job.json"
        if snapshot.is_file():
            if _sha(snapshot) != attempt.get("job_sha256"):
                raise ValueError("Executed job snapshot differs from the journaled job")
            if plan is not None and job is not None:
                _assert_bundle(snapshot, root, plan, job)
        elif (require_passed or attempt["status"] not in {"failed", "blocked", "interrupted"}
              or result.get("engine_process_started") is not False or (directory / "requests").exists()):
            raise ValueError("Executed job snapshot is missing; measured evidence cannot be verified")
        if result.get("status") != attempt["status"] or (require_passed and result.get("passed") is not True):
            raise ValueError("Run result and journal disagree")
    elif require_passed:
        raise ValueError("Passed jobs require a complete evidence index")
    return directory


def _stage_attempts(root: Path, plan: dict, state: dict, stage: str) -> dict[str, tuple[dict, Path]]:
    found = {}
    for job in plan["jobs"][stage]:
        attempt = _last(state, job)
        if attempt is None:
            raise ValueError(f"{stage} is incomplete: missing {job['job_id']}")
        found[job["job_id"]] = (attempt, _verify_attempt(root, attempt, require_passed=True, plan=plan, job=job))
    return found


def _training(root: Path, plan: dict, state: dict) -> dict:
    file = _inside(root, "models/training.json")
    value = read_json(file)
    if value.get("plan_sha256") != state["plan_sha256"] or value.get("fixture") is not plan["fixture"]:
        raise ValueError("Training artifacts belong to a different plan")
    for name, digest in value["files"].items():
        if _sha(_inside(root / "models", name)) != digest:
            raise ValueError("A trained model or calibration input changed")
    attempts = _stage_attempts(root, plan, state, "calibration")
    actual = {key: value[0]["evidence_index_sha256"] for key, value in attempts.items()}
    if value["calibration_evidence"] != actual:
        raise ValueError("Calibration evidence changed after fitting")
    return value


def _frozen(root: Path, plan: dict, state: dict) -> dict:
    lock = read_json(_inside(root, "freeze.lock.json"))
    if _sha(_inside(root, "freeze.json")) != lock.get("sha256"):
        raise ValueError("Frozen selection changed; use a new experiment for a revised protocol")
    frozen = read_json(root / "freeze.json")
    if frozen.get("plan_sha256") != state["plan_sha256"] or frozen.get("training_sha256") != _sha(root / "models/training.json"):
        raise ValueError("Frozen training or plan identity changed")
    _training(root, plan, state)
    attempts = _stage_attempts(root, plan, state, "validation")
    if frozen["validation_evidence"] != {key: value[0]["evidence_index_sha256"] for key, value in attempts.items()}:
        raise ValueError("Validation changed after selection was frozen")
    for name, digest in frozen["validation_artifacts"].items():
        if _sha(_inside(root, name)) != digest:
            raise ValueError("Frozen validation report or correctness evidence changed")
    return frozen


def _job_contract(root: Path, plan: dict, job: dict, frozen: dict | None = None) -> tuple[dict, dict | None, dict]:
    spec = plan["spec"]
    config = read_json(root / "engine.json")
    config["python_executable"] = spec["pristine_python"] if job["source_state"] == "clean" else spec["patched_python"]
    variant = job["adaptive_variant"]
    if variant == "selected":
        if frozen is None:
            if not (root / "freeze.lock.json").is_file():
                raise ValueError("Test job needs a frozen native selection")
            lock = read_json(root / "freeze.lock.json")
            if _sha(root / "freeze.json") != lock.get("sha256"):
                raise ValueError("Frozen selection changed")
            frozen = read_json(root / "freeze.json")
        variant = frozen["selected_native"]
    config["adaptive_config"] = str(root / ("adaptive.json" if variant == "base" else f"native/{variant}.json"))
    bridge = None
    if job["bridge"]:
        mode = job["bridge"]
        bridge = {**spec["policy"], "schema_version": 1, "sglang_version": config["sglang_version"],
                  "mode": mode, "timing": "cuda_sync" if mode == "collect" else "none",
                  "run_id": job["job_id"], "output_dir": "capture", "split": job["split"],
                  "fixed_step": job.get("fixed_step", 3), "start_paused": True,
                  "model_path": str(root / f"models/{mode}.json") if mode in {"table", "ridge"} else None,
                  "allow_fixture_model": plan["fixture"]}
    tokenizer = read_json(root / "dataset/manifest.json")["tokenizer"]
    execution = {"max_workers": job["max_workers"], "slo": spec["slo"],
                 "warmup_requests": spec["warmup_requests"], "timeout_s": spec["timeout_s"],
                 "expected_patch_state": job["source_state"], "fixture": plan["fixture"],
                 "dataset_manifest_sha256": plan["dataset_manifest_sha256"],
                 "tokenizer_versions": {"transformers": tokenizer["transformers_version"],
                                        "tokenizers": tokenizer["tokenizers_version"]}}
    return config, bridge, execution


def _assert_bundle(path: Path, root: Path, plan: dict, job: dict, frozen: dict | None = None) -> None:
    """A self-consistent job is insufficient: it must be the planned arm."""
    actual = load_job(path)
    config, bridge, execution = _job_contract(root, plan, job, frozen)
    if (actual["manifest"]["mode"] != job["mode"] or actual["manifest"]["step"] != job["step"]
            or actual["manifest"].get("execution") != execution):
        raise ValueError("Prepared job execution contract differs from its planned arm")
    actual_config = dict(actual["config"])
    actual_config["adaptive_config"] = config["adaptive_config"]
    if actual_config != config or read_json(actual["root"] / "adaptive.json") != read_json(config["adaptive_config"]):
        raise ValueError("Prepared job engine or native settings differ from its planned arm")
    if _sha(actual["root"] / "trace.jsonl") != plan["traces"][job["trace_id"]]["sha256"]:
        raise ValueError("Prepared job trace differs from the frozen experiment trace")
    if (bridge is None) != (actual["bridge"] is None):
        raise ValueError("Prepared job bridge presence differs from its planned arm")
    if bridge is not None:
        expected_bridge = validate_bridge_config(bridge, base_dir=root)
        ignored = {"output_dir", "model_path"}
        if ({k: v for k, v in actual["bridge"].items() if k not in ignored}
                != {k: v for k, v in expected_bridge.items() if k not in ignored}):
            raise ValueError("Prepared job bridge settings differ from its planned arm")
        if expected_bridge["model_path"] is not None and _sha(actual["root"] / "policy.json") != _sha(Path(expected_bridge["model_path"])):
            raise ValueError("Prepared job predictor differs from the frozen trained model")


def _job_bundle(root: Path, plan: dict, job: dict, frozen: dict | None) -> Path:
    output = _inside(root, f"jobs/{job['job_id']}")
    if output.exists():
        _assert_bundle(output / "job.json", root, plan, job, frozen)
        return output / "job.json"
    config, bridge, execution = _job_contract(root, plan, job, frozen)
    recipe = _inside(root, f"recipes/{job['job_id']}")
    if recipe.exists():
        raise ValueError("An incomplete job recipe exists; retain it and prepare a new experiment")
    recipe.mkdir(parents=True)
    write_json(recipe / "engine.json", config)
    bridge_path = recipe / "bridge.json" if bridge is not None else None
    if bridge is not None:
        write_json(bridge_path, bridge)
    prepare_job(str(recipe / "engine.json"), str(output), mode=job["mode"], step=job["step"],
                bridge_config_path=str(bridge_path) if bridge_path else None,
                trace_path=str(root / plan["traces"][job["trace_id"]]["path"]),
                execution=execution)
    _assert_bundle(output / "job.json", root, plan, job, frozen)
    return output / "job.json"


def _preflight_identity(result: dict) -> dict:
    """Reported stable properties only; no device attestation or memory-fit claim."""
    environment = result.get("environment") or {}
    torch = environment.get("torch") or {}
    identity = {"python": (environment.get("python") or {}).get("version"),
                "sglang": environment.get("sglang_version"),
                "torch": torch.get("version"), "cuda_runtime": torch.get("cuda_runtime"),
                "tokenizer_versions": result.get("tokenizer_versions")}
    if any(not isinstance(identity[key], str) or not identity[key].strip()
           for key in ("python", "sglang", "torch", "cuda_runtime")):
        raise ValueError("Complete Python, SGLang, PyTorch and CUDA runtime versions are required")
    devices = torch.get("gpus")
    if not isinstance(devices, list) or len(devices) != 1 or not isinstance(devices[0], dict):
        raise ValueError("One completely identified CUDA device is required")
    device = devices[0]
    capability = device.get("compute_capability")
    if (not isinstance(device.get("name"), str) or not device["name"].strip()
            or type(device.get("total_memory_bytes")) is not int or device["total_memory_bytes"] <= 0
            or not isinstance(capability, list) or len(capability) != 2
            or any(type(value) is not int or value < 0 for value in capability)):
        raise ValueError("GPU name, memory capacity and compute capability must be reported")
    identity["device"] = {key: device[key] for key in ("name", "total_memory_bytes", "compute_capability")}
    return identity


def preflight_experiment(plan_path: str | Path) -> dict:
    """Read-only prerequisite checks for both environments before calibration.

    Temporary job snapshots reuse the formal runner's checks. The pristine
    native adaptive arm checks the widest unpatched API; collect3 checks the
    patched bridge API. Native candidates were already validated by prepare.
    This never starts an engine, changes the journal, or replaces run-time gates.
    """
    root, plan, state = load_experiment(plan_path)
    result = {"schema_version": 1, "specpilot_version": __version__,
              "observed_at_utc": _now(), "scope": "frozen_experiment_host_prerequisites",
              "plan_sha256": state["plan_sha256"], "dataset_manifest_sha256": plan["dataset_manifest_sha256"],
              "status": "blocked", "ready": False, "fixture": plan["fixture"],
              "cases": [], "blockers": [], "environment_match": None,
              "engine_process_started": False, "model_access_verified": False,
              "model_memory_fit_verified": False, "gpu_model_execution_verified": False,
              "performance_claims_allowed": False, "plan_modified": False,
              "limitations": ["Readiness covers prerequisites, not model access, memory fit, kernels or graph execution.",
                              "Matching reported GPU properties do not independently attest the same physical device.",
                              "Every actual job repeats its preflight and runtime checks; this report is not a permanent approval."]}
    if plan["fixture"]:
        result["blockers"].append("formal_dataset: fixture plans cannot execute GPU experiments")
        return result
    checked = check_dataset(root / "dataset")
    if checked["manifest_sha256"] != plan["dataset_manifest_sha256"]:
        raise ValueError("Frozen dataset identity changed")
    pristine = sorted((job for job in plan["jobs"]["validation"] if job["source_state"] == "clean"
                       and job["mode"] == "adaptive" and job["bridge"] is None), key=lambda job: job["job_id"])
    patched = [job for job in plan["jobs"]["calibration"] if job["label"] == "collect3"]
    if not pristine or not patched:
        raise ValueError("The frozen plan lacks required pristine adaptive and patched collection controls")
    with tempfile.TemporaryDirectory(prefix="specpilot-experiment-preflight-") as temporary:
        for name, job in (("pristine", pristine[0]), ("patched", patched[0])):
            directory = Path(temporary) / name
            config, bridge, execution = _job_contract(root, plan, job)
            engine_path = write_json(directory / "recipe/engine.json", config)
            bridge_path = write_json(directory / "recipe/bridge.json", bridge) if bridge is not None else None
            bundle = prepare_job(str(engine_path), str(directory / "job"), mode=job["mode"], step=job["step"],
                                 bridge_config_path=str(bridge_path) if bridge_path else None,
                                 trace_path=str(root / plan["traces"][job["trace_id"]]["path"]), execution=execution)
            check = preflight_job(bundle["job_path"])
            result["cases"].append({"name": name, "representative_job_id": job["job_id"], "preflight": check})
            result["blockers"].extend(f"{name}: {message}" for message in check["blockers"])
    if all(case["preflight"]["ready"] for case in result["cases"]):
        try:
            identities = [_preflight_identity(case["preflight"]) for case in result["cases"]]
            result["environment_match"] = identities[0] == identities[1]
            result["observed_identities"] = dict(zip(("pristine", "patched"), identities))
            if not result["environment_match"]:
                result["blockers"].append("controlled_environments: pristine and patched software/device properties differ")
            observed = [case["preflight"]["observed_python_executable"] for case in result["cases"]]
            if observed[0] == observed[1]:
                result["blockers"].append("controlled_environments: both profiles resolved to the same Python environment")
        except ValueError as exc:
            result["blockers"].append(f"controlled_environments: {exc}")
    # Detect a modified frozen plan/input set during the probes. A concurrent
    # run may update its journal; preflight itself never writes that journal.
    _, _, after = load_experiment(root)
    if after["plan_sha256"] != state["plan_sha256"]:
        raise ValueError("Frozen plan changed during preflight")
    result["ready"] = not result["blockers"]
    result["status"] = "ready" if result["ready"] else "blocked"
    return result


def run_stage(plan_path: str | Path, stage: str, *, max_jobs: int | None = None,
              retry_failed: bool = False) -> dict:
    if stage not in STAGES:
        raise ValueError("Stage must be calibration, validation or test")
    if max_jobs is not None:
        _int(max_jobs, "max_jobs", 1, 100000)
    root, plan, state = load_experiment(plan_path)
    with _locked(root):
        # Read the journal again after acquiring ownership.
        root, plan, state = load_experiment(root)
        if stage == "calibration" and (root / "models").exists():
            raise ValueError("Calibration is immutable after fitting; start a new plan to collect more")
        if stage == "validation" and (root / "freeze.json").exists():
            raise ValueError("Validation is immutable after freeze")
        if stage != "calibration":
            _training(root, plan, state)
        frozen = _frozen(root, plan, state) if stage == "test" else None
        executed = 0
        for job in plan["jobs"][stage]:
            previous = _last(state, job)
            if previous and previous["status"] == "passed":
                _verify_attempt(root, previous, require_passed=True, plan=plan, job=job)
                continue
            if previous and not retry_failed:
                continue
            if max_jobs is not None and executed >= max_jobs:
                break
            # Recheck immutable inputs between independent engine processes.
            load_experiment(root)
            if stage != "calibration":
                _training(root, plan, state)
            if stage == "test":
                frozen = _frozen(root, plan, state)
            history = state["jobs"].setdefault(job["job_id"], [])
            relative = f"runs/{job['job_id']}/attempt-{len(history) + 1:03d}"
            attempt = {"path": relative, "status": "running", "started_at_utc": _now(),
                       "evidence_index_sha256": None, "job_sha256": None, "error": None}
            history.append(attempt)
            write_json(root / "state.json", state)
            directory = _inside(root, relative)
            try:
                bundle = _job_bundle(root, plan, job, frozen)
                attempt["job_sha256"] = _sha(bundle)
                result = run_job(bundle, directory, startup_timeout_s=plan["spec"]["startup_timeout_s"],
                                 request_timeout_s=plan["spec"]["timeout_s"])
                attempt.update(status=result["status"], error=result.get("error"))
            except KeyboardInterrupt:
                attempt.update(status="interrupted", error="Interrupted while preparing or executing the job")
            except Exception as exc:
                attempt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            finally:
                attempt["finished_at_utc"] = _now()
                if (directory / "evidence_index.json").is_file():
                    attempt["evidence_index_sha256"] = _sha(directory / "evidence_index.json")
                if attempt["status"] == "passed":
                    try:
                        _verify_attempt(root, attempt, require_passed=True, plan=plan, job=job)
                    except Exception as exc:
                        attempt.update(status="failed", error=f"Evidence verification: {exc}")
                write_json(root / "state.json", state)
            executed += 1
            # Missing host prerequisites should not waste identical probes or
            # start a long cascade. Other failures stay in the planned matrix.
            if attempt["status"] in {"blocked", "interrupted"}:
                break
        status = experiment_status(root)
        status["executed_this_command"] = executed
        return status


def fit_experiment(plan_path: str | Path) -> dict:
    root, plan, state = load_experiment(plan_path)
    with _locked(root):
        root, plan, state = load_experiment(root)
        if (root / "freeze.json").exists() or any(state["jobs"].get(job["job_id"]) for job in plan["jobs"]["validation"]):
            raise ValueError("Fit must finish before validation begins")
        if (root / "models/training.json").exists():
            return _training(root, plan, state)
        attempts = _stage_attempts(root, plan, state, "calibration")
        output = root / "models"
        if output.exists():
            raise ValueError("Partial fitting output exists; preserve it and use a new plan")
        output.mkdir()
        captures = [str(path / "capture") for _, path in attempts.values()]
        merge = merge_captures(captures, output / "rounds.jsonl", allow_fixture=plan["fixture"])
        if merge["splits"].get("test", 0):
            raise ValueError("Test rounds cannot enter fitting or validation selection")
        for kind, fit in (("table", fit_table), ("ridge", fit_ridge)):
            fit(output / "rounds.jsonl", output / f"{kind}.json", allow_fixture=plan["fixture"])
            model = load_predictor(output / f"{kind}.json")
            if model.metadata["training"]["row_counts"]["test"] != 0:
                raise ValueError("A trained model includes test observations")
            if not plan["fixture"] and model.metadata["environment_binding"]["status"] != "bound":
                raise ValueError("Formal policies must be bound to audited calibration provenance")
        files = {p.name: _sha(p) for p in sorted(output.iterdir()) if p.is_file()}
        record = {"schema_version": 1, "plan_sha256": state["plan_sha256"], "fixture": plan["fixture"],
                  "created_at_utc": _now(), "files": files,
                  "calibration_evidence": {key: value[0]["evidence_index_sha256"] for key, value in attempts.items()},
                  "test_used_for_fit": False, "performance_claims_allowed": False}
        write_json(output / "training.json", record)
        return record


def _environment(root: Path, plan: dict, directory: Path | None) -> dict:
    config = read_json(root / "engine.json")
    shared = {"profile": {key: config.get(key) for key in PROFILE_FIELDS},
              "dataset_manifest_sha256": plan["dataset_manifest_sha256"], "fixture": plan["fixture"]}
    if directory is None or not (directory / "preflight.json").is_file():
        return {**shared, "runtime_observation": "unavailable"}
    preflight = read_json(directory / "preflight.json")
    env = preflight.get("environment") or {}
    torch = env.get("torch") or {}
    nvidia = env.get("nvidia_smi") or {}
    # Neither free memory nor absolute interpreter/installation paths are
    # controlled identity fields. Source patch state intentionally varies by arm.
    shared["runtime"] = {"torch": torch.get("version"), "cuda_runtime": torch.get("cuda_runtime"),
                         "gpus": torch.get("gpus"), "sglang": env.get("sglang_version"),
                         "driver_versions": sorted({str(d.get("driver_version")) for d in nvidia.get("gpus", [])}),
                         "tokenizer_versions": preflight.get("tokenizer_versions")}
    if (directory / "readiness.json").is_file():
        runtime = read_json(directory / "readiness.json").get("server_info", {}).get("configuration", {})
        shared["runtime"]["backend"] = {name: runtime.get(name) for name in
                                         ("attention_backend", "prefill_attention_backend", "decode_attention_backend",
                                          "disable_cuda_graph_padding")}
    return shared


def comparison_manifest(plan_path: str | Path, stage: str) -> dict:
    if stage not in {"validation", "test"}:
        raise ValueError("Only validation and test stages compare serving performance")
    root, plan, state = load_experiment(plan_path)
    records = []
    for job in plan["jobs"][stage]:
        attempt = _last(state, job)
        directory = _verify_attempt(root, attempt, plan=plan, job=job) if attempt else None
        run = directory / "requests" if directory else None
        trace = plan["traces"][job["trace_id"]]
        entry = {"label": job["label"], "condition_id": job["condition_id"],
                        "replicate_id": job["replicate_id"], "stage": stage,
                        "pair_id": f"{stage}/{job['condition_id']}/{job['replicate_id']}",
                        "run_dir": str(run) if run and (run / "metadata.json").is_file() else None,
                        "status": (attempt["status"] if attempt["status"] in {"passed", "failed", "blocked"} else "failed") if attempt else "missing",
                        "environment": _environment(root, plan, directory),
                        "expected": {"trace_sha256": trace["sha256"], "model": "specpilot-formal",
                                     "slo": plan["spec"]["slo"], "offered": trace["offered"],
                                     "max_workers": job["max_workers"], "timeout_s": plan["spec"]["timeout_s"]}}
        records.append(entry)
        # A failed measured attempt cannot disappear when a retry succeeds.
        # Keeping it as an unmatched failed attempt suppresses a falsely clean
        # CI and prevents validation selection after outcome-based retries.
        for index, prior in enumerate(state["jobs"].get(job["job_id"], [])[:-1], 1):
            prior_dir = _verify_attempt(root, prior, plan=plan, job=job)
            prior_run = prior_dir / "requests"
            if (prior_run / "metadata.json").is_file():
                records.append({**entry, "replicate_id": f"{job['replicate_id']}_prior{index:03d}",
                                "pair_id": f"{stage}/{job['condition_id']}/{job['replicate_id']}/prior{index:03d}",
                                "status": "failed", "run_dir": str(prior_run),
                                "environment": _environment(root, plan, prior_dir)})
    return {"schema_version": 1, "baseline": "target", "runs": records,
            "retry_accounting": "Earlier measured failures remain as failed attempts; retries do not erase coverage gaps"}


def compare_experiment(plan_path: str | Path, stage: str, output_path: str | Path, *,
                       bootstrap_samples: int = 2000, seed: int = 0, baseline: str = "target") -> dict:
    root, plan, state = load_experiment(plan_path)
    if stage == "test":
        frozen = _frozen(root, plan, state)
        if baseline == "best_static":
            baseline = frozen["selected_static"]
    elif baseline == "best_static":
        raise ValueError("best_static is a frozen test baseline, not a validation input")
    manifest = comparison_manifest(root, stage)
    return write_comparison(manifest, output_path, baseline=baseline, bootstrap_samples=bootstrap_samples, seed=seed)


def collect_experiment(plan_path: str | Path, output_dir: str | Path, *, bootstrap_samples: int = 2000) -> dict:
    """Collect the complete planned matrix, including failures and correctness."""
    root, plan, state = load_experiment(plan_path)
    _int(bootstrap_samples, "bootstrap_samples", 100, 100000)
    with _locked(root):
        root, plan, state = load_experiment(root)
        frozen = _frozen(root, plan, state)
        output = Path(output_dir).expanduser().absolute()
        if output.exists() or output.is_symlink():
            raise FileExistsError("Collected reports need a new directory")
        output.mkdir(parents=True)
        status = experiment_status(root)
        complete = status["stages"]["test"]["complete"]
        agreement = {"schema_version": 1, "complete": complete, "passed": False, "results": []}
        if complete:
            attempts = _stage_attempts(root, plan, state, "test")
            agreement["results"] = _agreement(root, plan, attempts, "test")
            agreement["passed"] = all(item["passed"] for item in agreement["results"])
        else:
            agreement["reason"] = "Test matrix is incomplete; missing/failed jobs remain in statistical reports"
        write_json(output / "correctness.json", agreement)
        manifest = comparison_manifest(root, "test")
        write_json(output / "comparison_manifest.json", manifest)
        write_json(output / "attempt_history.json", {"schema_version": 1, "jobs": state["jobs"],
                                                    "measured_failures_retained_in_comparisons": True})
        report_files = []
        for alias, baseline in (("target", "target"), ("best_static", frozen["selected_static"]),
                                 ("native", "native_pristine")):
            data = write_comparison(manifest, output / f"against_{alias}.html", baseline=baseline,
                                    bootstrap_samples=bootstrap_samples, seed=plan["spec"]["seed"])
            write_json(output / f"against_{alias}.json", data)
            report_files.extend([f"against_{alias}.html", f"against_{alias}.json"])
        result = {"schema_version": 1, "created_at_utc": _now(), "complete": complete,
                  "correctness_passed": agreement["passed"], "fixture": plan["fixture"],
                  "output_dir": str(output.resolve()), "status": status,
                  "selected_static": frozen["selected_static"], "selected_native": frozen["selected_native"],
                  "freeze_sha256": _sha(root / "freeze.json"),
                  "reports": report_files, "gpu_execution_independently_verified": False,
                  "performance_claims_allowed": False,
                  "limitations": ["Repeated-run intervals are conditional on the declared dataset and controlled settings.",
                                  "Correctness checks are greedy HTTP text/usage agreement, not token-ID equivalence.",
                                  "Fixture measurements cannot support GPU performance conclusions."]}
        write_json(output / "collection.json", result)
        write_json(output / "files.json", {p.name: _sha(p) for p in sorted(output.iterdir()) if p.is_file()})
        return result


def _agreement(root: Path, plan: dict, attempts: dict, stage: str) -> list[dict]:
    by_key = {(job["condition_id"], job["replicate_id"], job["label"]): job for job in plan["jobs"][stage]}
    results = []
    for job in plan["jobs"][stage]:
        if job["label"] == "target":
            continue
        target = by_key[(job["condition_id"], job["replicate_id"], "target")]
        result = check_greedy_text(attempts[target["job_id"]][1] / "requests",
                                  attempts[job["job_id"]][1] / "requests",
                                  root / plan["traces"][job["trace_id"]]["path"])
        results.append({"job_id": job["job_id"], "reference": target["job_id"], **result})
    return results


def freeze_experiment(plan_path: str | Path) -> dict:
    root, plan, state = load_experiment(plan_path)
    with _locked(root):
        root, plan, state = load_experiment(root)
        if (root / "freeze.json").exists():
            return _frozen(root, plan, state)
        if any(state["jobs"].get(job["job_id"]) for job in plan["jobs"]["test"]):
            raise ValueError("Cannot freeze after test execution has begun")
        _training(root, plan, state)
        attempts = _stage_attempts(root, plan, state, "validation")
        comparisons = comparison_manifest(root, "validation")
        report = compare_runs(comparisons, seed=plan["spec"]["seed"])
        # All arms must have matching runtime and workload identity, even if a
        # particular arm is not part of the static/native selection.
        for group in report["groups"]:
            for arm in group["arms"]:
                if (arm["usable_runs"] != arm["planned_runs"]
                        or arm["metrics"]["goodput_rps"]["count"] != arm["planned_runs"]):
                    raise ValueError("Validation has unusable or mismatched runs; retain failures before freezing")
            for comparison in group["comparisons"]:
                if (not comparison["controlled_context_consistent"]
                        or comparison["complete_pairs"] != comparison["expected_pairs"]):
                    raise ValueError("Validation has incomplete pairing or uncontrolled context drift")
        environments = {_canonical(entry["environment"]) for entry in comparisons["runs"]}
        if len(environments) != 1:
            raise ValueError("Validation environment changed across arms or conditions")
        agreement = _agreement(root, plan, attempts, "validation")
        write_json(root / "validation_correctness.json", {"schema_version": 1, "results": agreement,
                                                         "passed": all(item["passed"] for item in agreement)})
        if not all(item["passed"] for item in agreement):
            raise ValueError("Greedy validation agreement failed; selection is not frozen")
        labels = ["static1", "static3", "static5", *[f"native_{c['id']}" for c in plan["spec"]["native_candidates"]]]
        scores = {}
        for label in labels:
            values = []
            for group in report["groups"]:
                arm = next(item for item in group["arms"] if item["label"] == label)
                value = arm["metrics"]["goodput_rps"]["mean"]
                if value is None or not math.isfinite(value):
                    raise ValueError("Validation selection metric has incomplete coverage")
                values.append(value)
            scores[label] = mean(values)
        static = min((key for key in scores if key.startswith("static")), key=lambda key: (-scores[key], key))
        native = min((key for key in scores if key.startswith("native_")), key=lambda key: (-scores[key], key))
        write_json(root / "validation_comparison.json", report)
        frozen = {"schema_version": 1, "created_at_utc": _now(), "plan_sha256": state["plan_sha256"],
                  "training_sha256": _sha(root / "models/training.json"), "fixture": plan["fixture"],
                  "selected_static": static, "selected_native": native.removeprefix("native_"),
                  "selection": plan["selection"], "validation_scores": scores,
                  "tied_labels": {"static": [key for key in scores if key.startswith("static") and scores[key] == scores[static]],
                                  "native": [key for key in scores if key.startswith("native_") and scores[key] == scores[native]]},
                  "policy": plan["spec"]["policy"], "slo": plan["spec"]["slo"],
                  "validation_evidence": {key: value[0]["evidence_index_sha256"] for key, value in attempts.items()},
                  "validation_artifacts": {name: _sha(root / name) for name in
                                           ("validation_comparison.json", "validation_correctness.json")},
                  "test_used_for_selection": False, "performance_claims_allowed": False}
        write_json(root / "freeze.json", frozen)
        write_json(root / "freeze.lock.json", {"sha256": _sha(root / "freeze.json")})
        return frozen


def experiment_status(plan_path: str | Path) -> dict:
    root, plan, state = load_experiment(plan_path)
    stages = {}
    for stage, jobs in plan["jobs"].items():
        statuses = Counter((_last(state, job) or {}).get("status", "missing") for job in jobs)
        stages[stage] = {"planned": len(jobs), "status_counts": dict(statuses),
                         "complete": statuses.get("passed", 0) == len(jobs)}
    return {"schema_version": 1, "plan_path": str(root / "plan.json"), "fixture": plan["fixture"],
            "plan_sha256": state["plan_sha256"], "inputs_verified": True, "stages": stages,
            "models_present": (root / "models/training.json").is_file(),
            "selection_frozen": (root / "freeze.lock.json").is_file(),
            "software_workflow_only": plan["fixture"], "gpu_execution_independently_verified": False,
            "performance_claims_allowed": False}
