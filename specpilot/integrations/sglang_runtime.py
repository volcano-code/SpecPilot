"""Explicit hooks for the exact v0.5.22 EAGLE V2 source patch.

Supported lane: one CUDA device, TP/PP/DP=1, no scheduler overlap, greedy text.
CUDA-sync calibration times the complete worker forward including draft extend.
Only the later scheduler hook counts outputs retained through the stop position.
This module never replaces a sampler or mutates output/KV tensors.
"""

from __future__ import annotations

import atexit
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Callable

from .. import __version__
from ..binding import validate_runtime_compatibility
from ..bridge_config import STEPS, load_bridge_config, validate_bridge_config
from ..modeling import load_predictor
from ..observer import RoundObserver
from ..policy import CostAwarePolicy, Decision, Observation
from ..rounds import RoundRecord, integer, strict_json_loads

logger = logging.getLogger(__name__)
BRIDGE_ENV = "SPECPILOT_BRIDGE_CONFIG"


class BridgeError(RuntimeError):
    pass


def validate_capabilities(values: dict) -> None:
    required_one = ("tp_size", "pp_size", "dp_size", "attn_dp_size", "attn_cp_size",
                    "dcp_size", "nnodes", "num_continuous_decode_steps")
    for name in required_one:
        if values.get(name) != 1 or isinstance(values.get(name), bool):
            raise BridgeError(f"SpecPilot bridge requires resolved {name}=1")
    if values.get("disable_overlap_schedule") is not True:
        raise BridgeError("SpecPilot bridge requires --disable-overlap-schedule")
    if values.get("speculative_algorithm") != "EAGLE3" or values.get("speculative_eagle_topk") != 1:
        raise BridgeError("SpecPilot bridge requires EAGLE3 with topk=1")
    if values.get("speculative_adaptive") is not True:
        raise BridgeError("SpecPilot bridge requires native adaptive states to be prebuilt")
    if values.get("speculative_use_block_verification") is not False:
        raise BridgeError("Block verification is outside this bridge's supported lane")
    if values.get("dtype") not in {"bfloat16", "torch.bfloat16"}:
        raise BridgeError("The initial bridge profile requires BF16")
    if values.get("kv_cache_dtype") not in {"bfloat16", "torch.bfloat16"}:
        raise BridgeError("The initial bridge profile requires BF16 KV cache")
    if not str(values.get("device", "")).startswith("cuda"):
        raise BridgeError("This runtime bridge requires a CUDA device")
    if values.get("load_format") == "dummy" or values.get("draft_load_format") == "dummy":
        raise BridgeError("Dummy weights cannot produce engine calibration data")
    simulated = values.get("simulate_accept_length", 0)
    if (isinstance(simulated, bool) or not isinstance(simulated, (int, float))
            or not math.isfinite(simulated) or simulated > 0):
        raise BridgeError("Simulated acceptance cannot produce engine calibration data")


def _list(value: Any) -> list:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value)


def _retained_length(request: Any) -> int:
    return len(request.output_ids_through_stop)


def prompt_token_fingerprint(request: Any) -> str:
    tokens = _list(request.origin_input_ids)
    if not tokens:
        raise BridgeError("Text request needs nonempty origin_input_ids")
    for token in tokens:
        integer(token, "origin token")
    encoded = json.dumps(tokens, separators=(",", ":"), allow_nan=False).encode()
    return "token-ids-sha256:" + hashlib.sha256(encoded).hexdigest()


@dataclass
class RoundTicket:
    sequence: int
    requests: tuple[Any, ...]
    prompt_ids: tuple[str, ...]
    before_lengths: tuple[int, ...]
    observation: Observation
    decision: Decision
    planned_graph: bool
    started_s: float | None
    producer_before_ms: float
    executed_step: int | None = None
    forward_ms: float | None = None
    actual_target_padded: int | None = None
    target_graph_used: bool | None = None
    finished: bool = False
    committed: bool = False
    graph_matches: bool = True
    timing_error: str | None = None


class PolicyAdapter:
    """Use the upstream state controller; never switch from a commit callback.

    No-op and observe delegate native semantics unchanged. Cost/fixed modes
    return a pre-round choice at get_steps_for_batch and return None on verify.
    All configured capture buckets are used for every candidate, removing
    native graph pruning as a confound in the controlled modes.
    """

    def __init__(self, native: Any, bridge: "SGLangRoundBridge") -> None:
        self.native = native
        self.bridge = bridge
        self.graph_bs: list[int] | None = None
        self.selected_step = bridge.config["fixed_step"]

    @property
    def candidate_steps(self) -> list[int]:
        candidates = list(self.native.candidate_steps)
        if sorted(candidates) != list(STEPS) or any(isinstance(x, bool) for x in candidates):
            raise BridgeError("Native adaptive candidates must be exactly [1,3,5]")
        return list(STEPS)

    def set_cuda_graph_bs(self, cuda_graph_bs: list[int] | None) -> None:
        if cuda_graph_bs is not None:
            values = list(cuda_graph_bs)
            if not values or values != sorted(set(values)):
                raise BridgeError("Capture batches must be sorted and nonempty")
            for value in values:
                integer(value, "capture batch", minimum=1)
            self.graph_bs = values
        else:
            self.graph_bs = None
        self.native.set_cuda_graph_bs(cuda_graph_bs)

    def cuda_graph_bs_for_step(self, step: int) -> list[int] | None:
        if step not in STEPS:
            raise BridgeError("Unregistered step requested")
        if self.bridge.config["mode"] in {"noop", "observe"}:
            return self.native.cuda_graph_bs_for_step(step)
        return None if self.graph_bs is None else list(self.graph_bs)

    def get_steps_for_batch(self, batch_size: int) -> int:
        if self.bridge.config["mode"] in {"noop", "observe"}:
            return self.native.get_steps_for_batch(batch_size)
        return self.selected_step

    def on_verify_complete(self, num_correct_drafts_per_req: list[int], batch_size: int) -> int | None:
        if self.bridge.config["mode"] in {"noop", "observe"}:
            return self.native.on_verify_complete(num_correct_drafts_per_req, batch_size)
        # History is updated only after EOS-aware commit in after_commit().
        return None


class SGLangRoundBridge:
    def __init__(self, worker: Any, config: dict, *, observer: RoundObserver,
                 source: str = "engine", synchronize: Callable[[], None] | None = None,
                 clock: Callable[[], float] = time.perf_counter, predictor: Any = None,
                 runtime_provenance: dict | None = None) -> None:
        self.config = validate_bridge_config(config)
        if source not in {"engine", "fixture"}:
            raise BridgeError("Explicit engine/fixture source required")
        self.worker, self.observer, self.source = worker, observer, source
        self.synchronize, self.clock = synchronize, clock
        if self.config["timing"] == "cuda_sync" and synchronize is None:
            raise BridgeError("cuda_sync timing needs an explicit device synchronization function")
        controller = getattr(worker, "adaptive_controller", None)
        if controller is None:
            raise BridgeError("Native adaptive controller missing")
        self.adapter = PolicyAdapter(controller.params, self)
        self.adapter.candidate_steps  # Validate before replacing the installed policy.
        self.predictor = predictor
        self.binding_validation = None
        if self.config["mode"] in {"table", "ridge"}:
            if predictor is None:
                self.predictor = load_predictor(self.config["model_path"])
            if self.predictor.metadata.get("kind") != self.config["mode"]:
                raise BridgeError("Requested mode and cost model kind differ")
            if self.predictor.contains_fixture_data and not self.config["allow_fixture_model"]:
                raise BridgeError("Fixture-trained runtime model requires explicit allow_fixture_model")
            if source == "engine":
                if self.predictor.contains_fixture_data:
                    raise BridgeError("Fixture-trained policy must retain fixture runtime provenance")
                if runtime_provenance is None:
                    raise BridgeError("Engine cost policy requires runtime environment provenance before activation")
                try:
                    self.binding_validation = validate_runtime_compatibility(
                        self.predictor.metadata, runtime_provenance, self.config)
                except ValueError as exc:
                    raise BridgeError(str(exc)) from exc
        self.policy = (None if self.predictor is None else CostAwarePolicy(
            self.predictor, STEPS, fallback_step=self.config["fallback_step"],
            min_support=self.config["min_support"], max_uncertainty=self.config["max_uncertainty"],
            min_dwell_rounds=self.config["min_dwell_rounds"], switch_penalty_ms=self.config["switch_penalty_ms"],
            min_relative_gain=self.config["min_relative_gain"]))
        self.pending: RoundTicket | None = None
        self.sequence = 0
        self.history: dict[int, float] = {}
        self.dwell_rounds = 0
        self.last_executed_step: int | None = None
        self.prompt_cache: dict[str, str] = {}
        self.disabled = False
        self.closed = False
        self.armed = not self.config["start_paused"]
        self.counters = {"decode_started": 0, "decode_committed": 0, "rows_enqueued": 0,
                         "rows_excluded": 0, "observer_errors": 0, "observer_drops": 0,
                         "round_aborts": 0, "noop_forwards": 0, "decisions": 0,
                         "unarmed_decode_forwards": 0,
                         "decision_ms": 0.0, "hook_wall_ms": 0.0}
        controller.params = self.adapter
        self._audit({"event": "bridge_ready", "mode": self.config["mode"], "source": source,
                     "timing": self.config["timing"], "native_sampler_modified": False,
                     "environment_binding": self.binding_validation})

    def _audit(self, value: dict) -> None:
        try:
            if not self.observer.audit(value):
                self.counters["observer_drops"] += 1
        except Exception:
            self.counters["observer_errors"] += 1
            self.disabled = True
            logger.error("SpecPilot observer failed; controlled policy will use its fixed fallback")

    def _validate_request(self, request: Any) -> None:
        if getattr(getattr(request, "sampling_params", None), "top_k", None) != 1:
            raise BridgeError("The current bridge only supports normalized greedy sampling (top_k=1)")
        for name in ("grammar", "beam_group", "multimodal_inputs", "input_embeds", "lora_id", "session"):
            if getattr(request, name, None) is not None:
                raise BridgeError(f"The current bridge excludes request field {name}")
        if not isinstance(getattr(request, "rid", None), str):
            raise BridgeError("Request rid must be a string")

    def _planned_bucket(self, batch_size: int) -> tuple[int, bool]:
        values = self.adapter.graph_bs
        if values is None:
            return batch_size, False
        bucket = next((size for size in values if size >= batch_size), None)
        if bucket is None:
            raise BridgeError("Active batch is beyond this profile's capture range")
        return bucket, True

    def begin(self, batch: Any) -> RoundTicket | None:
        if self.closed:
            raise BridgeError("Bridge is closed")
        mode = batch.forward_mode
        if mode.is_extend() or batch.is_extend_in_batch or mode.is_idle():
            return None
        if not self.armed:
            marker = Path(self.config["output_dir"]) / "START.json"
            if not marker.exists():
                self.counters["unarmed_decode_forwards"] += 1
                return None
            value = strict_json_loads(marker.read_text(encoding="utf-8"))
            if (not isinstance(value, dict) or type(value.get("schema_version")) is not int
                    or value.get("schema_version") != 1
                    or value.get("run_id") != self.config["run_id"]):
                raise BridgeError("Capture start marker does not match the current run")
            self.armed = True
            self.history.clear()
            self.dwell_rounds = 0
            self.last_executed_step = None
            self._audit({"event": "capture_started", "run_id": self.config["run_id"],
                         "boundary": "next_decode_forward", "source": self.source})
        if self.config["mode"] == "noop":
            self.counters["noop_forwards"] += 1
            return None
        before = self.clock()
        if self.pending is not None:
            raise BridgeError("Prior round has not reached after_commit; overlap is unsupported")
        states = getattr(self.worker.adaptive_controller, "_states", {})
        if not set(STEPS) <= set(states):
            raise BridgeError("Not every permitted adaptive runtime state was built")
        requests = tuple(batch.reqs)
        if not requests:
            return None
        for request in requests:
            self._validate_request(request)
        if len({request.rid for request in requests}) != len(requests):
            raise BridgeError("Duplicate request identity within an active batch")
        if self.config["timing"] == "cuda_sync":
            self.synchronize()
        cpu_lengths = getattr(batch, "seq_lens_cpu", None)
        if cpu_lengths is None:
            # This explicit D2H can itself synchronize. It is feature-acquisition
            # overhead, recorded in producer_before_ms, not hidden in GPU time.
            cpu_lengths = batch.seq_lens.to("cpu")
        lengths = _list(cpu_lengths)
        if len(lengths) != len(requests):
            raise BridgeError("Pre-forward sequence lengths do not match active requests")
        for value in lengths:
            integer(value, "context length")
        batch_size = len(requests)
        padded, graph = self._planned_bucket(batch_size)
        current = integer(self.worker.speculative_num_steps, "current step", minimum=1)
        dwell = self.dwell_rounds if current == self.last_executed_step else 0
        observation = Observation(batch_size, padded, sum(lengths) / batch_size, max(lengths),
                                  self.history.get(batch_size), current, dwell)
        decision_start = self.clock()
        if self.config["mode"] == "observe":
            decision = Decision(self.adapter.native.get_steps_for_batch(batch_size), "native", None, False)
        elif self.disabled:
            decision = Decision(self.config["fallback_step"], "observer_failure_fallback", None, True)
        elif self.policy is not None:
            decision = self.policy.choose(observation)
        else:
            decision = Decision(self.config["fixed_step"], "fixed_calibration_action", None, False)
        self.counters["decision_ms"] += (self.clock() - decision_start) * 1000
        self.counters["decisions"] += 1
        if decision.step not in STEPS or decision.step not in states:
            raise BridgeError("Decision requested an unbuilt runtime state")
        self.adapter.selected_step = decision.step
        fingerprints = []
        for request in requests:
            if request.rid not in self.prompt_cache:
                self.prompt_cache[request.rid] = prompt_token_fingerprint(request)
            fingerprints.append(self.prompt_cache[request.rid])
        self.sequence += 1
        ticket = RoundTicket(
            self.sequence, requests, tuple(fingerprints), tuple(map(_retained_length, requests)),
            observation, decision, graph, None, (self.clock() - before) * 1000)
        self.pending = ticket
        self.counters["decode_started"] += 1
        # Start after observation/decision preparation, before the original
        # worker activates a runtime state and executes all three phases.
        ticket.started_s = self.clock() if self.config["timing"] == "cuda_sync" else None
        return ticket

    def finish(self, ticket: RoundTicket | None, result: Any) -> None:
        if ticket is None:
            return
        if ticket is not self.pending or ticket.finished:
            raise BridgeError("Unknown or duplicate forward completion")
        if self.config["timing"] == "cuda_sync":
            self.synchronize()
            ticket.forward_ms = (self.clock() - ticket.started_s) * 1000
            if not math.isfinite(ticket.forward_ms) or ticket.forward_ms <= 0:
                ticket.timing_error = "invalid_forward_duration"
        ticket.executed_step = self.worker.speculative_num_steps
        if ticket.executed_step != ticket.decision.step:
            ticket.timing_error = "executed_action_mismatch"
        used = getattr(result, "can_run_cuda_graph", None)
        ticket.target_graph_used = used if isinstance(used, bool) else None
        if used is True:
            runner = self.worker._target_worker.model_runner.decode_cuda_graph_runner
            raw, padded = getattr(runner, "raw_bs", None), getattr(runner, "bs", None)
            if raw == ticket.observation.batch_size and isinstance(padded, int):
                ticket.actual_target_padded = padded
        elif used is False:
            ticket.actual_target_padded = ticket.observation.batch_size
        ticket.graph_matches = (ticket.target_graph_used == ticket.planned_graph
                                and ticket.actual_target_padded == ticket.observation.padded_batch_size)
        ticket.finished = True
        setattr(result, "_specpilot_ticket", ticket)

    def abort(self, ticket: RoundTicket | None, exception: BaseException) -> None:
        if ticket is None:
            return
        self.counters["round_aborts"] += 1
        self.pending = None
        self._audit({"event": "round_aborted", "round_sequence": ticket.sequence,
                     "exception_type": type(exception).__name__, "complete_round": False})

    def after_commit(self, batch: Any, result: Any) -> None:
        ticket = getattr(result, "_specpilot_ticket", None)
        if ticket is None:
            return
        before = self.clock()
        if ticket is not self.pending or not ticket.finished or ticket.committed:
            raise BridgeError("Commit callback is duplicated or detached from its forward")
        try:
            if tuple(batch.reqs) != ticket.requests:
                raise BridgeError("Request identity/order changed before commit")
            if getattr(result, "num_non_draft_tokens_per_req", None) != 1:
                raise BridgeError("Expected the EAGLE3 trailing bonus token convention")
            raw = _list(result.num_correct_drafts_per_req_cpu)
            if len(raw) != len(ticket.requests):
                raise BridgeError("Acceptance result length differs from the captured requests")
            for value in raw:
                integer(value, "raw accepted drafts")
                if value > ticket.executed_step:
                    raise BridgeError("Accepted draft count exceeds the executed step")
            committed = [_retained_length(req) - prior
                         for req, prior in zip(ticket.requests, ticket.before_lengths)]
            if any(value < 0 or value > accepted + 1 for value, accepted in zip(committed, raw)):
                raise BridgeError("Committed output is incompatible with the verified prefix")
            retained_drafts = [min(accepted, count) for accepted, count in zip(raw, committed)]
            total = sum(committed)
            event = {
                "event": "round_committed", "round_sequence": ticket.sequence,
                "source": self.source, "step": ticket.executed_step,
                "observation": asdict(ticket.observation), "decision": asdict(ticket.decision),
                "raw_accepted_drafts_per_request": raw,
                "retained_committed_tokens_per_request": committed,
                "retained_drafts_per_request": retained_drafts,
                "forward_ms": ticket.forward_ms, "timing": self.config["timing"],
                "producer_before_ms": ticket.producer_before_ms,
                "target_graph_used": ticket.target_graph_used,
                "actual_target_padded_batch": ticket.actual_target_padded,
                "planned_graph_matches": ticket.graph_matches,
                "draft_graph_used": None, "draft_extend_graph_used": None,
            }
            self._audit(event)
            if total > 0:
                value = sum(retained_drafts) / len(retained_drafts)
                previous = self.history.get(ticket.observation.batch_size)
                alpha = self.config["history_alpha"]
                self.history[ticket.observation.batch_size] = value if previous is None else alpha * value + (1 - alpha) * previous
            if self.config["timing"] == "cuda_sync" and total > 0 and ticket.graph_matches and ticket.timing_error is None:
                obs = ticket.observation
                group = self.config["run_id"] + ":" + hashlib.sha256("\0".join(req.rid for req in ticket.requests).encode()).hexdigest()
                row = RoundRecord(1, self.config["run_id"], group, self.config["split"],
                                  ticket.prompt_ids, obs.batch_size, obs.padded_batch_size,
                                  obs.context_mean, obs.context_max, obs.recent_accept,
                                  ticket.executed_step, ticket.forward_ms, total,
                                  self.source, True, sum(retained_drafts))
                try:
                    if self.observer.submit(row):
                        self.counters["rows_enqueued"] += 1
                    else:
                        self.counters["observer_drops"] += 1
                except Exception:
                    self.counters["observer_errors"] += 1
                    self.disabled = True
                    logger.exception("SpecPilot round could not be recorded; using controlled fallback")
            else:
                self.counters["rows_excluded"] += 1
                self._audit({"event": "round_excluded", "round_sequence": ticket.sequence,
                             "reason": ("timing_disabled" if self.config["timing"] == "none" else
                                        "zero_retained_tokens" if total == 0 else
                                        ticket.timing_error or "target_graph_path_mismatch")})
            self.dwell_rounds = self.dwell_rounds + 1 if ticket.executed_step == self.last_executed_step else 1
            self.last_executed_step = ticket.executed_step
            self.counters["decode_committed"] += 1
            ticket.committed = True
        except Exception as exc:
            self.disabled = True
            self.counters["rows_excluded"] += 1
            self._audit({"event": "commit_excluded", "round_sequence": ticket.sequence,
                         "error_type": type(exc).__name__, "reason": str(exc)[:240]})
        finally:
            for req in ticket.requests:
                if req.finished():
                    self.prompt_cache.pop(req.rid, None)
            self.pending = None
            setattr(result, "_specpilot_ticket", None)
            self.counters["hook_wall_ms"] += (self.clock() - before) * 1000

    def close(self) -> dict:
        if self.closed:
            # A timed-out close remains retryable and must not conceal writer
            # failure behind an apparently successful statistics snapshot.
            return self.observer.close()
        if self.pending is not None:
            self.abort(self.pending, BridgeError("shutdown_before_commit"))
        self._audit({"event": "bridge_summary", "counters": dict(self.counters),
                     "disabled": self.disabled, "gpu_performance_claim_verified": False})
        self.closed = True
        return self.observer.close()


def create_worker_bridge(worker: Any, server_args: Any) -> SGLangRoundBridge | None:
    path = os.environ.get(BRIDGE_ENV)
    if not path:
        return None
    if importlib.metadata.version("sglang") != "0.5.22":
        raise BridgeError("Installed SGLang version differs from the pinned bridge")
    from sglang.srt.runtime_context import get_device, get_exec, get_model, get_parallel, get_schedule, get_spec
    from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN
    import torch
    schedule, parallel, model, spec, device = get_schedule(), get_parallel(), get_model(), get_spec(), get_device()
    capabilities = {name: getattr(parallel, name, None) for name in
                    ("tp_size", "pp_size", "dp_size", "attn_dp_size", "attn_cp_size", "dcp_size", "nnodes")}
    capabilities.update({name: getattr(schedule, name, None) for name in
                         ("disable_overlap_schedule", "num_continuous_decode_steps")})
    capabilities.update({name: getattr(spec, name, None) for name in
                         ("speculative_algorithm", "speculative_eagle_topk", "speculative_adaptive",
                          "speculative_use_block_verification")})
    capabilities.update(dtype=str(model.dtype), kv_cache_dtype=str(getattr(model, "kv_cache_dtype", None)),
                        device=str(device.device),
                        load_format=getattr(model, "load_format", None),
                        draft_load_format=(getattr(spec, "speculative_draft_load_format", None)
                                           or getattr(model, "load_format", None)),
                        simulate_accept_length=SIMULATE_ACC_LEN)
    validate_capabilities(capabilities)
    config = load_bridge_config(path)
    predictor = load_predictor(config["model_path"]) if config["mode"] in {"table", "ridge"} else None
    runtime_source = "fixture" if predictor is not None and predictor.contains_fixture_data else "engine"
    from .sglang_patch import inspect_patch
    installed = importlib.util.find_spec("sglang")
    if installed is None or installed.origin is None:
        raise BridgeError("Cannot locate the installed source for provenance")
    source_patch = inspect_patch(Path(installed.origin).parent)
    if source_patch["state"] != "applied":
        raise BridgeError("Exact worker/scheduler source patch is not fully applied")
    execution = get_exec()
    kernel, graph = execution.kernel, execution.graph
    graph_config = getattr(graph, "cuda_graph_config", None)
    backend = getattr(getattr(graph_config, "decode", None), "backend", None)
    if backend is None:
        backend = getattr(graph, "cuda_graph_backend_decode", None)
    execution_profile = {
        "kv_cache_dtype": str(model.kv_cache_dtype),
        "context_length": getattr(model, "context_length", None),
        **{name: getattr(schedule, name, None) for name in
           ("mem_fraction_static", "max_total_tokens", "max_running_requests", "chunked_prefill_size")},
        **{name: getattr(kernel, name, None) for name in
           ("attention_backend", "prefill_attention_backend", "decode_attention_backend")},
        "cuda_graph_backend_decode": str(backend) if backend is not None else None,
        "cuda_graph_bs_decode": getattr(graph, "cuda_graph_bs_decode", None),
        "cuda_graph_max_bs_decode": getattr(graph, "cuda_graph_max_bs_decode", None),
        "disable_cuda_graph_padding": getattr(graph, "disable_cuda_graph_padding", None),
        "speculative_attention_mode": getattr(spec, "speculative_attention_mode", None),
    }
    for label, runner in (
        ("target", getattr(getattr(worker, "_target_worker", None), "model_runner", None)),
        ("draft", getattr(getattr(worker, "_draft_worker", None), "draft_runner", None)),
    ):
        dtype = getattr(runner, "kv_cache_dtype", None)
        execution_profile[f"{label}_runner_kv_dtype"] = str(dtype) if dtype is not None else None
        execution_profile[f"{label}_runner_kv_dtype_str"] = getattr(runner, "kv_cache_dtype_str", None)
        if label == "draft":
            execution_profile["draft_runner_attention_backend"] = getattr(
                runner, "draft_attention_backend", "unavailable")
    properties_reader = getattr(torch.cuda, "get_device_properties", None)
    gpu_properties = properties_reader(worker.gpu_id) if callable(properties_reader) else None
    provenance = {
        "source": runtime_source, "sglang_version": "0.5.22", "bridge_version": "0.4.0",
        "specpilot_version": __version__,
        "capabilities": capabilities, "config": config, "source_patch": source_patch,
        "execution_profile": execution_profile,
        "execution_profile_scope": "resolved startup config before scheduler pool/backend initialization; not observed kernel dispatch",
        "target_model": getattr(model, "model_path", None),
        "target_revision": getattr(model, "revision", None),
        "draft_model": getattr(spec, "speculative_draft_model_path", None),
        "draft_revision": getattr(spec, "speculative_draft_model_revision", None),
        "torch_version": str(torch.__version__), "cuda_runtime": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(worker.gpu_id),
        "gpu_compute_capability": [getattr(gpu_properties, "major", None),
                                   getattr(gpu_properties, "minor", None)],
        "gpu_total_memory_bytes": getattr(gpu_properties, "total_memory", None),
        "prompt_id_scheme": "sha256(canonical origin_input_ids JSON), not HTTP prompt text",
        "round_time_scope": "CUDA-synchronized host wall time around entire worker forward; includes state activation, draft, verify, draft extend",
        "excluded_from_round_time": ["pre-action feature/decision preparation", "scheduler D2H/output commit", "observer enqueue/write"],
        "timing_perturbs_execution": config["timing"] == "cuda_sync",
        "feature_history_scope": "prior EOS-retained accepted drafts per request, EMA by active batch size",
        "production_speedup_verified": False,
    }
    if predictor is not None:
        try:
            provenance["model_environment_binding"] = validate_runtime_compatibility(
                predictor.metadata, provenance, config)
        except ValueError as exc:
            # Fail before creating an observer or replacing the native policy.
            raise BridgeError(str(exc)) from exc
    observer = RoundObserver(config["output_dir"], provenance, max_queue=config["max_queue"],
                             flush_every=config["flush_every"])
    try:
        bridge = SGLangRoundBridge(worker, config, observer=observer, source=runtime_source,
                                  synchronize=lambda: torch.cuda.synchronize(worker.gpu_id),
                                  predictor=predictor, runtime_provenance=provenance)
    except BaseException:
        try:
            observer.close()
        except Exception:
            logger.exception("SpecPilot observer cleanup failed during bridge construction")
        raise
    def close_at_exit() -> None:
        try:
            bridge.close()
        except Exception:
            logger.exception("SpecPilot observer failed to close; its run must not be accepted as complete")
    atexit.register(close_at_exit)
    return bridge
