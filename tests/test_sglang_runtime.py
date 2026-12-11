"""CPU lifecycle integration against the exact upstream AdaptiveController.

The real state controller is loaded from the checked v0.5.22 source snapshot.
Only its worker resources, CUDA synchronization, and request/result objects are
fakes. Every emitted row is explicitly fixture evidence, never GPU performance.
"""

from collections import deque
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from specpilot.bridge_config import load_bridge_config, validate_bridge_config
from specpilot.integrations.sglang_runtime import (
    BRIDGE_ENV, BridgeError, SGLangRoundBridge, create_worker_bridge,
    prompt_token_fingerprint, validate_capabilities,
)
from specpilot.modeling import fit_table
from specpilot.observer import RoundObserver
from specpilot.policy import Prediction
from specpilot.rounds import load_rounds, validate_round, write_rounds


CONTROLLER_PATH = "python/sglang/srt/speculative/adaptive_runtime_state.py"
CONTROLLER_SHA256 = "40cc025d7475cc0483ef595463a6bae39a4590a57de539bb80369d267be00d1c"
CONTROLLER_GIT_BLOB = "d28e324061fdd2b378e1a97a74c9e97d930860e7"


class ManualClock:
    def __init__(self, sync_delays=()):
        self.milliseconds = 0.0
        self.calls = 0
        self.sync_calls = 0
        self.trace = []
        self.sync_delays = deque(sync_delays)

    def __call__(self):
        self.calls += 1
        return self.milliseconds / 1000

    def advance(self, milliseconds, label):
        self.trace.append(label)
        self.milliseconds += milliseconds

    def synchronize(self):
        self.sync_calls += 1
        self.advance(self.sync_delays.popleft() if self.sync_delays else 0, "sync")


class MemoryObserver:
    def __init__(self, clock=None, audit_ms=0, submit_ms=0):
        self.clock, self.audit_ms, self.submit_ms = clock, audit_ms, submit_ms
        self.rows, self.events = [], []
        self.fail_audit = self.fail_submit = self.drop_submit = False
        self.closed = False

    def audit(self, event):
        if self.fail_audit:
            raise OSError("fixture audit write failed")
        if self.clock:
            self.clock.advance(self.audit_ms, "audit")
        self.events.append(json.loads(json.dumps(event, allow_nan=False)))
        return True

    def submit(self, row):
        if self.fail_submit:
            raise OSError("fixture round write failed")
        if self.clock:
            self.clock.advance(self.submit_ms, "submit")
        if self.drop_submit:
            return False
        self.rows.append(validate_round(row))
        return True

    def stats(self):
        return {"status": "closed" if self.closed else "running", "rows": len(self.rows)}

    def close(self):
        self.closed = True
        return self.stats()


class NativePolicyFixture:
    """A controllable policy; the state controller itself is unmodified upstream."""

    def __init__(self, candidates=(1, 3, 5)):
        self.candidate_steps = list(candidates)
        self.batch_step, self.verify_step = 3, 5
        self.graph_bs = None
        self.batch_calls, self.verify_calls = [], []

    def set_cuda_graph_bs(self, values):
        self.graph_bs = None if values is None else list(values)

    def cuda_graph_bs_for_step(self, step):
        if self.graph_bs is None:
            return None
        return self.graph_bs[:1] if step == 5 else list(self.graph_bs)

    def get_steps_for_batch(self, batch_size):
        self.batch_calls.append(batch_size)
        return self.batch_step

    def on_verify_complete(self, accepted, batch_size):
        self.verify_calls.append((list(accepted), batch_size))
        return self.verify_step


class WorkerFixture:
    def __init__(self, upstream, clock, native=None):
        self.upstream, self.clock = upstream, clock
        self.speculative_num_steps, self.gpu_id = 1, 0
        self.built, self.applied = [], []
        self._target_worker = types.SimpleNamespace(model_runner=types.SimpleNamespace())
        self.adaptive_controller = upstream.AdaptiveController(
            self, native if native is not None else NativePolicyFixture())

    def build_adaptive_runtime_state(self, speculative_num_steps,
                                     speculative_num_draft_tokens, cuda_graph_bs=None):
        self.built.append((speculative_num_steps, speculative_num_draft_tokens, cuda_graph_bs))
        return self.upstream.SpecRuntimeState(
            speculative_num_steps=speculative_num_steps,
            speculative_num_draft_tokens=speculative_num_draft_tokens,
            draft_attn_backend=object(), cuda_graph_runner=object(),
            target_attn_backend=object(),
            target_graph_runner=types.SimpleNamespace(raw_bs=None, bs=None),
            draft_extend_attn_backend=object(), cuda_graph_runner_for_draft_extend=object())

    def apply_runtime_state(self, state):
        self.clock.advance(2, "activate")
        self.applied.append(state)
        self.speculative_num_steps = state.speculative_num_steps
        self.speculative_num_draft_tokens = state.speculative_num_draft_tokens
        self.draft_attn_backend = state.draft_attn_backend
        self.cuda_graph_runner = state.cuda_graph_runner
        self.draft_extend_attn_backend = state.draft_extend_attn_backend
        self.cuda_graph_runner_for_draft_extend = state.cuda_graph_runner_for_draft_extend
        self._target_worker.model_runner.attn_backend = state.target_attn_backend
        self._target_worker.model_runner.decode_cuda_graph_runner = state.target_graph_runner


class RequestFixture:
    def __init__(self, rid="request-0", tokens=(11, 22), output=(91,)):
        self.rid, self.origin_input_ids = rid, list(tokens)
        self.output_ids = list(output)
        self.stop_at, self.done = None, False
        self.sampling_params = types.SimpleNamespace(top_k=1)

    @property
    def output_ids_through_stop(self):
        return self.output_ids if self.stop_at is None else self.output_ids[:self.stop_at]

    def finished(self):
        return self.done

    def commit(self, raw_accepted, retained=None):
        previous = len(self.output_ids_through_stop)
        self.output_ids.extend(range(100, 100 + raw_accepted + 1))
        if retained is not None and retained < raw_accepted + 1:
            self.stop_at, self.done = previous + retained, True


def batch_for(requests=None, lengths=None, *, extend=False, idle=False, mixed=False):
    requests = [RequestFixture()] if requests is None else requests
    return types.SimpleNamespace(
        reqs=requests, seq_lens_cpu=lengths if lengths is not None else [512] * len(requests),
        is_extend_in_batch=mixed,
        forward_mode=types.SimpleNamespace(is_extend=lambda: extend, is_idle=lambda: idle))


class ChoosingPredictor:
    metadata = {"kind": "table"}
    contains_fixture_data = True

    def __init__(self, best=5, clock=None):
        self.best, self.clock, self.observations = best, clock, []

    def predict(self, observation, step):
        self.observations.append(observation)
        if self.clock:
            self.clock.advance(1, "predict")
        return Prediction(1 if step == self.best else 10, 1, 20, 0.0)


class RuntimeBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = Path(__file__).parent / "fixtures/sglang_v0522_sources.json.gz"
        snapshot = json.loads(gzip.decompress(fixture.read_bytes()))
        if snapshot["repository"] != "sgl-project/sglang" or snapshot["ref"] != "v0.5.22":
            raise AssertionError("Wrong upstream fixture provenance")
        item = snapshot["files"][CONTROLLER_PATH]
        content = item["content"].encode()
        blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if hashlib.sha256(content).hexdigest() != CONTROLLER_SHA256 or blob != CONTROLLER_GIT_BLOB:
            raise AssertionError("Upstream controller fixture bytes changed")
        cls.upstream = types.ModuleType("_specpilot_v0522_controller_fixture")
        sys.modules[cls.upstream.__name__] = cls.upstream
        exec(compile(content, CONTROLLER_PATH, "exec"), cls.upstream.__dict__)
        cls.addClassCleanup(sys.modules.pop, cls.upstream.__name__, None)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def config(self, **changes):
        value = {"run_id": "cpu-fixture", "output_dir": str(self.directory / "run")}
        value.update(changes)
        return value

    def bridge(self, *, config=None, clock=None, observer=None, native=None,
               predictor=None, graph_bs=None, init_states=True):
        clock = clock if clock is not None else ManualClock()
        observer = observer if observer is not None else MemoryObserver()
        worker = WorkerFixture(self.upstream, clock, native)
        bridge = SGLangRoundBridge(worker, self.config(**(config or {})),
                                  observer=observer, source="fixture", synchronize=clock.synchronize,
                                  clock=clock, predictor=predictor)
        if init_states:
            worker.adaptive_controller.init_states(graph_bs)
        worker.applied.clear()
        clock.milliseconds, clock.calls, clock.sync_calls = 0, 0, 0
        clock.trace.clear()
        return bridge, worker, observer, clock

    def forward(self, bridge, worker, batch, accepted, *, graph=..., mutate_runner=True):
        ticket = bridge.begin(batch)
        self.assertIsNotNone(ticket)
        worker.adaptive_controller.activate_step_by_batch(len(batch.reqs))
        for phase, duration in (("draft", 3), ("verify", 5), ("draft_extend", 7)):
            worker.clock.advance(duration, phase)
        if graph is ...:
            graph = ticket.planned_graph
        if graph and mutate_runner:
            runner = worker._target_worker.model_runner.decode_cuda_graph_runner
            runner.raw_bs, runner.bs = len(batch.reqs), ticket.observation.padded_batch_size
        result = types.SimpleNamespace(
            can_run_cuda_graph=graph, num_non_draft_tokens_per_req=1,
            num_correct_drafts_per_req_cpu=list(accepted))
        bridge.finish(ticket, result)
        # Actual SGLang resolves CPU acceptance and invokes this before output commit.
        worker.adaptive_controller.on_verify_complete(list(accepted), len(batch.reqs))
        return ticket, result

    def commit(self, bridge, batch, result, retained=None):
        retained = [None] * len(batch.reqs) if retained is None else retained
        for req, raw, count in zip(batch.reqs, result.num_correct_drafts_per_req_cpu, retained):
            req.commit(raw, count)
        bridge.after_commit(batch, result)

    def test_exact_native_controller_builds_all_controlled_capture_shapes(self):
        bridge, worker, _, _ = self.bridge(graph_bs=[1, 2, 4])
        self.assertIsInstance(worker.adaptive_controller, self.upstream.AdaptiveController)
        self.assertEqual(worker.built, [(1, 2, [1, 2, 4]), (3, 4, [1, 2, 4]), (5, 6, [1, 2, 4])])
        self.assertIs(worker.adaptive_controller.params, bridge.adapter)

    def test_controlled_decision_switches_only_at_next_forward_activation(self):
        predictor = ChoosingPredictor(5)
        bridge, worker, observer, clock = self.bridge(predictor=predictor, config={
            "mode": "table", "model_path": "injected.json", "allow_fixture_model": True,
            "min_dwell_rounds": 0})
        batch = batch_for()
        ticket = bridge.begin(batch)
        self.assertEqual(ticket.decision.step, 5)
        self.assertEqual(worker.speculative_num_steps, 1)
        self.assertEqual(worker.applied, [])
        worker.adaptive_controller.activate_step_by_batch(1)
        state = worker.adaptive_controller._states[5]
        self.assertEqual(worker.applied, [state])
        self.assertIs(worker.cuda_graph_runner, state.cuda_graph_runner)
        self.assertIs(worker.draft_extend_attn_backend, state.draft_extend_attn_backend)
        self.assertIs(worker._target_worker.model_runner.decode_cuda_graph_runner, state.target_graph_runner)
        clock.advance(15, "all_three_phases")
        result = types.SimpleNamespace(can_run_cuda_graph=False, num_non_draft_tokens_per_req=1,
                                       num_correct_drafts_per_req_cpu=[2])
        bridge.finish(ticket, result)
        worker.adaptive_controller.on_verify_complete([2], 1)
        self.commit(bridge, batch, result)
        self.assertEqual(worker.speculative_num_steps, 5)
        self.assertEqual(worker.adaptive_controller.params.native.verify_calls, [])
        self.assertEqual(observer.rows[0].step, 5)
        predictor.best = 3
        next_ticket = bridge.begin(batch)
        self.assertEqual(next_ticket.decision.step, 3)
        self.assertEqual(next_ticket.observation.current_step, 5)
        self.assertEqual(worker.speculative_num_steps, 5)
        self.assertEqual(len(worker.applied), 1)
        worker.adaptive_controller.activate_step_by_batch(1)
        self.assertEqual(worker.speculative_num_steps, 3)
        self.assertIs(worker.applied[-1], worker.adaptive_controller._states[3])
        bridge.abort(next_ticket, RuntimeError("fixture end"))

    def test_timing_includes_activation_draft_verify_extend_and_final_sync(self):
        clock = ManualClock(sync_delays=[7, 11])
        observer = MemoryObserver(clock, audit_ms=20, submit_ms=25)
        bridge, worker, _, _ = self.bridge(clock=clock, observer=observer,
            predictor=ChoosingPredictor(3, clock), config={"mode": "table", "model_path": "injected.json",
                "allow_fixture_model": True, "min_dwell_rounds": 0})

        class CpuLengths:
            def tolist(self):
                clock.advance(3, "feature_copy")
                return [512]

        batch = batch_for(lengths=CpuLengths())
        ticket, result = self.forward(bridge, worker, batch, [1])
        self.assertEqual(clock.trace, ["sync", "feature_copy", "predict", "predict", "predict",
                                       "activate", "draft", "verify", "draft_extend", "sync"])
        self.assertAlmostEqual(ticket.producer_before_ms, 13)
        self.assertAlmostEqual(ticket.forward_ms, 28)
        clock.advance(100, "scheduler_d2h_and_output_commit")
        self.commit(bridge, batch, result)
        self.assertAlmostEqual(observer.rows[0].round_ms, 28)
        self.assertAlmostEqual(bridge.counters["hook_wall_ms"], 45)
        self.assertEqual(clock.sync_calls, 2)

    def test_eos_counts_minimum_per_request_and_keeps_trailing_bonus_distinct(self):
        bridge, worker, observer, _ = self.bridge()
        batch = batch_for([RequestFixture("a", output=(91, 92)), RequestFixture("b")])
        ticket, result = self.forward(bridge, worker, batch, [3, 0])
        self.assertEqual(bridge.history, {})
        self.assertIsNone(ticket.observation.recent_accept)
        self.commit(bridge, batch, result, [1, 1])
        row = observer.rows[0]
        self.assertEqual((row.committed_tokens, row.accepted_draft_tokens), (2, 1))
        self.assertEqual(len(batch.reqs[0].output_ids), 6)
        self.assertEqual(len(batch.reqs[0].output_ids_through_stop), 3)
        self.assertEqual(bridge.history[2], 0.5)
        self.assertNotIn("a", bridge.prompt_cache)
        event = next(item for item in observer.events if item["event"] == "round_committed")
        self.assertEqual(event["raw_accepted_drafts_per_request"], [3, 0])
        self.assertEqual(event["retained_drafts_per_request"], [1, 0])

    def test_history_uses_prior_commits_and_separate_active_batch_buckets(self):
        bridge, worker, observer, _ = self.bridge(config={"history_alpha": 0.25})
        first = batch_for([RequestFixture("a"), RequestFixture("b")])
        ticket, result = self.forward(bridge, worker, first, [3, 0])
        self.assertIsNone(ticket.observation.recent_accept)
        self.commit(bridge, first, result, [1, 1])
        second = batch_for([RequestFixture("c"), RequestFixture("d")], lengths=[1024, 2048])
        ticket, result = self.forward(bridge, worker, second, [1, 1])
        self.assertEqual(ticket.observation.recent_accept, 0.5)
        self.assertEqual((ticket.observation.context_mean, ticket.observation.context_max), (1536, 2048))
        self.assertEqual(bridge.history[2], 0.5)
        self.commit(bridge, second, result)
        self.assertEqual(bridge.history[2], 0.625)
        self.assertEqual([row.recent_accept for row in observer.rows], [None, 0.5])
        third = bridge.begin(batch_for([RequestFixture("e")]))
        self.assertIsNone(third.observation.recent_accept)
        bridge.abort(third, RuntimeError("fixture end"))

    def test_zero_and_aborted_rounds_never_become_complete_training_rows(self):
        bridge, worker, observer, _ = self.bridge()
        batch = batch_for()
        _, result = self.forward(bridge, worker, batch, [0])
        self.commit(bridge, batch, result, [0])
        self.assertEqual(observer.rows, [])
        self.assertEqual(bridge.history, {})
        reasons = [item.get("reason") for item in observer.events]
        self.assertIn("zero_retained_tokens", reasons)
        aborted = bridge.begin(batch_for([RequestFixture("next")]))
        bridge.abort(aborted, RuntimeError("injected engine failure"))
        self.assertEqual(observer.rows, [])
        self.assertEqual(bridge.counters["round_aborts"], 1)
        self.assertIsNone(bridge.pending)
        self.assertEqual(bridge.history, {})

    def test_stale_target_graph_bucket_and_eager_fallback_are_excluded(self):
        for graph, mutate_runner in ((True, False), (False, True), (None, False)):
            with self.subTest(graph=graph, mutate_runner=mutate_runner):
                bridge, worker, observer, _ = self.bridge(graph_bs=[1, 2, 4])
                batch = batch_for([RequestFixture("a"), RequestFixture("b")])
                ticket, result = self.forward(bridge, worker, batch, [1, 0],
                                              graph=graph, mutate_runner=mutate_runner)
                self.commit(bridge, batch, result)
                self.assertFalse(ticket.graph_matches)
                self.assertEqual(observer.rows, [])
                self.assertEqual(bridge.counters["rows_excluded"], 1)
                self.assertIn("target_graph_path_mismatch", [e.get("reason") for e in observer.events])

    def test_actual_target_graph_padded_bucket_is_recorded(self):
        bridge, worker, observer, _ = self.bridge(graph_bs=[1, 2, 4])
        batch = batch_for([RequestFixture(str(i)) for i in range(3)])
        ticket, result = self.forward(bridge, worker, batch, [1, 2, 0])
        self.commit(bridge, batch, result)
        self.assertTrue(ticket.graph_matches)
        self.assertEqual(ticket.actual_target_padded, 4)
        self.assertEqual((observer.rows[0].batch_size, observer.rows[0].padded_batch_size), (3, 4))

    def test_executed_action_mismatch_and_nonpositive_timer_exclude_cost_labels(self):
        for mismatch in (True, False):
            with self.subTest(mismatch=mismatch):
                bridge, worker, observer, clock = self.bridge()
                batch = batch_for()
                ticket = bridge.begin(batch)
                if mismatch:
                    clock.advance(10, "unexpected_worker_action")
                else:
                    worker.adaptive_controller.activate_step_by_batch(1)
                    clock.milliseconds = ticket.started_s * 1000
                result = types.SimpleNamespace(can_run_cuda_graph=False,
                    num_non_draft_tokens_per_req=1, num_correct_drafts_per_req_cpu=[0])
                bridge.finish(ticket, result)
                self.commit(bridge, batch, result)
                self.assertEqual(observer.rows, [])
                expected = "executed_action_mismatch" if mismatch else "invalid_forward_duration"
                self.assertIn(expected, [event.get("reason") for event in observer.events])

    def test_noop_bypasses_sampling_features_timing_and_native_verify_behavior_is_preserved(self):
        bridge, worker, observer, clock = self.bridge(
            config={"mode": "noop", "timing": "none"}, graph_bs=[1, 2, 4])
        self.assertEqual(worker.built[-1], (5, 6, [1]))
        # No-op must not read unsupported request fields or a device tensor.
        self.assertIsNone(bridge.begin(batch_for([object()], lengths=object())))
        self.assertEqual((clock.calls, clock.sync_calls), (0, 0))
        self.assertEqual(bridge.counters["noop_forwards"], 1)
        worker.adaptive_controller.activate_step_by_batch(1)
        self.assertEqual(worker.speculative_num_steps, 3)
        worker.adaptive_controller.on_verify_complete([2], 1)
        self.assertEqual(worker.speculative_num_steps, 5)
        self.assertEqual(bridge.adapter.native.verify_calls, [([2], 1)])
        self.assertEqual(observer.rows, [])

    def test_observe_preserves_native_switch_and_labels_executed_state(self):
        bridge, worker, observer, _ = self.bridge(config={"mode": "observe"})
        batch = batch_for()
        ticket, result = self.forward(bridge, worker, batch, [2])
        self.assertEqual(worker.speculative_num_steps, 5)  # Native CPU callback already ran.
        self.assertEqual(ticket.executed_step, 3)
        self.commit(bridge, batch, result)
        self.assertEqual(observer.rows[0].step, 3)
        self.assertEqual(bridge.adapter.native.verify_calls, [([2], 1)])

    def test_timing_none_observes_without_sync_or_training_latency(self):
        bridge, worker, observer, clock = self.bridge(config={"mode": "observe", "timing": "none"})
        batch = batch_for()
        ticket, result = self.forward(bridge, worker, batch, [1])
        self.commit(bridge, batch, result)
        self.assertIsNone(ticket.forward_ms)
        self.assertEqual(clock.sync_calls, 0)
        self.assertEqual(observer.rows, [])
        self.assertEqual(bridge.history[1], 1)
        self.assertIn("timing_disabled", [event.get("reason") for event in observer.events])

    def test_observer_failure_is_contained_and_fallback_waits_for_next_forward(self):
        bridge, worker, observer, _ = self.bridge(config={"fixed_step": 5, "fallback_step": 1})
        batch = batch_for()
        _, result = self.forward(bridge, worker, batch, [2])
        observer.fail_submit = True
        with self.assertLogs("specpilot.integrations.sglang_runtime", level="ERROR"):
            self.commit(bridge, batch, result)
        self.assertTrue(bridge.disabled)
        self.assertEqual(worker.speculative_num_steps, 5)
        self.assertEqual(bridge.counters["observer_errors"], 1)
        self.assertEqual(observer.rows, [])
        ticket = bridge.begin(batch)
        self.assertEqual((ticket.decision.step, ticket.decision.reason), (1, "observer_failure_fallback"))
        self.assertEqual(worker.speculative_num_steps, 5)
        worker.adaptive_controller.activate_step_by_batch(1)
        self.assertEqual(worker.speculative_num_steps, 1)
        bridge.abort(ticket, RuntimeError("fixture end"))

    def test_audit_failure_at_startup_also_selects_controlled_fallback(self):
        observer = MemoryObserver()
        observer.fail_audit = True
        with self.assertLogs("specpilot.integrations.sglang_runtime", level="ERROR"):
            bridge, worker, _, _ = self.bridge(observer=observer)
        self.assertTrue(bridge.disabled)
        self.assertEqual(bridge.begin(batch_for()).decision.step, 1)
        self.assertEqual(worker.speculative_num_steps, 1)

    def test_full_observer_queue_is_accounted_without_inventing_an_engine_failure(self):
        bridge, worker, observer, _ = self.bridge()
        observer.drop_submit = True
        batch = batch_for()
        _, result = self.forward(bridge, worker, batch, [1])
        self.commit(bridge, batch, result)
        self.assertEqual(bridge.counters["observer_drops"], 1)
        self.assertEqual(bridge.counters["observer_errors"], 0)
        self.assertFalse(bridge.disabled)
        self.assertIsNone(bridge.pending)

    def test_prefill_idle_and_empty_batches_do_not_create_rounds(self):
        bridge, _, observer, clock = self.bridge()
        for batch in (batch_for(extend=True), batch_for(idle=True), batch_for(mixed=True), batch_for([])):
            self.assertIsNone(bridge.begin(batch))
        self.assertEqual(bridge.counters["decode_started"], 0)
        self.assertEqual(clock.sync_calls, 0)
        self.assertEqual(observer.rows, [])

    def test_paused_capture_ignores_warmup_forward_outputs_and_features(self):
        bridge, worker, observer, clock = self.bridge(config={"start_paused": True})
        batch = batch_for([RequestFixture("warmup-health-check")])
        self.assertIsNone(bridge.begin(batch))
        self.assertEqual((clock.calls, clock.sync_calls), (0, 0))
        # A skipped observation does not skip the original worker forward.
        worker.adaptive_controller.activate_step_by_batch(1)
        clock.advance(15, "warmup_forward")
        worker.adaptive_controller.on_verify_complete([2], 1)
        batch.reqs[0].commit(2)
        bridge.after_commit(batch, types.SimpleNamespace())
        self.assertFalse(bridge.armed)
        self.assertEqual(worker.speculative_num_steps, 3)
        self.assertEqual(observer.rows, [])
        self.assertEqual(bridge.history, {})
        self.assertEqual(bridge.prompt_cache, {})
        self.assertEqual(bridge.counters["unarmed_decode_forwards"], 1)
        self.assertEqual(bridge.counters["decode_started"], 0)
        self.assertEqual(bridge.counters["decisions"], 0)

    def test_matching_marker_starts_at_decode_with_fresh_causal_history(self):
        bridge, worker, observer, _ = self.bridge(config={"start_paused": True})
        output = Path(bridge.config["output_dir"])
        output.mkdir()
        (output / "START.json").write_text(json.dumps({"schema_version": 1, "run_id": "cpu-fixture"}))
        bridge.history[1], bridge.dwell_rounds, bridge.last_executed_step = 99, 12, 1
        self.assertIsNone(bridge.begin(batch_for(extend=True)))
        self.assertFalse(bridge.armed)
        batch = batch_for([RequestFixture("actual-train-request")])
        first, result = self.forward(bridge, worker, batch, [1])
        self.assertTrue(bridge.armed)
        self.assertIsNone(first.observation.recent_accept)
        self.assertEqual(first.observation.dwell_rounds, 0)
        self.commit(bridge, batch, result)
        self.assertIsNone(observer.rows[0].recent_accept)
        second = bridge.begin(batch)
        self.assertEqual(second.observation.recent_accept, 1)
        self.assertEqual(sum(event["event"] == "capture_started" for event in observer.events), 1)
        bridge.abort(second, RuntimeError("fixture end"))

    def test_foreign_start_marker_cannot_arm_or_record_a_capture(self):
        bridge, _, observer, clock = self.bridge(config={"start_paused": True})
        output = Path(bridge.config["output_dir"])
        output.mkdir()
        (output / "START.json").write_text(json.dumps({"schema_version": 1, "run_id": "other-run"}))
        with self.assertRaisesRegex(BridgeError, "does not match"):
            bridge.begin(batch_for())
        self.assertFalse(bridge.armed)
        self.assertEqual((clock.calls, clock.sync_calls), (0, 0))
        self.assertEqual(bridge.counters["decode_started"], 0)
        self.assertEqual(observer.rows, [])
        self.assertEqual(sum(event["event"] == "capture_started" for event in observer.events), 0)

    def test_overlap_and_detached_completion_are_rejected(self):
        bridge, _, _, _ = self.bridge()
        first = bridge.begin(batch_for())
        with self.assertRaisesRegex(BridgeError, "Prior round"):
            bridge.begin(batch_for())
        with self.assertRaisesRegex(BridgeError, "Unknown"):
            bridge.finish(object(), object())
        bridge.abort(first, RuntimeError("fixture end"))

    def test_request_reordering_and_impossible_committed_delta_exclude_round(self):
        for reorder in (True, False):
            with self.subTest(reorder=reorder):
                bridge, worker, observer, _ = self.bridge()
                batch = batch_for([RequestFixture("a"), RequestFixture("b")])
                _, result = self.forward(bridge, worker, batch, [0, 0])
                if reorder:
                    batch.reqs.reverse()
                else:
                    batch.reqs[0].output_ids.extend([1, 2])
                bridge.after_commit(batch, result)
                self.assertTrue(bridge.disabled)
                self.assertEqual(observer.rows, [])
                self.assertIsNone(bridge.pending)
                self.assertIn("commit_excluded", [event["event"] for event in observer.events])

    def test_raw_acceptance_beyond_executed_draft_budget_is_excluded(self):
        bridge, worker, observer, _ = self.bridge(config={"fixed_step": 3})
        batch = batch_for()
        _, result = self.forward(bridge, worker, batch, [4])
        self.commit(bridge, batch, result)
        self.assertEqual(observer.rows, [], "step=3 cannot verify four accepted draft tokens")
        self.assertTrue(bridge.disabled)
        self.assertEqual(bridge.history, {})

    def test_shutdown_aborts_uncommitted_ticket_and_is_idempotent(self):
        bridge, _, observer, _ = self.bridge()
        bridge.begin(batch_for())
        first = bridge.close()
        self.assertEqual(first, bridge.close())
        self.assertTrue(observer.closed)
        self.assertEqual(bridge.counters["round_aborts"], 1)
        self.assertIsNone(bridge.pending)
        with self.assertRaisesRegex(BridgeError, "closed"):
            bridge.begin(batch_for())
        summary = next(event for event in observer.events if event["event"] == "bridge_summary")
        self.assertIs(summary["gpu_performance_claim_verified"], False)

    def test_observer_close_timeout_can_be_retried_without_claiming_success(self):
        class RetryObserver(MemoryObserver):
            close_calls = 0

            def close(self):
                self.close_calls += 1
                if self.close_calls == 1:
                    raise TimeoutError("fixture writer has not drained")
                return super().close()

        observer = RetryObserver()
        bridge, _, _, _ = self.bridge(observer=observer)
        with self.assertRaisesRegex(TimeoutError, "not drained"):
            bridge.close()
        self.assertFalse(observer.closed)
        self.assertEqual(bridge.close()["status"], "closed")
        self.assertEqual(observer.close_calls, 2)
        self.assertEqual(sum(event["event"] == "bridge_summary" for event in observer.events), 1)

    def test_repeated_close_continues_to_propagate_a_failed_writer(self):
        class FailedObserver(MemoryObserver):
            def close(self):
                raise OSError("fixture disk failure")

        bridge, _, _, _ = self.bridge(observer=FailedObserver())
        for attempt in range(2):
            with self.subTest(attempt=attempt), self.assertRaisesRegex(OSError, "disk failure"):
                bridge.close()

    def test_fixture_rows_round_trip_through_real_observer_without_source_upgrade(self):
        output = self.directory / "observer"
        observer = RoundObserver(output, {"source": "fixture", "run_id": "cpu-fixture"}, flush_every=1)
        self.addCleanup(observer.close)
        bridge, worker, _, _ = self.bridge(observer=observer, config={"output_dir": str(output)})
        batch = batch_for([RequestFixture("a"), RequestFixture("b")])  # Same prompt is legal.
        _, result = self.forward(bridge, worker, batch, [1, 0])
        self.commit(bridge, batch, result)
        stats = bridge.close()
        self.assertTrue(stats["complete_capture"])
        self.assertFalse(stats["gpu_execution_verified_by_observer"])
        with self.assertRaisesRegex(ValueError, "allow_fixture=True"):
            load_rounds(output / "rounds.jsonl")
        rows = load_rounds(output / "rounds.jsonl", allow_fixture=True)
        self.assertEqual(rows[0].source, "fixture")
        self.assertEqual(rows[0].prompt_ids[0], rows[0].prompt_ids[1])
        self.assertEqual(stats["source_counts_accepted"], {"fixture": 1})

    def test_real_fixture_trained_model_requires_explicit_runtime_permission(self):
        rows = []
        for step in (1, 3, 5):
            for repeat in range(3):
                rows.append(dict(schema_version=1, run_id="training-fixture", request_group_id=f"{step}-{repeat}",
                    split="train", prompt_ids=[f"train-{step}-{repeat}"], batch_size=1, padded_batch_size=1,
                    context_mean=512, context_max=512, recent_accept=None, step=step, round_ms=step + 1,
                    committed_tokens=step, accepted_draft_tokens=step - 1, source="fixture", complete_round=True))
        path, model = self.directory / "train.jsonl", self.directory / "model.json"
        write_rounds(path, rows)
        fit_table(path, model, allow_fixture=True)
        config = {"mode": "table", "model_path": str(model)}
        with self.assertRaisesRegex(BridgeError, "allow_fixture_model"):
            self.bridge(config=config)
        bridge, _, _, _ = self.bridge(config={**config, "allow_fixture_model": True})
        self.assertTrue(bridge.predictor.contains_fixture_data)
        self.assertEqual(bridge.source, "fixture")
        with self.assertRaisesRegex(BridgeError, "kind differ"):
            self.bridge(config={**config, "mode": "ridge", "allow_fixture_model": True})

    def test_runtime_initialization_guards_missing_states_and_candidates(self):
        with self.assertRaisesRegex(BridgeError, "exactly"):
            self.bridge(native=NativePolicyFixture((1, 3, 7)))
        bridge, _, _, _ = self.bridge(init_states=False)
        with self.assertRaisesRegex(BridgeError, "state was built"):
            bridge.begin(batch_for())
        worker = WorkerFixture(self.upstream, ManualClock())
        with self.assertRaisesRegex(BridgeError, "synchronization"):
            SGLangRoundBridge(worker, self.config(), observer=MemoryObserver(), source="fixture")
        with self.assertRaisesRegex(BridgeError, "engine/fixture"):
            SGLangRoundBridge(worker, self.config(), observer=MemoryObserver(), source="unknown")

    def test_engine_policy_cannot_bypass_factory_environment_check(self):
        clock = ManualClock()
        worker = WorkerFixture(self.upstream, clock)
        original_params = worker.adaptive_controller.params
        observer = MemoryObserver()
        predictor = ChoosingPredictor(3)
        predictor.contains_fixture_data = False
        with self.assertRaisesRegex(BridgeError, "runtime environment provenance"):
            SGLangRoundBridge(worker, self.config(mode="table", model_path="injected.json"),
                             observer=observer, source="engine", synchronize=clock.synchronize,
                             predictor=predictor)
        self.assertIs(worker.adaptive_controller.params, original_params)
        self.assertEqual(observer.events, [])

    def test_invalid_request_scope_and_pre_action_shapes_fail_before_forward(self):
        for field, value in (("grammar", object()), ("lora_id", "adapter"), ("session", object()),
                             ("multimodal_inputs", object()), ("input_embeds", object()),
                             ("beam_group", object()), ("rid", 123)):
            with self.subTest(field=field):
                bridge, _, _, _ = self.bridge()
                request = RequestFixture()
                setattr(request, field, value)
                with self.assertRaises(BridgeError):
                    bridge.begin(batch_for([request]))
        for batch in (batch_for([RequestFixture("same"), RequestFixture("same")]),
                      batch_for(lengths=[]), batch_for(lengths=[True])):
            with self.subTest(batch=batch):
                bridge, _, _, _ = self.bridge()
                with self.assertRaises((BridgeError, ValueError)):
                    bridge.begin(batch)
        bridge, _, _, _ = self.bridge(graph_bs=[1])
        with self.assertRaisesRegex(BridgeError, "capture range"):
            bridge.begin(batch_for([RequestFixture("a"), RequestFixture("b")]))

    def test_prompt_hash_uses_canonical_tokens_and_not_ephemeral_request_id(self):
        first = RequestFixture("run-a", (1, 23))
        self.assertEqual(prompt_token_fingerprint(first), prompt_token_fingerprint(RequestFixture("run-b", (1, 23))))
        self.assertNotEqual(prompt_token_fingerprint(first), prompt_token_fingerprint(RequestFixture("run-a", (12, 3))))
        for tokens in ((), (True,), (-1,), (1.5,)):
            with self.subTest(tokens=tokens), self.assertRaises((BridgeError, ValueError)):
                prompt_token_fingerprint(RequestFixture(tokens=tokens))


class RuntimeConfigurationTests(unittest.TestCase):
    def base_config(self, **changes):
        return {"run_id": "fixture", "output_dir": "rounds", **changes}

    def test_supported_resolved_capabilities_and_each_required_guard(self):
        values = dict(tp_size=1, pp_size=1, dp_size=1, attn_dp_size=1, attn_cp_size=1,
                      dcp_size=1, nnodes=1, num_continuous_decode_steps=1, disable_overlap_schedule=True,
                      speculative_algorithm="EAGLE3", speculative_eagle_topk=1,
                      speculative_adaptive=True, speculative_use_block_verification=False,
                      dtype="torch.bfloat16", kv_cache_dtype="bfloat16", device="cuda:0")
        validate_capabilities(values)
        mutations = {"tp_size": 2, "pp_size": 2, "dp_size": 2, "attn_dp_size": 2, "attn_cp_size": 2,
                     "dcp_size": 2, "nnodes": 2, "num_continuous_decode_steps": 2,
                     "disable_overlap_schedule": False, "speculative_algorithm": "EAGLE",
                     "speculative_eagle_topk": 2, "speculative_adaptive": False,
                     "speculative_use_block_verification": True, "dtype": "float16",
                     "kv_cache_dtype": "fp8_e4m3", "device": "cpu"}
        for name, invalid in mutations.items():
            with self.subTest(field=name), self.assertRaises(BridgeError):
                validate_capabilities({**values, name: invalid})
        for name in ("tp_size", "pp_size", "dp_size", "nnodes"):
            with self.subTest(bool_field=name), self.assertRaises(BridgeError):
                validate_capabilities({**values, name: True})
        for change in ({"load_format": "dummy"}, {"draft_load_format": "dummy"},
                       {"simulate_accept_length": 2}, {"simulate_accept_length": True},
                       {"simulate_accept_length": float("nan")}, {"simulate_accept_length": float("inf")}):
            with self.subTest(fixture_source_guard=change), self.assertRaises(BridgeError):
                validate_capabilities({**values, **change})

    def test_configuration_rejects_unsafe_or_ambiguous_modes(self):
        for change in (
            {"schema_version": True}, {"sglang_version": "0.5.21"}, {"mode": "dynamic"},
            {"mode": "noop"}, {"timing": "none"}, {"mode": "table"}, {"model_path": "unused.json"},
            {"fixed_step": 7}, {"fallback_step": True}, {"max_queue": 0}, {"history_alpha": float("nan")},
            {"history_alpha": 0}, {"history_alpha": 1.1}, {"allow_fixture_model": "yes"},
            {"min_relative_gain": 1}, {"split": "all"}, {"unrecognized": 1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_bridge_config(self.base_config(**change))

    def test_paths_are_resolved_from_configuration_file_and_duplicate_keys_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "bridge.json"
            path.write_text(json.dumps(self.base_config(mode="table", model_path="model.json")))
            config = load_bridge_config(path)
            self.assertEqual(config["output_dir"], str(root / "rounds"))
            self.assertEqual(config["model_path"], str(root / "model.json"))
            path.write_text('{"run_id":"first","run_id":"second","output_dir":"rounds"}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_bridge_config(path)

    def test_factory_without_environment_has_no_sglang_or_cuda_dependency(self):
        with patch.dict("os.environ", {}, clear=True), patch(
                "specpilot.integrations.sglang_runtime.importlib.metadata.version") as version:
            self.assertIsNone(create_worker_bridge(object(), object()))
            version.assert_not_called()

    def test_factory_refuses_unpinned_version_before_any_cuda_access(self):
        with patch.dict("os.environ", {BRIDGE_ENV: "/unused/bridge.json"}), patch(
                "specpilot.integrations.sglang_runtime.importlib.metadata.version", return_value="0.5.21"):
            with self.assertRaisesRegex(BridgeError, "version differs"):
                create_worker_bridge(object(), object())

    def test_factory_cleanup_failure_cannot_mask_original_construction_error(self):
        # The CPU module stubs only reach the factory's failure cleanup path;
        # they never create an engine-labelled observer file or run GPU work.
        runtime = types.ModuleType("sglang.srt.runtime_context")
        runtime.get_parallel = lambda: types.SimpleNamespace(**dict.fromkeys(
            ("tp_size", "pp_size", "dp_size", "attn_dp_size", "attn_cp_size", "dcp_size", "nnodes"), 1))
        runtime.get_schedule = lambda: types.SimpleNamespace(
            disable_overlap_schedule=True, num_continuous_decode_steps=1,
            mem_fraction_static=0.7, max_total_tokens=2048, max_running_requests=1,
            chunked_prefill_size=512, page_size=1)
        runtime.get_spec = lambda: types.SimpleNamespace(speculative_algorithm="EAGLE3",
            speculative_eagle_topk=1, speculative_adaptive=True, speculative_use_block_verification=False)
        runtime.get_model = lambda: types.SimpleNamespace(
            dtype="bfloat16", kv_cache_dtype="bfloat16", context_length=2048)
        runtime.get_exec = lambda: types.SimpleNamespace(
            kernel=types.SimpleNamespace(attention_backend="fixture_backend",
                prefill_attention_backend=None, decode_attention_backend=None),
            graph=types.SimpleNamespace(cuda_graph_bs_decode=[1], cuda_graph_max_bs_decode=1,
                disable_cuda_graph_padding=False,
                cuda_graph_config=types.SimpleNamespace(decode=types.SimpleNamespace(backend="full"))))
        runtime.get_device = lambda: types.SimpleNamespace(device="cuda:0")
        spec_utils = types.ModuleType("sglang.srt.speculative.spec_utils")
        spec_utils.SIMULATE_ACC_LEN = -1
        torch = types.ModuleType("torch")
        torch.__version__ = "cpu-test-stub"
        torch.version = types.SimpleNamespace(cuda="cpu-test-stub")
        torch.cuda = types.SimpleNamespace(get_device_name=lambda _: "CPU factory failure fixture")
        modules = {name: types.ModuleType(name) for name in ("sglang", "sglang.srt", "sglang.srt.speculative")}
        modules.update({runtime.__name__: runtime, spec_utils.__name__: spec_utils, "torch": torch})

        class BrokenObserver(MemoryObserver):
            def close(self):
                raise OSError("secondary recorder cleanup error")

        original = BridgeError("original bridge construction error")
        prefix = "specpilot.integrations.sglang_runtime."
        with patch.dict("os.environ", {BRIDGE_ENV: "/unused/bridge.json"}), patch.dict(sys.modules, modules), \
                patch(prefix + "importlib.metadata.version", return_value="0.5.22"), \
                patch(prefix + "importlib.util.find_spec", return_value=types.SimpleNamespace(origin="/fixture/sglang/__init__.py")), \
                patch(prefix + "load_bridge_config", return_value=validate_bridge_config(self.base_config())), \
                patch("specpilot.integrations.sglang_patch.inspect_patch", return_value={"state": "applied"}), \
                patch(prefix + "RoundObserver", return_value=BrokenObserver()), \
                patch(prefix + "SGLangRoundBridge", side_effect=original), \
                self.assertLogs("specpilot.integrations.sglang_runtime", level="ERROR"):
            with self.assertRaises(BridgeError) as caught:
                create_worker_bridge(types.SimpleNamespace(gpu_id=0,
                    _target_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(
                        kv_cache_dtype="torch.bfloat16", kv_cache_dtype_str="bfloat16")),
                    _draft_worker=types.SimpleNamespace(draft_runner=types.SimpleNamespace(
                        kv_cache_dtype="torch.bfloat16", kv_cache_dtype_str="bfloat16"))), object())
            self.assertIs(caught.exception, original)


if __name__ == "__main__":
    unittest.main()
