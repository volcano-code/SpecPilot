"""Apply the real source patch to byte-verified upstream fixtures, without CUDA."""

from __future__ import annotations

import ast
import copy
import difflib
import gzip
import hashlib
import json
import logging
from pathlib import Path
import signal
import stat
import tempfile
import types
import unittest
from unittest.mock import patch

from specpilot.integrations import sglang_patch as integration

FIXTURE = Path(__file__).parent / "fixtures/sglang_v0522_sources.json.gz"
WORKER = "srt/speculative/eagle_worker_v2.py"
SCHEDULER = "srt/managers/scheduler.py"


def _class(source: str, name: str) -> ast.ClassDef:
    return next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == name)


def _method(class_node: ast.ClassDef, name: str) -> ast.FunctionDef:
    return next(node for node in class_node.body if isinstance(node, ast.FunctionDef) and node.name == name)


class PatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = json.loads(gzip.decompress(FIXTURE.read_bytes()))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "sglang"
        self.originals = {}
        for relative in integration.ORIGINAL_SHA256:
            row = self.upstream["files"]["python/sglang/" + relative]
            data = row["content"].encode("utf-8")
            self.originals[relative] = data
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def test_fixtures_match_upstream_git_blob_and_source_hashes(self):
        self.assertEqual(self.upstream["ref"], "v0.5.22")
        for path, row in self.upstream["files"].items():
            with self.subTest(path=path):
                data = row["content"].encode("utf-8")
                self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
                self.assertEqual(hashlib.sha1(("blob " + str(len(data)) + "\0").encode() + data).hexdigest(), row["git_blob_sha"])
                ast.parse(row["content"], filename=path)

    def test_distributed_diff_and_manifest_match_the_verified_transformation(self):
        patch_root = Path(__file__).resolve().parents[1] / "patches"
        manifest = json.loads((patch_root / "sglang_v0522_manifest.json").read_text())
        rows = {row["path"]: row for row in manifest["files"]}
        self.assertEqual(set(rows), set(self.originals))
        expected_diff = []
        for relative, original in self.originals.items():
            changed = integration.transform_source(relative, original)
            self.assertEqual(rows[relative]["original_sha256"], hashlib.sha256(original).hexdigest())
            self.assertEqual(rows[relative]["patched_sha256"], hashlib.sha256(changed).hexdigest())
            self.assertEqual(rows[relative]["upstream_blob_sha"], integration.UPSTREAM_BLOB_SHA[relative])
            expected_diff.extend(difflib.unified_diff(
                original.decode().splitlines(keepends=True), changed.decode().splitlines(keepends=True),
                fromfile="a/python/sglang/" + relative, tofile="b/python/sglang/" + relative))
        self.assertEqual((patch_root / "sglang-v0.5.22-specpilot.patch").read_text(), "".join(expected_diff))

    def test_inspection_and_default_dry_run_never_change_source(self):
        report = integration.inspect_patch(self.root)
        self.assertEqual(report["state"], "clean")
        self.assertTrue(report["safe_to_apply"])
        plan = integration.apply_patch(self.root)
        self.assertTrue(plan["dry_run"])
        self.assertFalse(plan["changed"])
        self.assertEqual(plan["planned_state"], "applied")
        self.assertFalse((self.root / "_specpilot_patch_backup").exists())
        for relative, original in self.originals.items():
            self.assertEqual((self.root / relative).read_bytes(), original)

    def test_apply_and_revert_are_byte_exact_and_idempotent(self):
        applied = integration.apply_patch(self.root, dry_run=False)
        self.assertTrue(applied["changed"])
        self.assertEqual(applied["state"], "applied")
        self.assertFalse(applied["gpu_execution_verified"])
        self.assertFalse(applied["runtime_bridge_enabled"])
        self.assertFalse(integration.apply_patch(self.root, dry_run=False)["changed"])
        self.assertFalse(integration.revert_patch(self.root)["changed"])
        self.assertEqual(integration.inspect_patch(self.root)["state"], "applied")
        reverted = integration.revert_patch(self.root, dry_run=False)
        self.assertEqual(reverted["state"], "clean")
        self.assertFalse(integration.revert_patch(self.root, dry_run=False)["changed"])
        for relative, original in self.originals.items():
            self.assertEqual((self.root / relative).read_bytes(), original)

    def test_modified_upstream_source_is_never_overwritten(self):
        path = self.root / WORKER
        path.write_bytes(path.read_bytes() + b"\n# local user modification\n")
        before = {relative: (self.root / relative).read_bytes() for relative in self.originals}
        with self.assertRaisesRegex(integration.PatchError, "unrecognized"):
            integration.apply_patch(self.root, dry_run=False)
        for relative, original in before.items():
            self.assertEqual((self.root / relative).read_bytes(), original)

    def test_modified_patched_source_is_not_destroyed_by_revert(self):
        integration.apply_patch(self.root, dry_run=False)
        path = self.root / WORKER
        path.write_bytes(path.read_bytes() + b"\n# new user modification\n")
        before = path.read_bytes()
        with self.assertRaisesRegex(integration.PatchError, "unrecognized"):
            integration.revert_patch(self.root, dry_run=False)
        self.assertEqual(path.read_bytes(), before)

    def test_known_mixed_state_can_be_recovered_but_not_reapplied(self):
        integration.apply_patch(self.root, dry_run=False)
        (self.root / WORKER).write_bytes(self.originals[WORKER])
        self.assertEqual(integration.inspect_patch(self.root)["state"], "mixed")
        with self.assertRaisesRegex(integration.PatchError, "mixed"):
            integration.apply_patch(self.root, dry_run=False)
        self.assertEqual(integration.revert_patch(self.root, dry_run=False)["state"], "clean")

    def test_second_target_write_failure_rolls_back_first_target(self):
        real_write = integration._atomic_write
        failing_path = self.root / SCHEDULER
        failed = False

        def write(path, data, mode=0o644):
            nonlocal failed
            if path == failing_path and not failed:
                failed = True
                raise OSError("injected second-target write failure")
            return real_write(path, data, mode)

        with patch.object(integration, "_atomic_write", side_effect=write):
            with self.assertRaisesRegex(OSError, "injected"):
                integration.apply_patch(self.root, dry_run=False)
        self.assertTrue(failed)
        self.assertEqual(integration.inspect_patch(self.root)["state"], "clean")
        for relative, original in self.originals.items():
            self.assertEqual((self.root / relative).read_bytes(), original)

    def test_file_permissions_survive_apply_and_revert(self):
        path = self.root / WORKER
        path.chmod(0o640)
        integration.apply_patch(self.root, dry_run=False)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)
        integration.revert_patch(self.root, dry_run=False)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)

    def test_symlink_to_outside_root_is_rejected(self):
        outside = Path(self.temporary.name) / "outside.py"
        outside.write_bytes(self.originals[WORKER])
        target = self.root / WORKER
        target.unlink()
        target.symlink_to(outside)
        self.assertEqual(integration.inspect_patch(self.root)["state"], "unrecognized")
        with self.assertRaises(integration.PatchError):
            integration.apply_patch(self.root, dry_run=False)
        self.assertEqual(outside.read_bytes(), self.originals[WORKER])

    def test_backup_directory_cannot_redirect_writes_outside_installation(self):
        outside = Path(self.temporary.name) / "outside_backups"
        outside.mkdir()
        (self.root / "_specpilot_patch_backup").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(integration.PatchError, "outside"):
            integration.apply_patch(self.root, dry_run=False)
        self.assertEqual(list(outside.iterdir()), [])
        for relative, original in self.originals.items():
            self.assertEqual((self.root / relative).read_bytes(), original)

    def test_source_patch_preserves_the_entire_upstream_forward_algorithm(self):
        original = self.originals[WORKER]
        changed = integration.transform_source(WORKER, original)
        before, after = _class(original.decode(), "EAGLEWorkerV2"), _class(changed.decode(), "EAGLEWorkerV2")
        original_forward = _method(before, "forward_batch_generation")
        changed_forward = copy.deepcopy(_method(after, "_specpilot_forward_batch_generation_impl"))
        changed_forward.name = "forward_batch_generation"
        self.assertEqual(ast.dump(original_forward), ast.dump(changed_forward))
        self.assertEqual(ast.dump(_class(original.decode(), "EagleDraftWorker")), ast.dump(_class(changed.decode(), "EagleDraftWorker")))
        for method in ("verify", "on_verify_complete_cpu", "activate_step_by_batch", "apply_runtime_state", "init_cuda_graphs"):
            self.assertEqual(ast.dump(_method(before, method)), ast.dump(_method(after, method)))

    def _worker_wrapper(self):
        source = integration.transform_source(WORKER, self.originals[WORKER]).decode()
        method = _method(_class(source, "EAGLEWorkerV2"), "forward_batch_generation")
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                                 ast.ClassDef(name="Wrapper", bases=[], keywords=[], body=[method], decorator_list=[])], type_ignores=[])
        namespace = {"logger": logging.getLogger("specpilot-patch-test")}
        exec(compile(ast.fix_missing_locations(module), "actual_patched_wrapper.py", "exec"), namespace)
        return namespace["Wrapper"]()

    def test_actual_patched_wrapper_preserves_arguments_and_result_identity(self):
        worker, result, batch = self._worker_wrapper(), object(), object()
        order, ticket = [], object()
        worker._specpilot_bridge = types.SimpleNamespace(
            begin=lambda current: (order.append(("begin", current)) or ticket),
            finish=lambda current, output: order.append(("finish", current, output)),
            abort=lambda *_: self.fail("unexpected abort"),
        )
        options = {"on_publish": object(), "grammar_barrier": object(), "pp_proxy_tensors": object()}

        def original(current, **kwargs):
            order.append(("upstream", current, kwargs))
            return result

        worker._specpilot_forward_batch_generation_impl = original
        self.assertIs(worker.forward_batch_generation(batch, **options), result)
        self.assertEqual(order, [("begin", batch), ("upstream", batch, options), ("finish", ticket, result)])

    def test_no_bridge_and_prefill_ticket_do_not_run_observer_finish(self):
        for bridge in (None, types.SimpleNamespace(begin=lambda _: None, finish=lambda *_: self.fail("prefill finish"))):
            worker, result = self._worker_wrapper(), object()
            worker._specpilot_bridge = bridge
            worker._specpilot_forward_batch_generation_impl = lambda *_, **__: result
            self.assertIs(worker.forward_batch_generation(object()), result)

    def test_actual_wrapper_preserves_engine_exception_and_records_abort(self):
        worker, ticket, error, seen = self._worker_wrapper(), object(), RuntimeError("engine failure"), []
        worker._specpilot_bridge = types.SimpleNamespace(begin=lambda _: ticket,
            finish=lambda *_: self.fail("finish after error"), abort=lambda *args: seen.append(args))

        def fail(*_, **__):
            raise error

        worker._specpilot_forward_batch_generation_impl = fail
        with self.assertRaises(RuntimeError) as caught:
            worker.forward_batch_generation(object())
        self.assertIs(caught.exception, error)
        self.assertEqual(seen, [(ticket, error)])

    def test_abort_observer_failure_cannot_mask_engine_failure(self):
        worker, error = self._worker_wrapper(), RuntimeError("engine failure")

        def fail(*_, **__):
            raise error

        def bad_abort(*_):
            raise ValueError("observer failure")

        worker._specpilot_bridge = types.SimpleNamespace(begin=lambda _: object(), abort=bad_abort)
        worker._specpilot_forward_batch_generation_impl = fail
        with self.assertLogs("specpilot-patch-test", level="ERROR"):
            with self.assertRaises(RuntimeError) as caught:
                worker.forward_batch_generation(object())
        self.assertIs(caught.exception, error)

    def test_scheduler_hook_executes_after_decode_processor_commit(self):
        source = integration.transform_source(SCHEDULER, self.originals[SCHEDULER]).decode()
        method = _method(_class(source, "Scheduler"), "process_batch_result")
        decode = next(node for node in method.body if isinstance(node, ast.If)
                      and isinstance(node.test, ast.Call) and isinstance(node.test.func, ast.Attribute)
                      and node.test.func.attr == "is_decode")
        function = ast.FunctionDef(name="run", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=name) for name in ("self", "batch", "result")], kwonlyargs=[], kw_defaults=[], defaults=[]), body=decode.body, decorator_list=[])
        module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
        namespace = {}
        exec(compile(module, "actual_patched_scheduler_hook.py", "exec"), namespace)
        order = []
        state = types.SimpleNamespace(committed=False)
        def commit(batch, result):
            state.committed = True
            order.append("upstream_commit")
        def observe(batch, result):
            self.assertTrue(state.committed)
            order.append("after_commit")
        scheduler = types.SimpleNamespace(batch_result_processor=types.SimpleNamespace(process_batch_result_decode=commit),
            model_worker=types.SimpleNamespace(_specpilot_bridge=types.SimpleNamespace(after_commit=observe)))
        namespace["run"](scheduler, object(), object())
        self.assertEqual(order, ["upstream_commit", "after_commit"])

    def _scheduler_entry(self, order, bridge, *, engine_error=None, initialization_error=None):
        """Execute the entire patched process entry and real ShutdownReq handler."""
        source = integration.transform_source(SCHEDULER, self.originals[SCHEDULER]).decode()
        entry = next(node for node in ast.parse(source).body
                     if isinstance(node, ast.FunctionDef) and node.name == "run_scheduler_process")
        handler = copy.deepcopy(_method(_class(source, "Scheduler"), "handle_shutdown"))
        handler.name = "handle_shutdown"
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                                 entry, handler], type_ignores=[])
        scheduler = types.SimpleNamespace(
            model_worker=types.SimpleNamespace(_specpilot_bridge=bridge),
            gracefully_exit=False,
            metrics_reporter=types.SimpleNamespace(_shutdown_fpm=lambda: order.append("fpm_close")),
            release_host_resources=lambda: order.append("host_release"),
            get_init_info=lambda: {"status": "ready"},
        )

        def event_loop():
            order.append("event_loop")
            if engine_error is not None:
                raise engine_error
            namespace["handle_shutdown"](scheduler, object())
            order.append("shutdown_requested")

        def build_scheduler(*_):
            if initialization_error is not None:
                raise initialization_error
            return scheduler

        scheduler.run_event_loop = event_loop
        parent = types.SimpleNamespace(send_signal=lambda value: order.append(("parent_signal", value)))
        namespace = {
            "logger": logging.getLogger("specpilot-patch-test"),
            "load_plugins": lambda: None,
            "resolve_spawn_dp_rank": lambda value: value,
            "publish": lambda *_, **__: None,
            "SpawnRanks": types.SimpleNamespace,
            "spawn_world_rank": lambda *_, **__: 0,
            "configure_scheduler_process": lambda *_, **__: None,
            "psutil": types.SimpleNamespace(Process=lambda: types.SimpleNamespace(parent=lambda: parent)),
            "get_observability": lambda: types.SimpleNamespace(enable_trace=False),
            "Scheduler": build_scheduler,
            "get_exception_traceback": lambda: "fixture engine error",
            "signal": signal,
            "envs": types.SimpleNamespace(SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION=types.SimpleNamespace(get=lambda: False)),
            "abort_distributed_environment": lambda: order.append("distributed_abort"),
        }
        exec(compile(ast.fix_missing_locations(module), "actual_patched_scheduler_process.py", "exec"), namespace)

        def run():
            return namespace["run_scheduler_process"](
                object(), object(), 0, 0, 0, None, types.SimpleNamespace(send=lambda _: None))

        return run, scheduler

    def test_scheduler_graceful_shutdown_closes_observer_once_before_native_cleanup(self):
        order = []
        bridge = types.SimpleNamespace(close=lambda: order.append("observer_close"))
        run, scheduler = self._scheduler_entry(order, bridge)
        run()
        self.assertTrue(scheduler.gracefully_exit)
        self.assertEqual(order, ["event_loop", "shutdown_requested", "observer_close",
                                 "fpm_close", "host_release", "distributed_abort"])

    def test_scheduler_without_bridge_keeps_native_graceful_cleanup(self):
        order = []
        run, _ = self._scheduler_entry(order, None)
        run()
        self.assertEqual(order, ["event_loop", "shutdown_requested", "fpm_close",
                                 "host_release", "distributed_abort"])

    def test_observer_close_failure_does_not_mask_propagating_engine_exception(self):
        class EngineAbort(BaseException):
            pass

        order, error = [], EngineAbort("engine interrupted")

        def close():
            order.append("observer_close")
            raise ValueError("observer close failure")

        run, scheduler = self._scheduler_entry(order, types.SimpleNamespace(close=close), engine_error=error)
        with self.assertLogs("specpilot-patch-test", level="ERROR"):
            with self.assertRaises(EngineAbort) as caught:
                run()
        self.assertIs(caught.exception, error)
        self.assertFalse(scheduler.gracefully_exit)
        self.assertEqual(order, ["event_loop", "observer_close", "fpm_close"])

    def test_observer_close_failure_preserves_upstream_engine_exception_reporting(self):
        order = []

        def close():
            order.append("observer_close")
            raise ValueError("observer close failure")

        run, _ = self._scheduler_entry(order, types.SimpleNamespace(close=close),
                                       engine_error=RuntimeError("engine failure"))
        with self.assertLogs("specpilot-patch-test", level="ERROR") as messages:
            run()
        self.assertTrue(any("Scheduler hit an exception: fixture engine error" in line for line in messages.output))
        self.assertEqual(order, ["event_loop", ("parent_signal", signal.SIGQUIT),
                                 "observer_close", "fpm_close"])

    def test_scheduler_initialization_failure_does_not_access_unbuilt_worker(self):
        order = []
        run, _ = self._scheduler_entry(order, None, initialization_error=RuntimeError("init failed"))
        with self.assertLogs("specpilot-patch-test", level="ERROR"):
            run()
        self.assertEqual(order, [("parent_signal", signal.SIGQUIT)])


if __name__ == "__main__":
    unittest.main()
