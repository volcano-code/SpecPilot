"""Real isolated Python fixtures for native qualification; no GPU or downloads."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import venv

from specpilot import phase1_native as native
from specpilot import phase1_process as process_api


ROOT = Path(__file__).resolve().parents[1]
CPU_OK = ("fixture_cpu", "required_cpu", "detail = {'operation': 'fixture', 'answer': 42}")
IMPORT_OK = ("torchaudio_import", "native_diagnostic", "detail = {'operation': 'fixture_import'}")
# Failure structure from Actions run 47109641160, with a synthetic host prefix.
SGL_KERNEL_WRAPPED_ERROR = """
[sgl_kernel] CRITICAL: Could not load any common_ops library!

Attempted locations:
1. Architecture-specific pattern: /synthetic-specpilot/engine/lib/python3.12/site-packages/sgl_kernel/sm100/common_ops.* - found files: ['/synthetic-specpilot/engine/lib/python3.12/site-packages/sgl_kernel/sm100/common_ops.abi3.so']
2. Fallback pattern: /synthetic-specpilot/engine/lib/python3.12/site-packages/sgl_kernel/common_ops.* - found files: []
3. Standard Python import: common_ops - failed

GPU Info:
- Compute capability: None
- Expected variant: CPU/No GPU detected (using precise math)
- CUDA version: 13.0

Please ensure sgl_kernel is properly installed with:
pip install --upgrade sglang-kernel

Error details from previous import attempts:
- ImportError: libcuda.so.1: cannot open shared object file: No such file or directory
- ModuleNotFoundError: No module named 'common_ops'
"""
SGL_KERNEL_PACKAGE = "/synthetic-specpilot/engine/lib/python3.12/site-packages/sgl_kernel"


def _sgl_kernel_detail():
    return {"module": "sgl_kernel", "version": "0.4.10", "operation": "package_import_only",
            "package_dir": SGL_KERNEL_PACKAGE,
            "module_spec_origin": SGL_KERNEL_PACKAGE + "/__init__.py",
            "loader_source_sha256": "70759ca793c2bd60b5d5f6eb5727d770db6a33fc89ff4806f7be50d5423a637d",
            "architecture_candidates": [SGL_KERNEL_PACKAGE + "/sm100/common_ops.abi3.so"],
            "fallback_candidates": [], "torch_cuda_version": "13.0",
            "driver_library_probe": {"library": "libcuda.so.1", "status": "blocked", "error_type": "OSError",
                                     "error_message": "libcuda.so.1: cannot open shared object file: No such file or directory"}}


@unittest.skipUnless(process_api.process_support()["supported"], "Requires Linux procfs and pidfds")
class Phase1NativeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.counter = 0

    def _probe(self, probes=(CPU_OK, IMPORT_OK), **kwargs):
        self.counter += 1
        output = self.root / f"probe-{self.counter}"
        with patch.object(native, "_PROBES", probes):
            report = native.probe_native_environment(output, timeout_s=kwargs.pop("timeout_s", 15),
                                                     per_probe_timeout_s=kwargs.pop("per_probe_timeout_s", 3), **kwargs)
        self.assertEqual(report, json.loads((output / "native.json").read_text()))
        return report, output

    def _not_live(self, pid):
        try:
            identity = process_api._identity(pid)
        except (FileNotFoundError, ProcessLookupError):
            return
        self.assertFalse(identity.live, f"Fixture process {pid} remains alive")

    def test_fixed_suite_runs_each_native_operation_in_separate_child(self):
        probes = tuple((name, role, "import os; detail = {'pid': os.getpid()}")
                       for name, role, _ in native._PROBES)
        report, output = self._probe(probes)
        self.assertTrue(report["passed"])
        self.assertTrue(report["cpu_checks_passed"])
        self.assertTrue(report["all_native_imports_passed"])
        self.assertEqual(report["suite"], "phase1-native-cpu-v2")
        self.assertEqual(sum(item[1] == "required_cpu" for item in native._PROBES), 5)
        self.assertEqual(report["summary"], {"planned": 9, "completed": 9, "passed": 9,
                                              "hardware_blocked": 0, "blocked": 0})
        pids = [item["result"]["detail"]["pid"] for item in report["probes"]]
        self.assertEqual(len(set(pids)), 9)
        self.assertNotIn(os.getpid(), pids)
        for item in report["probes"]:
            self.assertEqual(item["result"]["network_namespace"], os.readlink("/proc/self/ns/net"))
            self.assertEqual(item["result"]["interpreter"]["executable"], sys.executable)
            self.assertTrue(item["process_shutdown"]["clean"])
            self.assertEqual(item["process_shutdown"]["term_signalled"], 0)
            self.assertTrue((output / "logs" / f"{item['probe_id']}.result.json").is_file())
        for key in ("deployment_ready", "source_independently_attested", "model_execution_verified",
                    "model_weights_downloaded", "gpu_execution_verified", "performance_claims_allowed"):
            self.assertIs(report[key], False, key)
        self.assertFalse(report["python_audit_guard"]["native_c_network_isolation_verified"])

    def test_private_environment_drops_inherited_credentials_proxies_and_global_caches(self):
        program = """
import os, sys
from pathlib import Path
for key in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY',
            'PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'GITHUB_TOKEN', 'AWS_SECRET_ACCESS_KEY', 'HOME'):
    assert key not in os.environ, key
assert sys.flags.isolated == 1 and sys.flags.dont_write_bytecode == 1
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert os.environ['HF_HUB_OFFLINE'] == '1'
assert os.environ['TRANSFORMERS_OFFLINE'] == '1'
root = Path.cwd()
for key in ('HF_HOME', 'HF_HUB_CACHE', 'HF_DATASETS_CACHE', 'TORCH_HOME',
            'TORCH_EXTENSIONS_DIR', 'TRITON_CACHE_DIR', 'CUDA_CACHE_PATH', 'XDG_CACHE_HOME',
            'FLASHINFER_WORKSPACE_BASE', 'SGLANG_CACHE_DIR', 'XDG_CONFIG_HOME', 'TMPDIR', 'NETRC'):
    assert Path(os.environ[key]).is_relative_to(root), key
assert Path(os.environ['NETRC']).read_text() == ''
assert not (root / 'home').exists()
detail = {'home_environment_present': 'HOME' in os.environ, 'isolated': sys.flags.isolated}
"""
        inherited = {key: "should-not-appear" for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HTTP_PROXY",
                     "HTTPS_PROXY", "ALL_PROXY", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "GITHUB_TOKEN",
                     "AWS_SECRET_ACCESS_KEY", "HOME", "HF_HOME", "TORCH_HOME")}
        with patch.dict(os.environ, inherited):
            report, output = self._probe((("fixture_cpu", "required_cpu", program),))
        self.assertTrue(report["passed"])
        self.assertNotIn("should-not-appear", (output / "native.json").read_text())
        self.assertFalse(report["probes"][0]["result"]["detail"]["home_environment_present"])
        self.assertIn("pwd home fallback", report["filesystem_isolation"])

    def test_venv_symlink_and_interpreter_prefix_are_preserved(self):
        environment = self.root / "isolated-venv"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
        executable = environment / "bin/python"
        report, _ = self._probe(python_executable=str(executable))
        self.assertTrue(report["passed"])
        interpreter = report["probes"][0]["result"]["interpreter"]
        self.assertEqual(interpreter["executable"], str(executable))
        self.assertEqual(interpreter["prefix"], str(environment))
        self.assertNotEqual(interpreter["prefix"], interpreter["base_prefix"])

    def test_venv_pth_startup_is_guarded_before_package_imports(self):
        environment = self.root / "startup-venv"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
        site_packages = environment / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
        marker = self.root / "unguarded-startup-marker"
        (site_packages / "fixture.pth").write_text(f"import os; os.system('touch {marker}')\n")
        report, _ = self._probe((CPU_OK,), python_executable=str(environment / "bin/python"))
        self.assertFalse(marker.exists())
        self.assertFalse(report["passed"])
        result = report["probes"][0]
        self.assertEqual(result["reason"], "operation_blocked")
        self.assertIn("os.system", result["result"]["blocked_operations"])
        self.assertEqual(result["result"]["interpreter"]["prefix"], str(environment))

    def test_missing_driver_is_pending_only_for_native_diagnostic(self):
        diagnostic = ("sgl_kernel_import", "native_diagnostic",
                      "raise ImportError('libcuda.so.1: cannot open shared object file: No such file or directory')")
        report, _ = self._probe((CPU_OK, diagnostic))
        self.assertTrue(report["passed"])
        self.assertTrue(report["cpu_checks_passed"])
        self.assertTrue(report["non_hardware_diagnostics_passed"])
        self.assertFalse(report["all_native_imports_passed"])
        self.assertTrue(report["driver_dependent_checks_pending"])
        self.assertEqual(report["status"], "cpu_passed_hardware_pending")
        self.assertEqual(report["probes"][1]["status"], "hardware_blocked")
        self.assertEqual(report["blockers"], [])
        self.assertFalse(report["deployment_ready"])

    def test_driver_exception_in_required_cpu_check_blocks_cpu_gate(self):
        program = "raise OSError('libcuda.so.1: cannot open shared object file: No such file or directory')"
        report, _ = self._probe((("sglang_import", "required_cpu", program), IMPORT_OK))
        self.assertFalse(report["passed"])
        self.assertFalse(report["cpu_checks_passed"])
        self.assertEqual(report["probes"][0]["reason"], "native_import_or_operation_failed")
        self.assertFalse(report["driver_dependent_checks_pending"])

    def test_observed_sgl_kernel_wrapper_is_pending_with_independent_bound_evidence(self):
        detail = _sgl_kernel_detail()
        program = f"detail = {detail!r}; raise ImportError({SGL_KERNEL_WRAPPED_ERROR!r})"
        report, _ = self._probe((CPU_OK, ("sgl_kernel_import", "native_diagnostic", program)))
        self.assertTrue(report["passed"])
        self.assertTrue(report["cpu_checks_passed"])
        self.assertFalse(report["all_native_imports_passed"])
        self.assertTrue(report["driver_dependent_checks_pending"])
        self.assertEqual(report["probes"][1]["hardware_blocker"], "sglang_kernel_0_4_10_driver_library_missing")
        self.assertEqual(report["probes"][1]["result"]["error_message"], SGL_KERNEL_WRAPPED_ERROR)
        self.assertEqual(report["probes"][1]["result"]["detail"], detail)
        self.assertFalse(report["gpu_execution_verified"])
        self.assertFalse(report["deployment_ready"])

    def test_sgl_kernel_wrapper_requires_version_source_origin_files_and_driver_evidence(self):
        changes = ({"version": "0.4.11"}, {"loader_source_sha256": "0" * 64},
                   {"module": "unrelated_module"}, {"module_spec_origin": "/elsewhere/sgl_kernel/__init__.py"},
                   {"architecture_candidates": []},
                   {"architecture_candidates": [SGL_KERNEL_PACKAGE + "/sm100/common_ops.abi3.so", "/another.so"]},
                   {"fallback_candidates": [SGL_KERNEL_PACKAGE + "/common_ops.abi3.so"]},
                   {"driver_library_probe": None},
                   {"driver_library_probe": {"library": "libcuda.so.1", "status": "loaded", "error_type": None, "error_message": None}},
                   {"driver_library_probe": {"library": "libcuda.so.1", "status": "blocked", "error_type": "OSError", "error_message": "libcuda.so.1: undefined symbol: driver_abi"}},
                   {"torch_cuda_version": "12.8"}, {"package_dir": "/other/sgl_kernel"})
        for change in changes:
            with self.subTest(change=change):
                detail = {**_sgl_kernel_detail(), **change}
                result = {"error_type": "ImportError", "error_message": SGL_KERNEL_WRAPPED_ERROR, "detail": detail}
                self.assertIsNone(native._hardware_blocker("sgl_kernel_import", result))
        unbound = {"error_type": "ImportError", "error_message": SGL_KERNEL_WRAPPED_ERROR, "detail": {}}
        self.assertIsNone(native._hardware_blocker("sgl_kernel_import", unbound))
        self.assertIsNone(native._hardware_blocker("flashinfer_import", {**unbound, "detail": _sgl_kernel_detail()}))

    def test_fixed_sgl_kernel_program_collects_failure_evidence_from_real_isolated_package(self):
        environment = self.root / "kernel-fixture-venv"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
        site_packages = environment / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
        package = site_packages / "sgl_kernel"
        (package / "sm100").mkdir(parents=True)
        (package / "sm100/common_ops.abi3.so").write_bytes(b"local fixture; never imported")
        source = b"# Deliberately different loader; this may not be classified as the pinned source.\n"
        (package / "load_utils.py").write_bytes(source)
        message = SGL_KERNEL_WRAPPED_ERROR.replace(SGL_KERNEL_PACKAGE, str(package))
        (package / "__init__.py").write_text(f"import torch\nraise ImportError({message!r})\n")
        (site_packages / "torch.py").write_text("from types import SimpleNamespace\nversion = SimpleNamespace(cuda='13.0')\n")
        metadata = site_packages / "sglang_kernel-0.4.10.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: sglang-kernel\nVersion: 0.4.10\n")
        probe = next(item for item in native._PROBES if item[0] == "sgl_kernel_import")
        report, _ = self._probe((CPU_OK, probe), python_executable=str(environment / "bin/python"))
        record = report["probes"][1]
        detail = record["result"]["detail"]
        self.assertFalse(report["passed"])
        self.assertEqual(record["reason"], "native_import_or_operation_failed")
        self.assertEqual(record["result"]["error_message"], message)
        self.assertEqual(detail["version"], "0.4.10")
        self.assertEqual(detail["package_dir"], str(package))
        self.assertEqual(detail["module_spec_origin"], str(package / "__init__.py"))
        self.assertEqual(detail["loader_source_sha256"], hashlib.sha256(source).hexdigest())
        self.assertEqual(detail["architecture_candidates"], [str(package / "sm100/common_ops.abi3.so")])
        self.assertEqual(detail["fallback_candidates"], [])
        self.assertEqual(detail["torch_cuda_version"], "13.0")
        self.assertEqual(detail["driver_library_probe"]["library"], "libcuda.so.1")
        self.assertIn(detail["driver_library_probe"]["status"], {"blocked", "loaded"})

    def test_sgl_kernel_mixed_abi_or_unrelated_dependency_failures_still_block(self):
        variants = (
            SGL_KERNEL_WRAPPED_ERROR + "- ImportError: native.so: undefined symbol: incompatible_abi\n",
            SGL_KERNEL_WRAPPED_ERROR.replace("- ModuleNotFoundError: No module named 'common_ops'",
                                             "- ImportError: fallback.so: undefined symbol: incompatible_abi"),
            SGL_KERNEL_WRAPPED_ERROR.replace("libcuda.so.1: cannot open shared object file: No such file or directory",
                                             "libcuda.so.1: undefined symbol: incompatible_driver_abi"),
            SGL_KERNEL_WRAPPED_ERROR.replace("No module named 'common_ops'", "No module named 'unrelated_dependency'"),
            SGL_KERNEL_WRAPPED_ERROR.replace("- ModuleNotFoundError: No module named 'common_ops'",
                                             "- ImportError: libcudart.so.13: cannot open shared object file: No such file or directory\n- ModuleNotFoundError: No module named 'common_ops'"),
            SGL_KERNEL_WRAPPED_ERROR.replace("- Compute capability: None", "- Compute capability: 100"),
        )
        for message in variants:
            with self.subTest(message=message):
                program = f"detail = {_sgl_kernel_detail()!r}; raise ImportError({message!r})"
                report, _ = self._probe((CPU_OK, ("sgl_kernel_import", "native_diagnostic", program)))
                self.assertFalse(report["passed"])
                self.assertTrue(report["cpu_checks_passed"])
                self.assertFalse(report["driver_dependent_checks_pending"])
                self.assertEqual(report["probes"][1]["reason"], "native_import_or_operation_failed")

    def test_partial_failure_details_are_retained_and_sanitized(self):
        program = "detail = {'diagnostic': 'token=fixture-partial-secret'}; raise ImportError('fixture failure')"
        report, output = self._probe((CPU_OK, ("sgl_kernel_import", "native_diagnostic", program)))
        self.assertFalse(report["passed"])
        self.assertEqual(report["probes"][1]["result"]["detail"], {"diagnostic": "token=[redacted]"})
        for path in [output / "native.json", *(output / "logs").iterdir()]:
            self.assertNotIn("fixture-partial-secret", path.read_text())

    def test_abi_missing_dependency_and_unknown_runtime_errors_are_not_skipped(self):
        failures = (("ImportError", "libcuda.so.1: undefined symbol: incompatible_abi"),
                    ("OSError", "libcudart.so.12: cannot open shared object file: No such file or directory"),
                    ("ModuleNotFoundError", "No module named 'flashinfer'"),
                    ("RuntimeError", "CUDA unknown error while initializing kernels"),
                    ("RuntimeError", "Found no NVIDIA driver on your system. Please check that you have an NVIDIA GPU; unexpected nested error"),
                    ("ImportError", "unexpected prefix: libcuda.so.1: cannot open shared object file: No such file or directory"))
        for error, message in failures:
            with self.subTest(error=error, message=message):
                probe = ("flashinfer_import", "native_diagnostic", f"raise {error}({message!r})")
                report, _ = self._probe((CPU_OK, probe))
                self.assertFalse(report["passed"])
                self.assertTrue(report["cpu_checks_passed"])
                self.assertFalse(report["non_hardware_diagnostics_passed"])
                self.assertFalse(report["driver_dependent_checks_pending"])
                self.assertEqual(report["probes"][1]["reason"], "native_import_or_operation_failed")

    def test_known_device_messages_have_explicit_hardware_categories(self):
        examples = (("OSError", "/usr/lib/libnvidia-ml.so.1: cannot open shared object file: No such file or directory",
                     "gpu_driver_shared_library_missing"),
                    ("RuntimeError", "No CUDA GPUs are available", "cuda_device_unavailable"),
                    ("RuntimeError", "Found no NVIDIA driver on your system. Please check that you have an NVIDIA GPU and installed a driver from http://www.nvidia.com/Download/index.aspx",
                     "nvidia_driver_unavailable"))
        for error, message, expected in examples:
            with self.subTest(error=error, message=message):
                self.assertEqual(native._hardware_blocker("sgl_kernel_import", {"error_type": error, "error_message": message}), expected)

    def test_python_connect_is_blocked_even_when_package_catches_the_exception(self):
        program = """
import socket
sock = socket.socket()
try:
    sock.connect(('127.0.0.1', 1))
except RuntimeError:
    pass
finally:
    sock.close()
detail = {'swallowed_error': True}
"""
        report, _ = self._probe((("fixture_cpu", "required_cpu", program),))
        record = report["probes"][0]
        self.assertFalse(report["passed"])
        self.assertEqual(record["reason"], "operation_blocked")
        self.assertEqual(record["result"]["blocked_operations"], ["socket.connect"])
        self.assertEqual(record["result"]["error_type"], "ProbeOperationBlocked")

    def test_external_build_process_is_blocked_before_execution(self):
        marker = self.root / "external-command-was-run"
        program = f"""
import subprocess, sys
subprocess.run([sys.executable, '-c', {f'from pathlib import Path; Path({str(marker)!r}).touch()'!r}], check=True)
detail = {{}}
"""
        report, _ = self._probe((("fixture_cpu", "required_cpu", program),))
        self.assertFalse(marker.exists())
        self.assertEqual(report["probes"][0]["reason"], "operation_blocked")
        self.assertIn("subprocess.Popen", report["probes"][0]["result"]["blocked_operations"])

    def test_only_fixed_readonly_platform_queries_are_allowed(self):
        program = """
import subprocess
value = subprocess.check_output(['/usr/bin/uname', '-m'], text=True).strip()
detail = {'machine': value}
"""
        report, _ = self._probe((("fixture_cpu", "required_cpu", program),))
        self.assertTrue(report["passed"])
        discovery = report["probes"][0]["result"]["read_only_discovery_processes"]
        self.assertEqual(discovery[0]["command"], ["/usr/bin/uname", "-m"])
        for command in (("/usr/bin/uname", "--help"), ("/sbin/ldconfig",), ("/bin/sh", "-c", "uname -m")):
            with self.subTest(command=command):
                bad = f"import subprocess; subprocess.run({list(command)!r}); detail = {{}}"
                failed, _ = self._probe((("fixture_cpu", "required_cpu", bad),))
                self.assertEqual(failed["probes"][0]["reason"], "operation_blocked")

    def test_stdout_cannot_spoof_the_separate_structured_result(self):
        program = """
print('{"status":"passed","passed":true}')
raise ImportError('undefined symbol: fixture_native_abi')
"""
        report, output = self._probe((("fixture_cpu", "required_cpu", program),))
        record = report["probes"][0]
        self.assertFalse(report["passed"])
        self.assertEqual(record["result"]["error_type"], "ImportError")
        self.assertIn('"passed":true', (output / record["stdout_artifact"]["path"]).read_text())

    def test_all_retained_logs_and_json_are_sanitized_with_artifact_hashes(self):
        sensitive = "authorization: Bearer fixture-secret\nhttps://alice:fixture-password@invalid.local/a?token=fixture-query\ntoken=fixture-token"
        program = f"import sys; print({sensitive!r}); print({sensitive!r}, file=sys.stderr); detail = {{'diagnostic': {sensitive!r}}}"
        report, output = self._probe((("fixture_cpu", "required_cpu", program),))
        self.assertTrue(report["passed"])
        for path in [output / "native.json", *(output / "logs").iterdir()]:
            text = path.read_text()
            for secret in ("fixture-secret", "fixture-password", "fixture-query", "fixture-token"):
                self.assertNotIn(secret, text)
        for channel in ("stdout", "stderr"):
            artifact = report["probes"][0][channel + "_artifact"]
            data = (output / artifact["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), artifact["sha256"])
            self.assertEqual(len(data), artifact["bytes"])

    def test_log_overflow_blocks_and_keeps_only_bounded_diagnostics(self):
        with patch.object(native, "MAX_LOG_BYTES", 1024):
            report, output = self._probe((("fixture_cpu", "required_cpu", "print('x' * 16384); detail = {}"),))
        record = report["probes"][0]
        self.assertFalse(report["passed"])
        self.assertEqual(record["reason"], "probe_log_budget_exceeded")
        self.assertLessEqual(sum(record[channel + "_artifact"]["bytes"] for channel in ("stdout", "stderr")), 1024)
        self.assertTrue(record["process_shutdown"]["clean"])

    def test_result_overflow_blocks_without_a_truncated_success_record(self):
        with patch.object(native, "MAX_RESULT_BYTES", 1024):
            report, _ = self._probe((("fixture_cpu", "required_cpu", "detail = {'large': 'x' * 16384}"),))
        self.assertFalse(report["passed"])
        self.assertEqual(report["probes"][0]["reason"], "probe_result_budget_exceeded")
        self.assertIsNone(report["probes"][0]["result"])

    def test_cache_budget_is_checked_when_child_finishes_before_periodic_poll(self):
        program = "from pathlib import Path; Path('generated.bin').write_bytes(b'x' * 4096); detail = {}"
        with patch.object(native, "MAX_CACHE_BYTES", 1024):
            report, _ = self._probe((("fixture_cpu", "required_cpu", program),))
        self.assertFalse(report["passed"])
        self.assertEqual(report["probes"][0]["reason"], "probe_cache_budget_exceeded")

    def test_timeout_kills_owned_child_and_keeps_bounded_evidence(self):
        marker = self.root / "timed-child"
        program = f"import os, time; from pathlib import Path; Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(30); detail = {{}}"
        start = time.monotonic()
        report, _ = self._probe((("fixture_cpu", "required_cpu", program),), per_probe_timeout_s=0.3)
        self.assertLess(time.monotonic() - start, 5)
        record = report["probes"][0]
        self.assertEqual(record["reason"], "probe_timeout")
        self.assertTrue(record["process_shutdown"]["clean"])
        self.assertGreater(record["process_shutdown"]["term_signalled"], 0)
        self._not_live(int(marker.read_text()))

    def test_total_deadline_stops_later_probes_without_invalidating_completed_cpu_gate(self):
        slow = ("flashinfer_import", "native_diagnostic", "import time; time.sleep(30); detail = {}")
        report, _ = self._probe((CPU_OK, slow, IMPORT_OK), timeout_s=0.4, per_probe_timeout_s=3)
        self.assertFalse(report["passed"])
        self.assertTrue(report["cpu_checks_passed"])
        self.assertEqual(report["summary"]["completed"], 2)
        self.assertIn({"code": "native_suite_timeout"}, report["blockers"])
        self.assertFalse(report["non_hardware_diagnostics_passed"])

    def test_signal_interrupt_retains_report_and_cleans_actual_probe_process(self):
        output, marker = self.root / "interrupted", self.root / "interrupted-child"
        probe_program = f"import os, time; from pathlib import Path; Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(30); detail = {{}}"
        controller = f"""
import sys
from specpilot import phase1_native as native
native._PROBES = (('fixture_cpu', 'required_cpu', {probe_program!r}),)
report = native.probe_native_environment({str(output)!r}, timeout_s=45, per_probe_timeout_s=30)
raise SystemExit(report.get('exit_code', 0 if report['passed'] else 1))
"""
        process = process_api.start_owned_process([sys.executable, "-c", controller], cwd=ROOT,
                                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        descriptor = None
        try:
            deadline = time.monotonic() + 5
            while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(marker.exists(), "Native child did not begin")
            child_pid = int(marker.read_text())
            descriptor = os.pidfd_open(child_pid, 0)
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=5)
            self.assertEqual(process.returncode, 143, stderr.decode())
            report = json.loads((output / "native.json").read_text())
            self.assertEqual(report["status"], "interrupted")
            self.assertEqual(report["exit_code"], 143)
            self.assertFalse(report["passed"])
            self.assertEqual(report["probes"][0]["reason"], "interrupted")
            self.assertTrue(report["probes"][0]["process_shutdown"]["clean"])
            self._not_live(child_pid)
        finally:
            if descriptor is not None:
                try:
                    signal.pidfd_send_signal(descriptor, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.close(descriptor)
            process_api.stop_owned_process(process, 0.2)
            for stream in (process.stdout, process.stderr):
                stream.close()

    def test_signal_during_launch_handshake_is_deferred_until_child_is_owned(self):
        launched = []
        real_start = native.start_owned_process

        def interrupt_launch(*args, **kwargs):
            process = real_start(*args, **kwargs)
            launched.append(process)
            os.kill(os.getpid(), signal.SIGTERM)
            return process

        with patch.object(native, "start_owned_process", side_effect=interrupt_launch):
            report, _ = self._probe((("fixture_cpu", "required_cpu", "import time; time.sleep(30); detail = {}"),))
        self.assertFalse(report["passed"])
        self.assertEqual(report["status"], "interrupted")
        self.assertEqual(report["exit_code"], 143)
        self.assertTrue(report["probes"][0]["process_shutdown"]["clean"])
        self.assertIsNotNone(launched[0].returncode)
        self._not_live(launched[0].pid)

    def test_invalid_protocol_and_nonzero_success_cannot_pass(self):
        replacements = (native._BOOTSTRAP.replace("record['status'] == 'passed' else 1", "False else 1"),
                        native._BOOTSTRAP.replace("'schema_version': 1", "'schema_version': True"),
                        native._BOOTSTRAP.replace("os.write(result_fd, payload)", "os.write(result_fd, b'not JSON')"))
        for bootstrap in replacements:
            with self.subTest(bootstrap=hashlib.sha256(bootstrap.encode()).hexdigest()), patch.object(native, "_BOOTSTRAP", bootstrap):
                report, _ = self._probe((CPU_OK,))
                self.assertFalse(report["passed"])
                self.assertEqual(report["probes"][0]["reason"], "invalid_native_probe_result")

    def test_missing_interpreter_produces_failure_report_without_a_probe(self):
        report, _ = self._probe(python_executable=str(self.root / "not-installed/bin/python"))
        self.assertFalse(report["passed"])
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["probes"], [])
        self.assertEqual(report["blockers"], [{"code": "interpreter_not_available"}])

    def test_unsupported_supervision_fails_before_starting_any_child(self):
        with patch.object(native, "process_support", return_value={"supported": False}), patch.object(native, "start_owned_process") as launch:
            report, _ = self._probe()
        launch.assert_not_called()
        self.assertEqual(report["blockers"], [{"code": "owned_process_supervision_unavailable"}])
        self.assertFalse(report["passed"])

    def test_new_output_and_finite_limits_are_required_before_mutation(self):
        invalid = ({"timeout_s": 0}, {"timeout_s": float("nan")}, {"timeout_s": 3601},
                   {"per_probe_timeout_s": True}, {"per_probe_timeout_s": float("inf")},
                   {"per_probe_timeout_s": 601}, {"python_executable": ""})
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                output = self.root / "must-not-exist"
                with self.assertRaises(ValueError):
                    native.probe_native_environment(output, **kwargs)
                self.assertFalse(output.exists())
        marker = self.root / "existing-marker"
        marker.write_text("preserve")
        with self.assertRaises(FileExistsError):
            native.probe_native_environment(self.root)
        self.assertEqual(marker.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()
