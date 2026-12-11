"""Actual offline subprocess/venv fixtures; never install engine wheels or use a registry."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from specpilot.compatibility import manifest_sha256
from specpilot.phase1_dependencies import build_requirements, build_resolver_command, validate_resolved_lock
from specpilot.phase1_install import (
    GIB, MAX_SINGLE_FILE_BYTES, install_locked_environment, storage_snapshot,
)


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/phase1_compatibility_manifest.json"
PROFILE = json.loads(MANIFEST.read_text())
PYTHON_VERSION = ".".join(map(str, sys.version_info[:2]))


@unittest.skipUnless(sys.platform.startswith("linux") and platform.machine().lower() in {"x86_64", "amd64"}
                     and PYTHON_VERSION in {"3.11", "3.12"}, "installer targets Linux x86_64 Python 3.11/3.12")
class Phase1InstallTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.counter = 0
        self.inputs = self.root / "input"
        self.inputs.mkdir()
        self.lock = self.inputs / "requirements.lock"
        self.resolution = self.inputs / "resolution.json"
        packages = {**PROFILE["packages"], "fixture-transitive": "1.2.3"}
        content = "".join(f"{name}=={version} --hash=sha256:{'a' * 64}\n"
                          for name, version in sorted(packages.items()))
        self.lock.write_text(content)
        validation = validate_resolved_lock(PROFILE, content)
        command = build_resolver_command("/fixture/uv", "/fixture/requirements.in",
                                         "/fixture/requirements.candidate.txt", PYTHON_VERSION)
        record = {
            "schema_version": 1, "operation": "phase1_dependency_resolution", "status": "resolved",
            "passed": True, "ready": True, "resolution_verified": True,
            "exact_profile_versions_match": True, "dependency_lock_verified": True,
            "resolver_exit_code": 0, "manifest_sha256": manifest_sha256(PROFILE),
            "engine_source_revision_declared": PROFILE["engine"]["revision"],
            "artifacts": {
                "lock": {"path": "requirements.lock", "sha256": hashlib.sha256(content.encode()).hexdigest(),
                         "bytes": len(content.encode())},
                "input": {"path": "requirements.in", "sha256": hashlib.sha256(build_requirements(PROFILE).encode()).hexdigest()},
            },
            "lock": validation,
            "target": {"python_version": PYTHON_VERSION, "platform": "x86_64-manylinux_2_34",
                       "glibc_min": [2, 34], "index": "https://pypi.org/simple"},
            "command": command, "resolver": {"name": "uv", "version_output": "uv 0.13.9 (offline fixture)",
                                              "executable": "/fixture/uv"},
            "resolver_shutdown": {"clean": True, "forced": False, "exit_code": 0},
        }
        self.resolution.write_text(json.dumps(record))

    def tool(self, mode="success"):
        self.counter += 1
        executable = self.root / f"uv-fixture-{self.counter}"
        code = r'''
import json,os,pathlib,re,signal,subprocess,sys,time,venv
MODE=__MODE__
args=sys.argv[1:]
root=pathlib.Path.cwd()
with (root/'fixture-commands.jsonl').open('a') as stream: stream.write(json.dumps(args)+'\n')
if args==['--version']:
 print('not uv' if MODE=='bad-version' else 'uv 0.13.9 (offline installer fixture)')
 raise SystemExit(0)
if 'venv' in args:
 destination=pathlib.Path(args[args.index('venv')+1])
 if MODE=='venv-missing': raise SystemExit(0)
 venv.EnvBuilder(with_pip=False,system_site_packages=MODE=='system-site').create(destination)
 print('Created an unseeded fixture environment')
 raise SystemExit(0)
if 'sync' in args:
 (root/'install.pid').write_text(str(os.getpid()))
 (root/'fixture-environment.json').write_text(json.dumps(dict(os.environ)))
 if MODE in ('timeout','close-pipe-timeout','orphan-timeout'):
  if MODE=='close-pipe-timeout': os.close(1); os.close(2)
  if MODE=='orphan-timeout':
   subprocess.Popen([sys.executable,'-c',
    'import os,pathlib,signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);'
    'pathlib.Path("worker.pid").write_text(str(os.getpid()));time.sleep(30)'])
  time.sleep(30)
 if MODE=='log-flood': print('x'*(3*1024*1024)); time.sleep(30)
 if MODE=='failure':
  print('A hash-locked wheel was unavailable')
  print('URL https://username:password@pypi.org/simple?token=private-value')
  print('Authorization: Bearer private-token')
  raise SystemExit(2)
 if MODE=='storage-flood': (root/'owned-data').write_bytes(b'x'*(5*1024*1024))
 if MODE=='large-file':
  with (root/'large-sparse-file').open('wb') as stream: stream.seek(512*1024*1024+1); stream.write(b'x')
 interpreter=args[args.index('--python')+1]
 site=pathlib.Path(subprocess.check_output([interpreter,'-I','-c',
                        'import sysconfig;print(sysconfig.get_path("purelib"))'],text=True).strip())
 lock=pathlib.Path(args[args.index('sync')+1]).read_text()
 packages=re.findall(r'^([a-z0-9_.-]+)==([^\s]+)',lock,re.M)
 if MODE=='missing-package': packages=packages[:-1]
 if MODE=='wrong-version': packages[0]=(packages[0][0],'0.0.0')
 if MODE=='extra-package': packages.append(('fixture-unexpected','1.0'))
 for name,version in packages:
  metadata=site/(name.replace('-','_')+'-'+version+'.dist-info')
  metadata.mkdir()
  (metadata/'METADATA').write_text('Metadata-Version: 2.1\nName: '+name+'\nVersion: '+version+'\n')
  (metadata/'INSTALLER').write_text('explicit-offline-fixture\n')
 print('Installed fixture metadata only; no actual engine packages or network')
 raise SystemExit(0)
if 'check' in args:
 if MODE=='dependency-conflict': print('Fixture dependency mismatch'); raise SystemExit(1)
 print('Fixture dependency check completed')
 raise SystemExit(0)
raise SystemExit('Unknown fixture command')
'''.replace("__MODE__", repr(mode))
        executable.write_text("#!" + sys.executable + "\n" + code)
        executable.chmod(0o700)
        return str(executable)

    def checker(self, mode="success"):
        executable = self.root / f"checker-fixture-{self.counter}-{mode}"
        code = r'''
import json,pathlib,sys
MODE=__MODE__
args=sys.argv[1:]
root=pathlib.Path.cwd()
with (root/'fixture-checker-commands.jsonl').open('a') as stream: stream.write(json.dumps(args)+'\n')
assert args[:5]==['-I','-B','-m','pip','--isolated'], args
if args[5:]==['--version']:
 if MODE=='missing': print('No module named pip'); raise SystemExit(1)
 version='25.0.0' if MODE=='wrong-version' else '26.2.2'
 print('pip '+version+' from /explicit-offline-fixture/pip (python 3.12)')
 raise SystemExit(0)
assert args[5]=='--python' and args[-2:]==['--disable-pip-version-check','check'], args
assert args[6]==str(root/'env/bin/python'), args
if MODE=='failure': print('Fixture unmet dependency'); raise SystemExit(1)
if MODE in ('pth-drift','receipt-drift'):
 receipt_path=root/'layout.json'
 receipt=json.loads(receipt_path.read_text())
 if MODE=='pth-drift': pathlib.Path(receipt['pth']['path']).write_text('/unapproved/site\n')
 else: receipt['extra_site_packages']=['/unapproved/site']; receipt_path.write_text(json.dumps(receipt))
print('No broken requirements found. (explicit offline fixture)')
'''.replace("__MODE__", repr(mode))
        executable.write_text("#!" + sys.executable + "\n" + code)
        executable.chmod(0o700)
        return str(executable)

    def layout_program(self, mode="success"):
        return r'''
import hashlib,json,pathlib,shutil,sys,sysconfig,time
MODE=__MODE__
prefix=pathlib.Path(sys.prefix).resolve()
main=pathlib.Path(sysconfig.get_path('purelib'))
side=main.parent/'specpilot-torch-c-dlpack-site'
output=pathlib.Path(sys.argv[4])
if MODE=='timeout': time.sleep(30)
if MODE=='missing-receipt': raise SystemExit(0)
side.mkdir()
metadata=next(main.glob('fixture_transitive-*.dist-info'))
if MODE=='duplicate': shutil.copytree(metadata,side/metadata.name)
else: metadata.rename(side/metadata.name)
pth=main/'specpilot_fixture_layout.pth'
pth.write_text(str(side)+'\n')
raw=pth.read_bytes()
receipt={'schema_version':1,'operation':'phase1_known_package_layout','passed':MODE!='failure',
         'status':'fixture_isolated' if MODE!='failure' else 'blocked',
         'blockers':[] if MODE!='failure' else [{'code':'fixture_layout_failure'}],
         'prefix':str(prefix),'main_site_packages':str(main),'extra_site_packages':[str(side)],
         'lock_sha256':hashlib.sha256(pathlib.Path(sys.argv[2]).read_bytes()).hexdigest(),
         'pth':{'path':str(pth),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)},
         'fixture_only':True}
if MODE=='outside': receipt['extra_site_packages']=['/unapproved/site']
if MODE=='wrong-lock': receipt['lock_sha256']='f'*64
if MODE=='symlink':
 outside=output.parent/'unapproved-side'
 side.rename(outside)
 side.symlink_to(outside,target_is_directory=True)
output.write_text(json.dumps(receipt))
print('Explicit offline layout fixture completed; no real engine wheel was moved')
raise SystemExit(0 if receipt['passed'] else 1)
'''.replace("__MODE__", repr(mode))

    def install(self, mode="success", *, layout_mode="success", checker_mode="success", **kwargs):
        executable = self.tool(mode)
        output = self.root / f"output-{self.counter}"
        arguments = {"uv_executable": executable, "timeout_s": 8,
                     "checker_python_executable": self.checker(checker_mode),
                     "min_free_bytes": 0, "min_start_free_bytes": 0,
                     "max_storage_bytes": 128 * 1024 * 1024}
        arguments.update(kwargs)
        with patch("specpilot.phase1_install._LAYOUT", self.layout_program(layout_mode)):
            report = install_locked_environment(str(MANIFEST), str(self.lock), str(self.resolution),
                                                 str(output), **arguments)
        self.assertEqual(report, json.loads((output / "install.json").read_text()))
        for name in ("source_integrity_verified", "native_execution_verified", "model_execution_verified",
                     "gpu_execution_verified", "performance_claims_allowed", "model_weights_downloaded",
                     "installer_independently_attested", "resolver_evidence_authenticated"):
            self.assertFalse(report[name], name)
        return report, output

    def test_actual_unseeded_venv_and_metadata_check_complete_with_retained_evidence(self):
        report, output = self.install()
        self.assertTrue(report["passed"], report["blockers"])
        self.assertTrue(report["installed_environment_verified"])
        self.assertTrue(report["exact_environment_verified"])
        self.assertTrue(report["dependency_consistency_verified"])
        self.assertTrue(report["flat_dependency_consistency_verified"])
        self.assertTrue(report["layout_verified"])
        self.assertTrue(report["checker_version_verified"])
        self.assertTrue(report["environment_retained"])
        self.assertEqual(report["status"], "installed")
        self.assertEqual(report["python_executable"], str(output / "env/bin/python"))
        host = json.loads((output / "host-inspection.json").read_text())
        self.assertTrue(host["lock_consistency_verified"])
        self.assertFalse(host["installed_environment_verified"], "fixture pins should not be installed in controller")
        self.assertEqual((output / "inputs/requirements.lock").read_bytes(), self.lock.read_bytes())
        installed = json.loads((output / "installed-inspection.json").read_text())
        self.assertTrue(installed["passed"])
        self.assertEqual(Path(installed["runtime"]["prefix"]), output / "env")
        self.assertFalse(installed["runtime"]["user_site_enabled"])
        self.assertEqual(len(report["stages"]), 9)
        self.assertEqual(installed["runtime"]["approved_extra_site_packages"], report["approved_extra_site_packages"])
        self.assertNotIn("specpilot-infra", {item["name"] for item in installed["runtime"]["distributions"]})
        self.assertNotIn("pip", {item["name"] for item in installed["runtime"]["distributions"]})
        for stage in report["stages"]:
            self.assertEqual(stage["status"], "passed")
            self.assertTrue(stage["shutdown"]["clean"])
            self.assertFalse(stage["shutdown"]["forced"])
            artifact = report["artifacts"][stage["name"] + "_log"]
            self.assertEqual(hashlib.sha256((output / artifact["path"]).read_bytes()).hexdigest(), artifact["sha256"])

    def test_command_enforces_frozen_hashes_binary_target_and_private_hardlinks(self):
        report, output = self.install()
        self.assertTrue(report["passed"])
        commands = [json.loads(line) for line in (output / "fixture-commands.jsonl").read_text().splitlines()]
        sync = next(args for args in commands if "sync" in args)
        for flag in ("--require-hashes", "--only-binary", "--no-config", "--no-sources", "--strict"):
            self.assertIn(flag, sync)
        self.assertEqual(sync[sync.index("--python-platform") + 1], "x86_64-manylinux_2_34")
        self.assertEqual(sync[sync.index("--only-binary") + 1], ":all:")
        self.assertNotIn("--no-build", sync)  # uv rejects these equivalent options together.
        self.assertEqual(sync[sync.index("--default-index") + 1], "https://pypi.org/simple")
        self.assertEqual(sync[sync.index("--link-mode") + 1], "hardlink")
        self.assertEqual(sync[sync.index("--python") + 1], str(output / "env/bin/python"))
        create = next(args for args in commands if "venv" in args)
        for forbidden in ("--seed", "--clear", "--allow-existing", "--system-site-packages", "--system"):
            self.assertNotIn(forbidden, create)
            self.assertNotIn(forbidden, sync)

    def test_private_cache_netrc_and_credentials_do_not_inherit_user_state(self):
        original_netrc = self.root / "user.netrc"
        original_netrc.write_text("machine pypi.org login private password very-private")
        with patch.dict(os.environ, {"HOME": str(self.root), "NETRC": str(original_netrc),
                                     "UV_INDEX": "private", "PIP_INDEX_URL": "private",
                                     "HTTPS_PROXY": "private", "GITHUB_TOKEN": "private",
                                     "PYTHONPATH": "private", "UV_VENV_SEED": "true"}):
            report, output = self.install()
        self.assertTrue(report["passed"])
        environment = json.loads((output / "fixture-environment.json").read_text())
        for key in ("HOME", "UV_INDEX", "PIP_INDEX_URL", "HTTPS_PROXY", "GITHUB_TOKEN", "PYTHONPATH", "UV_VENV_SEED"):
            self.assertNotIn(key, environment)
        self.assertEqual(environment["UV_CACHE_DIR"], str(output / "cache"))
        self.assertEqual(environment["TMPDIR"], str(output / "tmp"))
        self.assertEqual(environment["NETRC"], str(output / "empty.netrc"))
        self.assertEqual((output / "empty.netrc").read_bytes(), b"")
        self.assertEqual((output / "empty.netrc").stat().st_mode & 0o777, 0o600)
        self.assertIn("very-private", original_netrc.read_text())

    def test_tampered_resolution_blocks_before_uv_or_environment_creation(self):
        record = json.loads(self.resolution.read_text())
        record["artifacts"]["lock"]["sha256"] = "b" * 64
        self.resolution.write_text(json.dumps(record))
        report, output = self.install()
        self.assertFalse(report["passed"])
        self.assertFalse(report["lock_consistency_verified"])
        self.assertEqual(report["blockers"][0]["code"], "lock_or_host_preflight_failed")
        self.assertFalse((output / "fixture-commands.jsonl").exists())
        self.assertFalse((output / "env").exists())

    def test_different_locked_python_blocks_before_installation(self):
        other = "3.11" if PYTHON_VERSION == "3.12" else "3.12"
        record = json.loads(self.resolution.read_text())
        record["target"]["python_version"] = other
        index = record["command"].index("--python-version") + 1
        record["command"][index] = other
        self.resolution.write_text(json.dumps(record))
        report, output = self.install()
        self.assertFalse(report["passed"])
        self.assertTrue(report["lock_consistency_verified"])
        self.assertFalse(report["host_compatible"])
        self.assertFalse((output / "env").exists())

    def test_real_nonzero_installer_exit_preserves_sanitized_logs(self):
        report, output = self.install("failure")
        self.assertFalse(report["passed"])
        self.assertTrue(report["environment_retained"])
        self.assertFalse(report["installation_completed"])
        self.assertEqual(report["blockers"][0]["stage"], "install-locked-wheels")
        self.assertEqual(report["blockers"][0]["exit_code"], 2)
        log = (output / "logs/install-locked-wheels.log").read_text()
        self.assertIn("hash-locked wheel was unavailable", log)
        for secret in ("username", "password@", "private-value", "private-token"):
            self.assertNotIn(secret, log)

    def test_dependency_conflict_blocks_even_when_sync_exits_successfully(self):
        report, _ = self.install("dependency-conflict")
        self.assertFalse(report["passed"])
        self.assertTrue(report["installation_completed"])
        self.assertFalse(report["dependency_consistency_verified"])
        self.assertEqual(report["blockers"][0]["stage"], "flat-dependency-check")

    def test_checker_is_pinned_before_creating_or_installing_engine_environment(self):
        for mode in ("missing", "wrong-version"):
            with self.subTest(mode=mode):
                report, output = self.install(checker_mode=mode)
                self.assertFalse(report["passed"])
                self.assertFalse(report["checker_version_verified"])
                self.assertFalse(report["dependency_consistency_verified"])
                self.assertFalse((output / "env").exists())
                self.assertFalse((output / "fixture-commands.jsonl").exists())
        report, _ = self.install(checker_python_executable="/not/a/checker-python")
        self.assertEqual(report["blockers"], [{"code": "checker_python_not_available"}])

    def test_external_checker_targets_retained_engine_and_never_seeds_pip(self):
        report, output = self.install()
        self.assertTrue(report["passed"])
        commands = [json.loads(line) for line in (output / "fixture-checker-commands.jsonl").read_text().splitlines()]
        self.assertEqual(commands[0], ["-I", "-B", "-m", "pip", "--isolated", "--version"])
        self.assertEqual(commands[1], ["-I", "-B", "-m", "pip", "--isolated", "--python",
                                      str(output / "env/bin/python"), "--disable-pip-version-check", "check"])
        self.assertTrue((output / "layout.json").is_file())
        installed = json.loads((output / "installed-inspection.json").read_text())
        found = [item for item in installed["runtime"]["distributions"] if item["name"] == "fixture-transitive"]
        self.assertEqual(found, [{"name": "fixture-transitive", "version": "1.2.3"}])

    def test_final_pip_check_failure_cannot_reuse_the_flat_uv_success(self):
        report, _ = self.install(checker_mode="failure")
        self.assertTrue(report["flat_dependency_consistency_verified"])
        self.assertTrue(report["layout_verified"])
        self.assertFalse(report["dependency_consistency_verified"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["blockers"][0]["stage"], "final-dependency-check")

    def test_layout_failure_or_invalid_approval_never_reaches_final_dependency_gate(self):
        for mode in ("failure", "outside", "wrong-lock", "symlink", "missing-receipt"):
            with self.subTest(mode=mode):
                report, output = self.install(layout_mode=mode)
                self.assertFalse(report["passed"])
                self.assertFalse(report["layout_verified"])
                self.assertFalse(report["dependency_consistency_verified"])
                self.assertNotIn("final-dependency-check", [stage["name"] for stage in report["stages"]])
                if mode != "missing-receipt":
                    self.assertIn("layout", report["artifacts"])

    def test_receipt_and_pth_drift_after_layout_blocks_final_exact_inspection(self):
        for mode in ("pth-drift", "receipt-drift"):
            with self.subTest(mode=mode):
                report, _ = self.install(checker_mode=mode)
                self.assertFalse(report["passed"])
                self.assertFalse(report["exact_environment_verified"])
                self.assertEqual(report["blockers"][0]["stage"], "installed-inspection")

    def test_duplicate_distribution_between_approved_sites_is_rejected(self):
        report, _ = self.install(layout_mode="duplicate")
        self.assertTrue(report["dependency_consistency_verified"])
        self.assertFalse(report["exact_environment_verified"])
        self.assertFalse(report["passed"])

    def test_layout_subprocess_has_an_independent_owned_time_limit(self):
        with patch("specpilot.phase1_install.LAYOUT_TIMEOUT_S", 0.15):
            report, _ = self.install(layout_mode="timeout")
        self.assertFalse(report["passed"])
        self.assertFalse(report["dependency_consistency_verified"])
        self.assertEqual(report["blockers"][0]["stage"], "isolate-package-layout")
        self.assertEqual(report["blockers"][0]["code"], "install_timeout")
        self.assertTrue(report["stages"][-1]["shutdown"]["clean"])

    def test_missing_changed_or_extra_distributions_cannot_pass(self):
        for mode in ("missing-package", "wrong-version", "extra-package"):
            with self.subTest(mode=mode):
                report, _ = self.install(mode)
                self.assertFalse(report["passed"])
                self.assertFalse(report["exact_environment_verified"])
                self.assertEqual(report["blockers"][0]["code"], "installed_lock_or_isolation_check_failed")

    def test_zero_exit_with_invalid_venv_or_tool_identity_cannot_pass(self):
        for mode in ("venv-missing", "system-site", "bad-version"):
            with self.subTest(mode=mode):
                report, _ = self.install(mode)
                self.assertFalse(report["passed"])
                self.assertFalse(report["installation_completed"])

    def test_existing_output_and_venv_are_never_reused(self):
        output = self.root / "existing"
        (output / "env").mkdir(parents=True)
        sentinel = output / "env/user-content"
        sentinel.write_text("retain this")
        with self.assertRaises(FileExistsError):
            install_locked_environment(str(MANIFEST), str(self.lock), str(self.resolution), str(output))
        self.assertEqual(sentinel.read_text(), "retain this")
        self.assertFalse((output / "install.json").exists())

    def test_missing_executable_leaves_durable_blocked_report(self):
        report, output = self.install(uv_executable="/not/an/executable")
        self.assertFalse(report["passed"])
        self.assertEqual(report["blockers"], [{"code": "uv_not_available"}])
        self.assertFalse((output / "env").exists())

    def test_initial_free_gate_stops_before_any_subprocess(self):
        report, output = self.install(min_start_free_bytes=10 ** 30)
        self.assertFalse(report["passed"])
        self.assertEqual(report["blockers"][0]["code"], "install_initial_free_space_insufficient")
        self.assertEqual(report["stages"], [])
        self.assertFalse((output / "env").exists())

    def test_runtime_free_floor_is_independent_of_owned_storage(self):
        original = storage_snapshot

        def space_drops(root, budget):
            result = original(root, budget)
            if (root / "install.pid").exists():
                result["free_bytes"] = 0
            return result

        with patch("specpilot.phase1_install.storage_snapshot", side_effect=space_drops):
            report, _ = self.install("timeout", min_free_bytes=1, min_start_free_bytes=1)
        self.assertFalse(report["passed"])
        self.assertEqual(report["blockers"][0]["code"], "install_free_space_floor_reached")
        self.assertTrue(report["stages"][-1]["shutdown"]["clean"])

    def test_owned_storage_budget_checks_after_fast_child_exit(self):
        report, _ = self.install("storage-flood", max_storage_bytes=2 * 1024 * 1024)
        self.assertFalse(report["passed"])
        self.assertEqual(report["blockers"][0]["code"], "install_storage_budget_exceeded")

    def test_hardlinked_cache_and_environment_bytes_count_once(self):
        output = self.root / "hardlinks"
        output.mkdir()
        data = output / "cache-entry"
        data.write_bytes(b"x" * 1024 * 1024)
        before = storage_snapshot(output, GIB)
        for index in range(8):
            os.link(data, output / f"linked-{index}")
        outside = self.root / "outside"
        outside.write_bytes(b"x" * 2 * 1024 * 1024)
        (output / "outside-link").symlink_to(outside)
        after = storage_snapshot(output, GIB)
        self.assertTrue(after["complete"])
        self.assertLessEqual(after["allocated_bytes"] - before["allocated_bytes"], 16 * 1024)
        self.assertLess(after["allocated_bytes"], 2 * 1024 * 1024)

    def test_large_wheel_file_is_not_cut_off_by_old_resolver_limit(self):
        report, output = self.install("large-file")
        self.assertTrue(report["passed"], report["blockers"])
        self.assertGreater((output / "large-sparse-file").stat().st_size, 512 * 1024 * 1024)
        self.assertGreaterEqual(MAX_SINGLE_FILE_BYTES, 2 * GIB)

    def test_total_deadline_monitors_children_even_after_stdout_closed(self):
        for mode in ("timeout", "close-pipe-timeout"):
            with self.subTest(mode=mode):
                started = time.monotonic()
                report, output = self.install(mode, timeout_s=1.5)
                self.assertFalse(report["passed"])
                self.assertEqual(report["blockers"][0]["code"], "install_timeout")
                self.assertTrue(report["stages"][-1]["shutdown"]["clean"])
                self.assertFalse(Path("/proc").joinpath((output / "install.pid").read_text()).exists())
                self.assertLess(time.monotonic() - started, 4)

    def test_log_flood_cannot_exhaust_memory_or_artifact_size(self):
        report, output = self.install("log-flood")
        self.assertFalse(report["passed"])
        self.assertEqual(report["blockers"][0]["code"], "install_log_budget_exceeded")
        self.assertLessEqual((output / "logs/install-locked-wheels.log").stat().st_size, 2 * 1024 * 1024)

    def test_sigterm_stops_owned_session_and_retains_interrupted_report(self):
        output = self.root / "signal-output"
        executable = self.tool("orphan-timeout")
        checker = self.checker()
        driver = subprocess.Popen([
            sys.executable, str(ROOT / "scripts/install_phase1_environment.py"),
            "--manifest", str(MANIFEST), "--lock", str(self.lock), "--resolution", str(self.resolution),
            "--output-dir", str(output), "--uv", executable, "--checker-python", checker, "--timeout", "15",
            "--min-free-gib", "0", "--min-start-free-gib", "0", "--max-storage-gib", "0.125",
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        worker_file = output / "worker.pid"
        try:
            deadline = time.monotonic() + 5
            while not worker_file.exists() and driver.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(worker_file.exists(), "fixture worker did not start")
            checkpoint = json.loads((output / "install.json").read_text())
            self.assertEqual(checkpoint["status"], "running")
            driver.send_signal(signal.SIGTERM)
            stdout, stderr = driver.communicate(timeout=5)
            self.assertEqual(driver.returncode, 143, stderr.decode())
            report = json.loads(stdout)
            self.assertEqual(report["status"], "interrupted")
            self.assertFalse(report["passed"])
            self.assertTrue(report["stages"][-1]["shutdown"]["clean"])
            self.assertEqual(report, json.loads((output / "install.json").read_text()))
            leader = int((output / "install.pid").read_text())
            self.assertFalse(Path(f"/proc/{leader}").exists())
            worker = Path("/proc") / worker_file.read_text() / "stat"
            if worker.exists():
                self.assertIn(worker.read_text().rsplit(")", 1)[1].split()[0], {"Z", "X", "x"})
        finally:
            if driver.poll() is None:
                driver.kill()
            driver.communicate(timeout=2)
            for pid_file in (worker_file, output / "install.pid"):
                if pid_file.exists():
                    pid = int(pid_file.read_text())
                    try:
                        # Only the owned test session, never an arbitrary reused PID.
                        if os.getsid(pid) == int((output / "install.pid").read_text()):
                            os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_invalid_limits_fail_before_creating_output(self):
        for values in ({"timeout_s": float("nan")}, {"timeout_s": 0},
                       {"min_free_bytes": -1}, {"max_storage_bytes": 0},
                       {"min_free_bytes": True}, {"min_start_free_bytes": 1, "min_free_bytes": 2}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                install_locked_environment(str(MANIFEST), str(self.lock), str(self.resolution),
                                             str(self.root / "invalid"), **values)
        self.assertFalse((self.root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
