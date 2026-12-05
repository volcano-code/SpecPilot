"""Offline lock contracts and actual subprocess fixtures; no registry is accessed."""
from __future__ import annotations

import copy
import importlib.metadata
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

from specpilot.phase1_dependencies import (
    build_requirements, inspect_locked_environment, parse_hashed_requirements,
    resolve_dependencies, resolver_environment, validate_resolved_lock,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/phase1_compatibility_manifest.json"
PROFILE = json.loads(MANIFEST.read_text())
HASH = "a" * 64


def lock_text(packages=None):
    packages = packages or {**PROFILE["packages"], "fixture-transitive": "1.2.3"}
    return "".join(f"{name}=={version} \\\n    --hash=sha256:{HASH}\n" for name, version in sorted(packages.items()))


@unittest.skipUnless(sys.platform.startswith("linux"), "resolver supervision requires Linux")
class DependencyResolutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.counter = 0

    def tool(self, mode="success"):
        self.counter += 1
        executable = self.root / f"uv-fixture-{self.counter}"
        code = r'''
import json,os,pathlib,sys,time
MODE = __MODE__
LOCK = __LOCK__
if sys.argv[1:] == ["--version"]:
    if MODE == "bad-version": print("not uv")
    else: print("uv 0.13.9 (explicit CPU fixture)")
    raise SystemExit(0)
args=sys.argv[1:]
out=pathlib.Path(args[args.index("--output-file")+1])
(out.parent / "fixture-command.json").write_text(json.dumps(args))
(out.parent / "fixture.pid").write_text(str(os.getpid()))
(out.parent / "fixture-environment.json").write_text(json.dumps(dict(os.environ)))
if MODE == "timeout":
    time.sleep(10)
elif MODE == "log-flood":
    sys.stdout.write("x" * (3 * 1024 * 1024)); sys.stdout.flush(); time.sleep(10)
elif MODE == "failure":
    print("Cannot resolve dependencies: conflicting package requirements")
    print("URL https://username:password@pypi.org/simple?token=secret-value")
    print("Authorization: Bearer secret-token")
    out.write_text(LOCK)
    raise SystemExit(1)
elif MODE == "missing-output":
    pass
elif MODE == "bad-lock":
    out.write_text("sglang==0.5.23\n")
elif MODE == "local-version":
    out.write_text(LOCK.replace("torch==2.14.1", "torch==2.14.1+cu130"))
else:
    out.write_text(LOCK)
print("Fixture resolver completed; no network or package installation occurred")
'''.replace("__MODE__", repr(mode)).replace("__LOCK__", repr(lock_text()))
        executable.write_text("#!" + sys.executable + "\n" + code)
        executable.chmod(0o700)
        return str(executable)

    def resolve(self, mode="success", **kwargs):
        output = self.root / f"output-{self.counter + 1}"
        result = resolve_dependencies(str(MANIFEST), str(output), uv_executable=self.tool(mode),
                                      python_version="3.12", timeout_s=kwargs.get("timeout_s", 3))
        self.assertEqual(result, json.loads((output / "resolution.json").read_text()))
        self.assertFalse((output / "resolver-work").exists())
        for field in ("installed_environment_verified", "source_integrity_verified", "model_execution_verified",
                      "gpu_execution_verified", "performance_claims_allowed", "packages_installed", "model_weights_downloaded"):
            self.assertFalse(result[field], field)
        return result, output

    def test_candidate_inputs_include_all_exact_declared_pins(self):
        self.assertEqual(set(build_requirements(PROFILE).splitlines()),
                         {f"{name}=={version}" for name, version in PROFILE["packages"].items()})

    def test_hashed_uv_output_preserves_transitive_and_full_versions(self):
        text = "# generated fixture\nTorch==2.14.1+cu130 \\\n --hash=sha256:" + HASH + " \\\n --hash=sha256:" + "b" * 64 + "\n"
        parsed = parse_hashed_requirements(text)
        self.assertEqual(parsed[0]["name"], "torch")
        self.assertEqual(parsed[0]["version"], "2.14.1+cu130")
        self.assertEqual(len(parsed[0]["distribution_sha256"]), 2)

    def test_lock_parser_rejects_unbounded_or_ambiguous_requirements(self):
        bad = ["", "sglang==0.5.23", "-r other.txt", "--index-url https://evil.invalid",
               f"pkg @ https://example.com/pkg.whl --hash=sha256:{HASH}",
               f"pkg>=1 --hash=sha256:{HASH}", f"pkg[extra]==1 --hash=sha256:{HASH}",
               f"pkg==1;python_version>='3' --hash=sha256:{HASH}",
               "pkg==1 --hash=md5:" + "a" * 32,
               "pkg==1 --hash=sha256:xyz", "pkg==1 \\",
               f"pkg==1 --hash=sha256:{HASH}\npkg==1 --hash=sha256:{HASH}",
               f"Foo_Bar==1 --hash=sha256:{HASH}\nfoo-bar==2 --hash=sha256:{HASH}"]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_hashed_requirements(text)

    def test_saved_lock_parser_never_claims_resolver_executed(self):
        result = validate_resolved_lock(PROFILE, lock_text())
        self.assertEqual(result["package_count"], len(PROFILE["packages"]) + 1)
        self.assertFalse(result["resolver_execution_verified"])
        self.assertFalse(result["dependency_lock_verified"])

    def test_successful_owned_fixture_requires_real_process_and_valid_hash_lock(self):
        result, output = self.resolve()
        self.assertTrue(result["passed"])
        self.assertTrue(result["resolution_verified"])
        self.assertTrue(result["dependency_lock_verified"])
        self.assertEqual(result["status"], "resolved")
        self.assertTrue((output / "requirements.lock").is_file())
        self.assertFalse((output / "requirements.candidate.txt").exists())
        self.assertIn("fixture-transitive", {item["name"] for item in result["lock"]["packages"]})
        args = json.loads((output / "fixture-command.json").read_text())
        self.assertNotIn("install", args)
        self.assertIn("--no-config", args)
        self.assertEqual(args[args.index("--only-binary") + 1], ":all:")
        self.assertEqual(args[args.index("--default-index") + 1], "https://pypi.org/simple")
        self.assertEqual(args[args.index("--python-platform") + 1], "x86_64-manylinux_2_34")
        self.assertEqual(result["target"]["platform"], "x86_64-manylinux_2_34")
        self.assertEqual(result["target"]["glibc_min"], [2, 34])

    def test_local_version_drift_is_visible_and_never_rewrites_profile(self):
        before = MANIFEST.read_bytes()
        result, output = self.resolve("local-version")
        self.assertTrue(result["resolution_verified"])
        self.assertFalse(result["exact_profile_versions_match"])
        self.assertFalse(result["passed"])
        self.assertFalse((output / "requirements.lock").exists())
        self.assertTrue((output / "requirements.candidate.txt").exists())
        self.assertEqual(result["lock"]["profile_version_mismatches"],
                         [{"name": "torch", "expected": "2.14.1", "observed": "2.14.1+cu130"}])
        self.assertEqual(before, MANIFEST.read_bytes())

    def test_failed_resolver_retains_diagnostics_but_no_verified_lock(self):
        result, output = self.resolve("failure")
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(result["resolution_verified"])
        self.assertFalse((output / "requirements.lock").exists())
        log = (output / "resolver.log").read_text()
        self.assertIn("conflicting package requirements", log)
        self.assertNotIn("username", log)
        self.assertNotIn("password@", log)
        self.assertNotIn("secret-value", log)
        self.assertNotIn("secret-token", log)

    def test_exit_zero_without_valid_output_cannot_pass(self):
        for mode in ("missing-output", "bad-lock", "bad-version"):
            with self.subTest(mode=mode):
                result, output = self.resolve(mode)
                self.assertFalse(result["passed"])
                self.assertFalse(result["resolution_verified"])
                self.assertFalse((output / "requirements.lock").exists())

    def test_total_deadline_stops_child_and_retains_report(self):
        started = time.monotonic()
        result, _ = self.resolve("timeout", timeout_s=0.25)
        self.assertFalse(result["passed"])
        self.assertEqual(result["blockers"][0]["code"], "resolver_timeout")
        self.assertTrue(result["resolver_shutdown"]["clean"])
        self.assertLess(time.monotonic() - started, 2)

    def test_log_flood_is_bounded_and_fails(self):
        result, output = self.resolve("log-flood")
        self.assertFalse(result["passed"])
        self.assertEqual(result["blockers"][0]["code"], "resolver_log_budget_exceeded")
        self.assertLessEqual((output / "resolver.log").stat().st_size, 2 * 1024 * 1024)

    def test_inherited_indexes_proxies_and_credentials_are_not_forwarded(self):
        with patch.dict(os.environ, {"UV_INDEX": "https://secret@bad.invalid", "PIP_INDEX_URL": "secret",
                                     "HTTPS_PROXY": "secret", "GITHUB_TOKEN": "secret", "PYTHONPATH": "secret"}):
            result, output = self.resolve()
        environment = json.loads((output / "fixture-environment.json").read_text())
        for name in ("UV_INDEX", "PIP_INDEX_URL", "HTTPS_PROXY", "GITHUB_TOKEN", "PYTHONPATH", "HOME"):
            self.assertNotIn(name, environment)
        self.assertNotIn("secret", json.dumps(result))
        self.assertIn("UV_CREDENTIALS_DIR", environment)

    def test_resolver_uses_private_empty_netrc_without_home_override(self):
        work = self.root / "isolated-work"
        work.mkdir()
        inherited = self.root / "user.netrc"
        inherited.write_text("machine pypi.org login private password secret")
        with patch.dict(os.environ, {"NETRC": str(inherited)}):
            environment = resolver_environment(work)
        selected = Path(environment["NETRC"])
        self.assertEqual(selected, work / "empty.netrc")
        self.assertEqual(selected.read_bytes(), b"")
        self.assertEqual(selected.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("HOME", environment)
        self.assertIn("private password secret", inherited.read_text())

    def test_missing_uv_is_blocked_and_durable(self):
        output = self.root / "missing"
        report = resolve_dependencies(str(MANIFEST), str(output), uv_executable="/not/a/real/uv")
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["blockers"], [{"code": "uv_not_available"}])
        self.assertFalse(report["passed"])
        self.assertEqual(report, json.loads((output / "resolution.json").read_text()))

    def test_existing_output_is_not_overwritten(self):
        output = self.root / "existing"
        output.mkdir()
        with self.assertRaises(FileExistsError):
            resolve_dependencies(str(MANIFEST), str(output))

    def test_nonfinite_deadline_or_unsupported_python_rejected_before_output(self):
        for timeout in (float("nan"), float("inf"), -1, 0, True, 1801):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                resolve_dependencies(str(MANIFEST), str(self.root / "unused"), timeout_s=timeout)
        for version in ("3", "latest", "3.13", "3.10", "3.12;echo"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                resolve_dependencies(str(MANIFEST), str(self.root / "unused"), python_version=version)
        self.assertFalse((self.root / "unused").exists())

    def inspect_fixture(self, output, versions=None, *, libc=("glibc", "2.39")):
        mapping = {**PROFILE["packages"], "fixture-transitive": "1.2.3"} if versions is None else versions
        def installed(name):
            if name not in mapping:
                raise importlib.metadata.PackageNotFoundError(name)
            return mapping[name]
        with patch("specpilot.phase1_dependencies.importlib.metadata.version", side_effect=installed), \
             patch("specpilot.phase1_dependencies.sys.version_info", (3, 12, 15)), \
             patch("specpilot.phase1_dependencies.platform.machine", return_value="x86_64"), \
             patch("specpilot.phase1_dependencies.platform.libc_ver", return_value=libc):
            return inspect_locked_environment(str(output / "requirements.lock"), str(output / "resolution.json"), str(MANIFEST))

    def test_installed_lock_checks_every_transitive_without_importing_it(self):
        _, output = self.resolve()
        report = self.inspect_fixture(output)
        self.assertTrue(report["passed"], report)
        self.assertTrue(report["lock_consistency_verified"])
        self.assertTrue(report["installed_environment_verified"])
        self.assertEqual(len(report["packages"]), 8)
        self.assertFalse(report["resolver_evidence_authenticated"])
        self.assertFalse(report["resolution_verified"])
        self.assertFalse(report["dependency_lock_verified"])

    def test_missing_or_drifted_transitive_blocks_environment(self):
        _, output = self.resolve()
        for versions in (PROFILE["packages"], {**PROFILE["packages"], "fixture-transitive": "9.9"}):
            with self.subTest(versions=versions):
                report = self.inspect_fixture(output, versions)
                self.assertTrue(report["lock_consistency_verified"])
                self.assertFalse(report["installed_environment_verified"])
                self.assertFalse(report["passed"])

    def test_tampered_resolution_status_policy_or_hash_is_rejected(self):
        _, output = self.resolve()
        path = output / "resolution.json"
        original = json.loads(path.read_text())
        mutations = [lambda d: d.update(status="blocked"), lambda d: d.update(manifest_sha256="f" * 64),
                     lambda d: d["artifacts"]["lock"].update(sha256="b" * 64),
                     lambda d: d["command"].append("--no-deps"),
                     lambda d: d["command"].__setitem__(d["command"].index("--default-index") + 1, "https://evil.invalid"),
                     lambda d: d["lock"]["packages"].pop(),
                     lambda d: d["resolver_shutdown"].update(forced=True)]
        for mutation in mutations:
            value = copy.deepcopy(original);mutation(value);path.write_text(json.dumps(value))
            with self.subTest(mutation=mutation):
                report = self.inspect_fixture(output)
                self.assertFalse(report["lock_consistency_verified"])
                self.assertFalse(report["passed"])
        path.write_text(json.dumps(original))

    def test_wrong_python_platform_blocks_installed_inspection(self):
        _, output = self.resolve()
        with patch("specpilot.phase1_dependencies.sys.version_info", (3, 11, 12)), \
             patch("specpilot.phase1_dependencies.platform.machine", return_value="aarch64"):
            result = inspect_locked_environment(str(output / "requirements.lock"), str(output / "resolution.json"), str(MANIFEST))
        self.assertFalse(result["passed"])
        self.assertTrue(result["lock_consistency_verified"])
        self.assertFalse(result["installed_environment_verified"])

    def test_glibc_floor_is_checked_on_the_current_host(self):
        _, output = self.resolve()
        for libc in (("glibc", "2.28"), ("glibc", "2.33"), ("glibc", ""),
                     ("glibc", "2.34-unknown"), ("musl", "1.2.5")):
            with self.subTest(libc=libc):
                report = self.inspect_fixture(output, libc=libc)
                self.assertTrue(report["lock_consistency_verified"])
                self.assertFalse(report["installed_environment_verified"])
                self.assertFalse(report["passed"])
                check = next(item for item in report["checks"] if item["name"] == "current_glibc")
                self.assertFalse(check["passed"])
                self.assertEqual(check["expected"], {"name": "glibc", "minimum": [2, 34]})
        for libc in (("glibc", "2.34"), ("glibc", "2.34.0"), ("glibc", "2.39"), ("glibc", "2.100")):
            with self.subTest(libc=libc):
                self.assertTrue(self.inspect_fixture(output, libc=libc)["passed"])

    def test_resolution_evidence_must_bind_the_exact_manylinux_floor(self):
        _, output = self.resolve()
        path = output / "resolution.json"
        original = json.loads(path.read_text())
        mutations = [lambda d: d["target"].update(glibc_min=[2, 28]),
                     lambda d: d["target"].pop("glibc_min"),
                     lambda d: d["target"].update(glibc_min="2.34"),
                     lambda d: d["target"].update(platform="x86_64-unknown-linux-gnu"),
                     lambda d: d["command"].__setitem__(d["command"].index("--python-platform") + 1,
                                                        "x86_64-unknown-linux-gnu")]
        for mutation in mutations:
            record = copy.deepcopy(original);mutation(record);path.write_text(json.dumps(record))
            with self.subTest(mutation=mutation):
                report = self.inspect_fixture(output)
                self.assertFalse(report["lock_consistency_verified"])
                self.assertFalse(report["passed"])

    def test_named_pipe_evidence_is_rejected_without_waiting_for_a_writer(self):
        _, output = self.resolve()
        pipe = self.root / "evidence-pipe"
        os.mkfifo(pipe)
        started = time.monotonic()
        result = inspect_locked_environment(str(pipe), str(output / "resolution.json"), str(MANIFEST))
        self.assertFalse(result["passed"])
        self.assertEqual(result["error_type"], "ValueError")
        self.assertLess(time.monotonic() - started, 0.5)
        result = inspect_locked_environment(str(output / "requirements.lock"), str(pipe), str(MANIFEST))
        self.assertFalse(result["passed"])

    def test_malformed_nested_evidence_blocks_without_traceback(self):
        _, output = self.resolve()
        path = output / "resolution.json"
        original = json.loads(path.read_text())
        for field in ("artifacts", "target", "resolver", "resolver_shutdown", "command", "lock"):
            for value in (None, [], "wrong type"):
                record = copy.deepcopy(original);record[field] = value;path.write_text(json.dumps(record))
                with self.subTest(field=field, value=value):
                    report = self.inspect_fixture(output)
                    self.assertFalse(report["passed"])
                    self.assertFalse(report["lock_consistency_verified"])

    def test_sigterm_stops_isolated_resolver_and_retains_interrupted_evidence(self):
        executable = self.tool("timeout")
        output = self.root / "signal-output"
        driver = subprocess.Popen([sys.executable, str(ROOT / "scripts/resolve_phase1_dependencies.py"),
                                   "--manifest", str(MANIFEST), "--output-dir", str(output),
                                   "--uv", executable, "--timeout", "10"],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        pid_path = output / "fixture.pid"
        try:
            deadline = time.monotonic() + 4
            while not pid_path.exists() and driver.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(pid_path.exists(), "isolated resolver did not start")
            driver.send_signal(signal.SIGTERM)
            stdout, stderr = driver.communicate(timeout=4)
            self.assertEqual(driver.returncode, 143, stderr.decode())
            report = json.loads(stdout)
            self.assertEqual(report["status"], "interrupted")
            self.assertFalse(report["passed"])
            self.assertTrue(report["resolver_shutdown"]["clean"])
            self.assertEqual(report, json.loads((output / "resolution.json").read_text()))
            self.assertFalse(Path("/proc") .joinpath(pid_path.read_text()).exists())
        finally:
            if driver.poll() is None:
                driver.kill()
            driver.communicate(timeout=2)
            if pid_path.exists():
                pid = int(pid_path.read_text())
                try:
                    command = Path(f"/proc/{pid}/cmdline").read_bytes()
                    if executable.encode() in command:
                        os.kill(pid, signal.SIGKILL)
                except FileNotFoundError:
                    pass


if __name__ == "__main__":
    unittest.main()
