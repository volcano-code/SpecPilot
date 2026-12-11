#!/usr/bin/env python3
"""Build and install the real wheel, then run it outside the source/site trees."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from specpilot import __version__
from specpilot.io import write_json


def main() -> int:
    report = {"schema_version": 1, "specpilot_version": __version__,
              "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
              "checks": [], "passed": False, "gpu_executed": False,
              "network_dependencies_installed": False}
    try:
        build = subprocess.run([sys.executable, "-m", "pip", "wheel", str(ROOT),
                                "--no-deps", "--no-build-isolation", "--no-index",
                                "--wheel-dir", str(ROOT / "dist")],
                               capture_output=True, text=True, timeout=60, check=False)
        report["build_exit_code"] = build.returncode
        if build.returncode:
            raise RuntimeError("Offline wheel build failed: " + build.stderr[-1000:])
        wheel = ROOT / "dist" / f"specpilot_infra-{__version__}-py3-none-any.whl"
        report.update(wheel=wheel.name, wheel_bytes=wheel.stat().st_size,
                      wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest())
        with zipfile.ZipFile(wheel) as archive:
            paths = sorted(p for p in (ROOT / "specpilot").rglob("*")
                           if p.is_file() and (p.suffix == ".py" or p.name == "UPSTREAM_LICENSE"))
            for path in paths:
                name = path.relative_to(ROOT).as_posix()
                if archive.read(name) != path.read_bytes():
                    raise RuntimeError(f"Wheel source differs: {name}")
            report["wheel_matches_source_files"] = len(paths)
            report["upstream_license_included"] = (
                archive.read("specpilot/integrations/UPSTREAM_LICENSE")
                == (ROOT / "patches/UPSTREAM_LICENSE").read_bytes())
        with tempfile.TemporaryDirectory(prefix="specpilot-wheel-") as scratch:
            install_dir = Path(scratch) / "installed"
            installed = subprocess.run([sys.executable, "-m", "pip", "install", str(wheel),
                                        "--no-deps", "--no-index", "--no-compile", "--target", str(install_dir)],
                                       capture_output=True, text=True, timeout=60, check=False)
            report["install_exit_code"] = installed.returncode
            if installed.returncode:
                raise RuntimeError("Offline wheel installation failed: " + installed.stderr[-1000:])
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(install_dir)
            environment["PYTHONNOUSERSITE"] = "1"
            environment.pop("SPECPILOT_BRIDGE_CONFIG", None)
            command_only_model = Path(scratch) / "argv-only-model"
            command_only_model.mkdir()
            fixture_source = Path(scratch) / "source-fixture"
            fixture_source.mkdir()
            fixture_bytes = b"VALUE = 1\n"
            (fixture_source / "fixture.py").write_bytes(fixture_bytes)
            profile = json.loads((ROOT / "configs/phase1_compatibility_manifest.json").read_text())
            fixture_inventory = Path(scratch) / "inventory.json"
            fixture_inventory.write_text(json.dumps({
                "schema_version": 1, "kind": "engine", "repo": profile["engine"]["repo"],
                "revision": profile["engine"]["revision"], "origin": "engine_github_git_tree",
                "scope": "python_source_files", "source_prefix": "python/sglang/", "complete": True,
                "files": [{"path": "fixture.py", "size": len(fixture_bytes), "digest": {
                    "algorithm": "git_blob_sha1", "value": hashlib.sha1(
                        b"blob " + str(len(fixture_bytes)).encode() + b"\0" + fixture_bytes).hexdigest()}}],
            }))
            commands = [
                ["-m", "specpilot", "--version"],
                ["-m", "specpilot", "compatibility", "validate", "--manifest",
                 str(ROOT / "configs/phase1_compatibility_manifest.json")],
                ["-m", "specpilot", "compatibility", "validate", "--manifest",
                 str(ROOT / "configs/phase1_mtp_manifest.json")],
                ["-m", "specpilot", "phase1", "command", "--manifest",
                 str(ROOT / "configs/phase1_compatibility_manifest.json"),
                 "--model-path", str(command_only_model)],
                ["-m", "specpilot", "phase1", "verify", "--manifest",
                 str(ROOT / "configs/phase1_compatibility_manifest.json"), "--kind", "engine",
                 "--inventory", str(fixture_inventory), "--root", str(fixture_source)],
                ["-m", "specpilot", "phase1", "install", "--help"],
                ["-m", "specpilot", "phase1", "audit-install", "--help"],
                ["-m", "specpilot", "phase1", "native-probe", "--help"],
                ["-m", "specpilot", "observe", "replay", "--help"],
                ["-m", "specpilot", "service", "serve", "--help"],
                ["-m", "specpilot", "service", "managed", "--help"],
                ["-m", "specpilot", "service", "bundle", "--help"],
                ["-m", "specpilot", "service", "release", "prepare", "--help"],
                ["-m", "specpilot", "service", "release", "validate", "--help"],
                ["-m", "specpilot", "service", "release", "report", "--help"],
                ["-m", "specpilot", "service", "keygen", "--help"],
                ["-m", "specpilot", "service", "validate", "--config",
                 str(ROOT / "configs/service_local.json")],
                ["-m", "specpilot", "application", "run", "--help"],
                ["-m", "specpilot", "application", "dataset", "prepare", "--help"],
                ["-m", "specpilot", "application", "dataset", "validate", "--help"],
                ["-m", "specpilot", "application", "outputs", "collect", "--help"],
                ["-m", "specpilot", "application", "outputs", "report", "--help"],
                ["-m", "specpilot", "application", "quality", "report", "--help"],
                ["-m", "specpilot", "application", "prepare", "--tasks",
                 str(ROOT / "examples/application_tasks.json"), "--output", str(Path(scratch) / "application-plan.json")],
                ["-m", "specpilot", "application", "validate", "--plan", str(Path(scratch) / "application-plan.json")],
                ["-m", "specpilot", "application", "experiment", "run", "--help"],
                ["-m", "specpilot", "application", "experiment", "report", "--help"],
                ["-m", "specpilot", "application", "experiment", "validate", "--plan",
                 str(Path(scratch) / "application-plan.json"), "--protocol",
                 str(ROOT / "examples/application_comparison.json")],
                ["-m", "specpilot", "memory", "--batch", "1", "--input-tokens", "512", "--output-tokens", "128"],
                ["-m", "specpilot", "engine", "command", "--config", str(ROOT / "configs/engine_5090_bridge_smoke.json"),
                 "--mode", "adaptive", "--bridge-config", str(ROOT / "configs/bridge_collect_step1.json"), "--json"],
                ["-m", "specpilot", "cloud", "prepare", "--config", str(ROOT / "configs/engine_5090_bridge_smoke.json"),
                 "--mode", "target", "--count", "2", "--output", str(Path(scratch) / "cloud-job")],
                ["-c", "import json, pathlib, specpilot; from specpilot.integrations.sglang_runtime import create_worker_bridge; "
                 "from specpilot import assets, binding, comparison, dataset, experiment; "
                 "from specpilot import phase1_assets, phase1_http, phase1_process, phase1_runtime; "
                 "from specpilot import phase1_dependencies, phase1_integrity; "
                 "from specpilot import phase1_install, phase1_wheels, phase1_native, phase1_layout; "
                 "from specpilot import observability; "
                 "from specpilot import admission, service, service_backend, service_access; "
                 "from specpilot import service_managed, service_metrics, service_logs; "
                 "from specpilot import service_stack, service_monitoring, service_soak; "
                 "from specpilot import application, application_client, application_workload; "
                 "from specpilot import application_dataset, application_sources, application_tokenizer; "
                 "from specpilot import application_outputs, application_quality; "
                 "from specpilot import application_comparison, application_experiment, service_release; "
                 "from specpilot.integrations.sglang_patch import PATCH_ID; "
                 "print(json.dumps({'version':specpilot.__version__, 'module':specpilot.__file__, "
                 "'observability_module':observability.__file__, "
                 "'service_module':service.__file__, "
                 "'service_access_module':service_access.__file__, "
                 "'disabled_bridge':create_worker_bridge(None,None) is None,'patch_id':PATCH_ID, "
                 "'modules_import_without_optional_dependencies': all(callable(f) for f in "
                 "[assets.check_tokenizer_assets, binding.validate_binding, comparison.compare_runs, "
                 "dataset.check_dataset, experiment.experiment_status, experiment.preflight_experiment, "
                 "phase1_assets.check_local_model, phase1_http.stream_chat, phase1_process.stop_owned_process, "
                 "phase1_runtime.run_target_server, phase1_dependencies.inspect_locked_environment, "
                 "phase1_integrity.verify_inventory, phase1_install.install_locked_environment, "
                 "phase1_wheels.audit_installed_environment, phase1_native.probe_native_environment, "
                 "phase1_layout.isolate_known_package_conflict, observability.RequestJournal, "
                 "observability.replay_observations, admission.AdmissionGate, service.create_app, "
                 "service.validate_service_config, service_backend.relay_chat, "
                 "service_access.Authenticator, service_access.create_service_key, "
                 "service_managed.run_managed, service_metrics.ServiceMetrics, "
                 "service_logs.RotatingOperationalLog, service_stack.prepare_stack, "
                 "service_monitoring.monitoring_files, service_soak.evaluate_soak, "
                 "application.run_application, application.replay_application_run, "
                 "application_client.ApplicationClient, application_workload.evaluate_application_run, "
                 "application_outputs.collect_application_outputs, application_outputs.report_application_quality, "
                 "application_quality.score_application_quality, "
                 "application_comparison.evaluate_application_comparison, "
                 "application_experiment.run_application_experiment, application_experiment.replay_application_experiment, "
                 "service_release.prepare_service_release, service_release.validate_service_release, "
                 "service_release.run_service_release, service_release.replay_service_release])}))"],
            ]
            for command in commands:
                result = subprocess.run([sys.executable, "-S", *command], cwd=scratch, env=environment,
                                        capture_output=True, text=True, timeout=20, check=False)
                check = {"arguments": command, "exit_code": result.returncode,
                         "stdout": result.stdout, "stderr": result.stderr,
                         "site_packages_disabled": True, "outside_source_tree": True}
                report["checks"].append(check)
                if result.returncode:
                    raise RuntimeError("Installed wheel command failed")
            origin = json.loads(report["checks"][-1]["stdout"])
            if not Path(origin["module"]).is_relative_to(install_dir) or not origin["disabled_bridge"]:
                raise RuntimeError("Standalone import unexpectedly used source or enabled the bridge")
            if not Path(origin["observability_module"]).is_relative_to(install_dir):
                raise RuntimeError("Standalone observability import unexpectedly used the source tree")
            if not Path(origin["service_module"]).is_relative_to(install_dir):
                raise RuntimeError("Standalone service import unexpectedly used the source tree")
            if not Path(origin["service_access_module"]).is_relative_to(install_dir):
                raise RuntimeError("Standalone service access import unexpectedly used the source tree")
            if not origin["modules_import_without_optional_dependencies"]:
                raise RuntimeError("Standalone module exports are incomplete")
            if origin["version"] != __version__ or report["checks"][0]["stdout"].strip() != f"SpecPilot {__version__}":
                raise RuntimeError("Installed version differs from the release")
        report["passed"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    write_json(ROOT / "reports/packaging.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "checks"}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
