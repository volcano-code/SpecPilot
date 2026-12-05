#!/usr/bin/env python3
"""Package verified source, the current wheel and current retained evidence.

Older release archives and historical validation trees remain on disk. The
allowlist excludes local credentials, model/data caches and build products.
No remote repository or service is changed by this script.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot import __version__
from specpilot.io import read_json, write_json


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(output: Path) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError("Release archive already exists; retain it and use a new destination")
    reports = {name: read_json(ROOT / f"reports/{name}.json") for name in
               ("validation", "cli_validation", "cloud_validation", "experiment_validation", "packaging", "public_delivery_validation")}
    for name, report in reports.items():
        if report.get("specpilot_version") != __version__:
            raise ValueError(f"Refresh {name}: report version differs from the source")
    tests = reports["validation"]["tests"]
    if (not tests["passed"] or any(tests[name] for name in ("failures", "errors", "skipped"))
            or not reports["cli_validation"]["passed"] or not reports["cloud_validation"]["passed"]
            or reports["experiment_validation"]["status"] != "passed"
            or reports["public_delivery_validation"]["status"] != "passed"
            or not reports["packaging"]["passed"]):
        raise ValueError("Current software validation gates must pass before packaging")
    public_data = ROOT / "data/gsm8k-qwen3-prepared"
    public_manifest = read_json(public_data / "manifest.json")
    data_validation = read_json(ROOT / "reports/public_dataset_preparation/validation.json")
    asset_validation = read_json(ROOT / "reports/public_dataset_preparation/assets_pipeline.json")
    if (data_validation.get("status") != "passed" or data_validation.get("specpilot_version") != __version__
            or data_validation.get("distribution_version") != __version__
            or asset_validation.get("status") != "passed" or asset_validation.get("specpilot_version") != __version__
            or asset_validation.get("download", {}).get("ready") is not True
            or asset_validation.get("check", {}).get("ready") is not True
            or public_manifest.get("formal_ready") is not True or public_manifest.get("contains_fixture_data") is not False
            or data_validation.get("manifest_sha256") != digest(public_data / "manifest.json")
            or reports["public_delivery_validation"].get("dataset_manifest_sha256") != digest(public_data / "manifest.json")):
        raise ValueError("Refresh verified public data and asset preparation evidence before packaging")
    if set(public_manifest.get("files", {})) != {"train.jsonl", "val.jsonl", "test.jsonl", "excluded.jsonl"}:
        raise ValueError("Unexpected public dataset file inventory")
    data_files = [public_data / name for name in ("manifest.json", *public_manifest["files"], "LICENSE", "README.md")]
    for path in data_files:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Public dataset must include regular files and source attribution")
        if path.name in public_manifest["files"]:
            entry = public_manifest["files"][path.name]
            if digest(path) != entry["sha256"] or path.stat().st_size != entry["bytes"]:
                raise ValueError("Public dataset changed after preparation verification")
    active = {}
    for report_name, folder in (("cloud_validation", "cloud_validation_artifacts"),
                                ("experiment_validation", "experiment_validation_artifacts"),
                                ("public_delivery_validation", "public_delivery_artifacts")):
        directory = Path(reports[report_name]["artifact_directory"]).resolve()
        if not directory.is_relative_to((ROOT / "reports" / folder).resolve()) or not directory.is_dir():
            raise ValueError("Current evidence directory is outside its expected tree")
        active[folder] = directory
    roots = {".github", "specpilot", "configs", "docs", "examples", "patches", "scripts", "tests", "reports"}
    top = {"README.md", "LICENSE", "pyproject.toml", ".gitignore"}
    selected = []
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if path.is_symlink():
            if relative.parts[0] in roots:
                raise ValueError(f"Refusing a symlink in the release: {relative}")
            continue
        if not path.is_file() or "__pycache__" in relative.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        if not (relative.as_posix() in top or relative.parts[0] in roots):
            continue
        if len(relative.parts) > 2 and relative.parts[0] == "reports" and relative.parts[1] in active:
            if not path.is_relative_to(active[relative.parts[1]]):
                continue
        selected.append(path)
    # Only the inspected, licensed public prompt bundle is included. Local
    # tokenizer/model assets, source downloads and failed output trees are not.
    selected.extend(data_files)
    wheel = ROOT / "dist" / reports["packaging"]["wheel"]
    if digest(wheel) != reports["packaging"]["wheel_sha256"]:
        raise ValueError("Wheel differs from its installation verification")
    with zipfile.ZipFile(wheel) as archive:
        for path in selected:
            relative = path.relative_to(ROOT)
            if relative.parts[0] == "specpilot" and (path.suffix == ".py" or path.name == "UPSTREAM_LICENSE"):
                if archive.read(relative.as_posix()) != path.read_bytes():
                    raise ValueError(f"Rebuild the wheel: source changed after packaging verification: {relative}")
    selected.append(wheel)
    manifest = {
        "schema_version": 1, "project": "SpecPilot", "version": __version__,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "reference_sglang_version": "0.5.22",
        "release_scope": "Verified public Qwen3-tokenized prompts, pinned tokenizer asset staging, two-environment preflight, atomic Unicode-safe data preparation, CI evidence retention and release verification; real GPU inference pending",
        "tests_passed": tests["run"], "tests_failed": tests["failures"] + tests["errors"], "tests_skipped": tests["skipped"],
        "cli_checks": reports["cli_validation"]["summary"],
        "cloud_checks": {name: reports["cloud_validation"][name] for name in
                         ("command_count", "command_pass_count", "expected_nonzero_exit_count", "artifact_check_count", "artifact_check_pass_count")},
        "experiment_checks": {"status": reports["experiment_validation"]["status"],
                              "artifact_checks": reports["experiment_validation"]["artifact_checks"],
                              "fixture_jobs": reports["experiment_validation"]["lifecycle"]["planned_jobs"],
                              "actual_gpu_job_executed": False},
        "packaging_verified": True, "installed_wheel_checks": len(reports["packaging"]["checks"]),
        "gpu_model_execution_verified": False, "gpu_performance_measured": False,
        "formal_tokenized_dataset_prepared": True,
        "formal_dataset": {"path": "data/gsm8k-qwen3-prepared", "model": public_manifest["models"]["target"],
                           "manifest_sha256": digest(public_data / "manifest.json"), "counts": public_manifest["counts"],
                           "contains_fixture_data": False, "source_license": "MIT", "model_weights_included": False},
        "formal_plan_preparation": {"status": reports["public_delivery_validation"]["status"],
                                    "planned_jobs": reports["public_delivery_validation"]["planned_jobs"],
                                    "actual_host_ready": reports["public_delivery_validation"]["host_preflight"]["ready"],
                                    "gpu_job_executed": False},
        "remaining_original_llama_dataset_blocker": "Official pinned Llama tokenizer returned HTTP 401; separate Qwen3 profile is prepared",
        "cloud_instance_provisioned": False, "external_repository_published": False, "github_ci_executed": False,
        "manifest_self_hash_excluded": True,
        "files": [{"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": digest(path)}
                  for path in sorted(selected)],
    }
    write_json(ROOT / "release_manifest.json", manifest)
    selected.append(ROOT / "release_manifest.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(selected):
            archive.write(path, "SpecPilot/" + path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Release ZIP CRC verification failed")
        for item in manifest["files"]:
            payload = archive.read("SpecPilot/" + item["path"])
            if len(payload) != item["bytes"] or hashlib.sha256(payload).hexdigest() != item["sha256"]:
                raise ValueError("Release file differs from its manifest")
    return {"archive": str(output.resolve()), "files": len(selected), "bytes": output.stat().st_size,
            "sha256": digest(output), "zip_crc_verified": True, "file_hashes_verified": len(manifest["files"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT.parent / f"SpecPilot_v{__version__}.zip"))
    args = parser.parse_args()
    import json
    print(json.dumps(build(Path(args.output).expanduser().absolute()), indent=2))
