"""Command-line entry points. GPU libraries are imported only by explicit probes."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import sys
from typing import Sequence

from . import __version__
from .io import read_json, write_json


def _emit(value: object, output: str | None = None) -> None:
    if output is not None:
        write_json(output, value)
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def _output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", help="Also save the JSON result to this path")


def _observation_output(output: str | None, run_dir: str) -> Path | None:
    """Validate a new report destination without writing to the observation run."""
    if output is None:
        return None
    requested = Path(output).expanduser()
    destination = requested.resolve()
    source = Path(run_dir).expanduser().resolve()
    if destination.is_relative_to(source):
        raise ValueError("Observation output must be outside the input run directory")
    # exists() alone does not reject a dangling symlink. Existing hardlinks,
    # including aliases of journal.json/events.jsonl, are also always rejected.
    if requested.is_symlink() or requested.exists():
        raise FileExistsError("Observation output must be a new file")
    return destination


def _emit_observations(value: object, output: str | None, run_dir: str) -> None:
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    destination = _observation_output(output, run_dir)
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.resolve().is_relative_to(Path(run_dir).expanduser().resolve()):
            raise ValueError("Observation output must be outside the input run directory")
        # Exclusive creation also rejects a final-path symlink/hardlink created
        # after validation; the generic JSON writer intentionally allows updates.
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                             | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
    print(encoded)


def _emit_service_validation(value: object, output: str | None, config_path: str) -> None:
    """Write a new summary without replacing the config or another report."""
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    if output is not None:
        requested = Path(output).expanduser()
        destination = requested.resolve()
        source = Path(config_path).expanduser().resolve()
        if destination == source or requested.is_symlink() or requested.exists():
            raise ValueError("Service validation output must be a new file distinct from its config")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.resolve() == source:
            raise ValueError("Service validation output must not overwrite its config")
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                             | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
    print(encoded)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="specpilot",
        description="SpecPilot: reproducible speculative-decoding experiments and version-bound cost policies",
    )
    parser.add_argument("--version", action="version", version=f"SpecPilot {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    application = commands.add_parser("application", help="Prepare, run and replay coding/RAG application workloads")
    application_commands = application.add_subparsers(dest="application_command", required=True)
    application_dataset = application_commands.add_parser("dataset", help="Prepare private source-pinned chat plans with separate evaluation labels")
    application_dataset_commands = application_dataset.add_subparsers(dest="application_dataset_command", required=True)
    application_dataset_prepare = application_dataset_commands.add_parser("prepare", help="Adapt local HumanEval+/HotpotQA with a pinned local chat tokenizer")
    application_dataset_prepare.add_argument("--config", required=True, help="Private source, tokenizer, split and request recipe")
    application_dataset_prepare.add_argument("--output", required=True, help="New private bundle directory; never replaces existing data")
    application_dataset_prepare.add_argument("--allow-fixture", action="store_true", help="Explicitly allow labelled software fixtures")
    application_dataset_validate = application_dataset_commands.add_parser("validate", help="Verify private bundle integrity, splits, budgets and label mapping without loading a tokenizer")
    application_dataset_validate.add_argument("--dataset", required=True)
    application_dataset_validate.add_argument("--allow-fixture", action="store_true")
    application_outputs = application_commands.add_parser("outputs", help="Collect bounded private answers and replay their frozen input/transport bindings")
    application_outputs_commands = application_outputs.add_subparsers(dest="application_outputs_command", required=True)
    application_outputs_collect = application_outputs_commands.add_parser("collect", help="Capture model-service text into a new private dataset-bound directory")
    application_outputs_collect.add_argument("--dataset", required=True)
    application_outputs_collect.add_argument("--base-url", required=True)
    application_outputs_collect.add_argument("--credentials-file", required=True)
    application_outputs_collect.add_argument("--ca-file")
    application_outputs_collect.add_argument("--output-dir", required=True)
    application_outputs_collect.add_argument("--max-response-bytes", type=int, default=65536)
    application_outputs_collect.add_argument("--max-total-response-bytes", type=int, default=8388608)
    application_outputs_collect.add_argument("--allow-fixture", action="store_true")
    application_outputs_report = application_outputs_commands.add_parser("report", help="Recompute private capture completeness and all-offered transport outcomes")
    application_outputs_report.add_argument("--run-dir", required=True)
    application_outputs_report.add_argument("--allow-fixture", action="store_true")
    application_quality = application_commands.add_parser("quality", help="Recompute fixed answer/support scores from a verified private collection")
    application_quality_commands = application_quality.add_subparsers(dest="application_quality_command", required=True)
    application_quality_report = application_quality_commands.add_parser("report", help="Score Hotpot JSON answers over all offered requests; coding remains unscored")
    application_quality_report.add_argument("--run-dir", required=True)
    application_quality_report.add_argument("--private-output", help="Optional new private JSON score file outside the sealed collection")
    application_quality_report.add_argument("--allow-fixture", action="store_true")
    application_prepare = application_commands.add_parser("prepare", help="Build a private text-chat plan from coding tasks and a local document corpus")
    application_prepare.add_argument("--tasks", required=True, help="Private bounded task/corpus JSON")
    application_prepare.add_argument("--output", required=True, help="New private plan file; never replaces an existing file")
    application_validate = application_commands.add_parser("validate", help="Validate a private plan and print only its body-free schedule")
    application_validate.add_argument("--plan", required=True)
    application_run = application_commands.add_parser("run", help="Execute fixed arrivals against a verified HTTPS or literal-loopback HTTP service")
    application_run.add_argument("--plan", required=True)
    application_run.add_argument("--base-url", required=True)
    application_run.add_argument("--credentials-file", required=True, help="Private JSON mapping plan tenant aliases to bearer tokens")
    application_run.add_argument("--ca-file", help="Optional explicit trusted PEM CA file; verification is always enabled")
    application_run.add_argument("--output-dir", required=True, help="New body-free evidence directory")
    application_report = application_commands.add_parser("report", help="Verify retained evidence and recompute all-offered SLO accounting")
    application_report.add_argument("--run-dir", required=True)
    application_experiment = application_commands.add_parser("experiment", help="Compare predeclared deployment configurations with paired application runs")
    application_experiment_commands = application_experiment.add_subparsers(dest="application_experiment_command", required=True)
    application_experiment_validate = application_experiment_commands.add_parser("validate", help="Validate the fixed comparison protocol without contacting a service")
    application_experiment_validate.add_argument("--plan", required=True, help="Private application plan reused by both configurations")
    application_experiment_validate.add_argument("--protocol", required=True, help="Public comparison policy and numeric deployment descriptors")
    application_experiment_run = application_experiment_commands.add_parser("run", help="Run every planned pair; persistent deployments remain descriptive evidence")
    application_experiment_run.add_argument("--plan", required=True)
    application_experiment_run.add_argument("--protocol", required=True)
    application_experiment_run.add_argument("--connections-file", required=True, help="Private endpoint, CA and credential mapping; never printed or retained")
    application_experiment_run.add_argument("--output-dir", required=True, help="New body-free experiment evidence directory")
    application_experiment_report = application_experiment_commands.add_parser("report", help="Replay every planned run and recompute the frozen regression decision")
    application_experiment_report.add_argument("--run-dir", required=True)

    service = commands.add_parser("service", help="Validate or run a bounded single-process streaming gateway")
    service_commands = service.add_subparsers(dest="service_command", required=True)
    release = service_commands.add_parser("release", help="Prepare and replay a comparison-bound configuration release")
    release_commands = release.add_subparsers(dest="service_release_command", required=True)
    release_prepare = release_commands.add_parser("prepare", help="Freeze a passing comparison and observed deployment bindings; does not deploy")
    release_prepare.add_argument("--comparison-dir", required=True)
    release_prepare.add_argument("--baseline-config", required=True)
    release_prepare.add_argument("--candidate-config", required=True)
    release_prepare.add_argument("--deployments", required=True, help="Private JSON of observed comparison deployment receipts")
    release_prepare.add_argument("--source-commit", required=True)
    release_prepare.add_argument("--source-tree", required=True)
    release_prepare.add_argument("--image-id", required=True, help="Actual immutable sha256 image identity used for both comparison arms")
    release_prepare.add_argument("--limits", help="Optional bounded public execution limits JSON")
    release_prepare.add_argument("--output-dir", required=True, help="New public candidate directory")
    release_prepare.add_argument("--private-dir", required=True, help="New separate private immutable configuration binding directory")
    release_validate = release_commands.add_parser("validate", help="Recompute comparison eligibility and verify candidate identity without deploying")
    release_validate.add_argument("--release-dir", required=True)
    release_validate.add_argument("--comparison-dir", required=True)
    release_validate.add_argument("--private-dir", help="Also verify private immutable configuration bindings")
    release_report = release_commands.add_parser("report", help="Replay observed rollout, canaries and restoration from sealed evidence")
    release_report.add_argument("--run-dir", required=True)
    service_key = service_commands.add_parser("keygen", help="Create a private service key file and print its verifier")
    service_key.add_argument("--output", required=True, help="New private JSON credential file; existing files are never replaced")
    validate_service = service_commands.add_parser("validate", help="Check the gateway config without launching a service")
    validate_service.add_argument("--config", required=True)
    validate_service.add_argument("--output", help="Optional new JSON report file; existing files are never replaced")
    serve = service_commands.add_parser("serve", help="Run the loopback ASGI gateway with a new observation directory")
    serve.add_argument("--config", required=True)
    serve.add_argument("--output-dir", required=True, help="New directory for service evidence")
    serve.add_argument("--host", default="127.0.0.1", choices=("127.0.0.1",))
    serve.add_argument("--port", type=int, default=18080)
    managed = service_commands.add_parser("managed", help="Run the authenticated Linux service with private persistent state")
    managed.add_argument("--config", required=True)
    managed.add_argument("--state-dir", required=True, help="Owned private directory; each start preserves a new run")
    managed.add_argument("--host", default="127.0.0.1", choices=("127.0.0.1",))
    managed.add_argument("--port", type=int, default=18080)
    bundle = service_commands.add_parser("bundle", help="Prepare a private TLS and monitoring deployment; does not start containers")
    bundle.add_argument("--config", required=True)
    bundle.add_argument("--output-dir", required=True, help="New private deployment directory")
    bundle.add_argument("--tls-cert", required=True, help="PEM server certificate chain")
    bundle.add_argument("--tls-key", required=True, help="Matching unencrypted PEM private key")
    bundle.add_argument("--admin-key-file", required=True, help="Existing keygen JSON for a configured admin key")
    bundle.add_argument("--grafana-password-file", required=True, help="Private file containing the dashboard admin password")
    for component in ("service", "proxy", "prometheus", "grafana"):
        bundle.add_argument("--" + component + "-image", required=True, help="Immutable image digest or local image ID")
    bundle.add_argument("--https-host", default="127.0.0.1")
    bundle.add_argument("--https-port", type=int, default=18443)
    bundle.add_argument("--prometheus-port", type=int, default=19090)
    bundle.add_argument("--grafana-port", type=int, default=13000)
    bundle.add_argument("--uid", type=int, help="Nonroot container uid; defaults to the caller")
    bundle.add_argument("--gid", type=int, help="Container gid; defaults to the caller")

    compatibility = commands.add_parser(
        "compatibility", help="Validate pinned candidate profiles and inspect runtime metadata without GPU imports")
    compatibility_commands = compatibility.add_subparsers(dest="compatibility_command", required=True)
    for name, help_text in (
        ("validate", "Check configuration contracts only; does not certify runtime support"),
        ("inspect", "Compare this interpreter's installed metadata with a pinned profile; never launch a model"),
    ):
        action = compatibility_commands.add_parser(name, help=help_text)
        action.add_argument("--manifest", required=True, help="Strict schema v2 deployment profile")
        _output(action)

    doctor = commands.add_parser("doctor", help="Inspect this host without installing dependencies")
    doctor.add_argument("--workdir", default=".")
    doctor.add_argument("--skip-torch", action="store_true")
    doctor.add_argument("--require-gpu", action="store_true", help="Exit 1 unless this Python can access CUDA")
    _output(doctor)

    cloud = commands.add_parser("cloud", help="Prepare or execute a bounded job on this host's single GPU")
    cloud_commands = cloud.add_subparsers(dest="cloud_command", required=True)
    prepare = cloud_commands.add_parser("prepare", help="Snapshot portable inputs; no GPU, installation or download")
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--mode", required=True, choices=("target", "static", "adaptive"))
    prepare.add_argument("--step", type=int)
    prepare.add_argument("--bridge-config")
    prepare.add_argument("--trace", help="Optional shared greedy trace; otherwise use labelled fixture prompts")
    prepare.add_argument("--count", type=int, default=8)
    prepare.add_argument("--output", required=True, help="New portable job directory")
    preflight = cloud_commands.add_parser("preflight", help="Check prerequisites in the job's engine interpreter")
    preflight.add_argument("--job", required=True)
    _output(preflight)
    run = cloud_commands.add_parser("run", help="Preflight, launch, warm up, measure, stop and audit on this host")
    run.add_argument("--job", required=True)
    run.add_argument("--output", required=True, help="New evidence directory, including failures")
    run.add_argument("--startup-timeout", type=float, default=900)
    run.add_argument("--request-timeout", type=float, default=120)

    assets = commands.add_parser("assets", help="Check, import or fetch pinned tokenizer assets without model weights")
    asset_commands = assets.add_subparsers(dest="assets_command", required=True)
    for name, description in (("check", "Read-only verification of required local tokenizer assets"),
                              ("import", "Stage verified files from an explicitly supplied local directory"),
                              ("fetch", "Fetch pinned official tokenizer files; never accept a model license")):
        action = asset_commands.add_parser(name, help=description)
        action.add_argument("--config", required=True, help="Pinned dataset configuration")
        action.add_argument("--directory", help="Asset directory; defaults to tokenizer.path in the configuration")
        if name == "import":
            action.add_argument("--source", required=True, help="Existing local directory containing authorized assets")
        if name == "fetch":
            action.add_argument("--token-env", help="Explicit environment variable containing an authorized Hugging Face token")
            action.add_argument("--timeout", type=float, default=60)
        _output(action)

    dataset = commands.add_parser("dataset", help="Prepare immutable, group-disjoint, target-tokenized prompts")
    data_commands = dataset.add_subparsers(dest="dataset_command", required=True)
    fetch = data_commands.add_parser("fetch", help="Download and hash-check the pinned public source only")
    fetch.add_argument("--config", required=True)
    fetch.add_argument("--output", required=True)
    fetch.add_argument("--timeout", type=float, default=60)
    prepare_data = data_commands.add_parser("prepare", help="Use authorized local tokenizer assets; no model download")
    prepare_data.add_argument("--config", required=True)
    prepare_data.add_argument("--output", required=True)
    prepare_data.add_argument("--allow-fixture", action="store_true")
    check_data = data_commands.add_parser("check", help="Verify a prepared dataset and its split/group contracts")
    check_data.add_argument("--dataset", required=True)
    check_data.add_argument("--allow-fixture", action="store_true")
    _output(check_data)

    compare = commands.add_parser("compare", help="Compare planned repeated runs with paired run-level bootstrap")
    compare.add_argument("--manifest", required=True)
    compare.add_argument("--output", required=True, help="JSON or self-contained HTML")
    compare.add_argument("--baseline")
    compare.add_argument("--bootstrap-samples", type=int, default=2000)
    compare.add_argument("--confidence", type=float, default=0.95)
    compare.add_argument("--seed", type=int, default=0)

    experiment = commands.add_parser("experiment", help="Prepare, calibrate, validate, freeze and test a controlled matrix")
    exp_commands = experiment.add_subparsers(dest="experiment_command", required=True)
    prepare_exp = exp_commands.add_parser("prepare", help="Freeze all traces, versions, settings and mode order")
    prepare_exp.add_argument("--spec", required=True)
    prepare_exp.add_argument("--output", required=True)
    prepare_exp.add_argument("--allow-fixture", action="store_true")
    status_exp = exp_commands.add_parser("status", help="Verify frozen inputs and show every stage's coverage")
    status_exp.add_argument("--plan", required=True)
    _output(status_exp)
    preflight_exp = exp_commands.add_parser("preflight", help="Check both frozen engine environments before calibration; no model launch")
    preflight_exp.add_argument("--plan", required=True)
    _output(preflight_exp)
    run_exp = exp_commands.add_parser("run", help="Resume one stage; preserve every attempt and stop on host blockers")
    run_exp.add_argument("--plan", required=True)
    run_exp.add_argument("--stage", required=True, choices=("calibration", "validation", "test"))
    run_exp.add_argument("--max-jobs", type=int)
    run_exp.add_argument("--retry-failed", action="store_true")
    for name, help_text in (("fit", "Merge audited calibration and fit table/ridge before validation"),
                            ("freeze", "Select static/native from complete validation; lock before test")):
        action = exp_commands.add_parser(name, help=help_text)
        action.add_argument("--plan", required=True)
    compare_exp = exp_commands.add_parser("compare", help="Compare a planned stage, keeping missing and failed jobs visible")
    compare_exp.add_argument("--plan", required=True)
    compare_exp.add_argument("--stage", required=True, choices=("validation", "test"))
    compare_exp.add_argument("--output", required=True)
    compare_exp.add_argument("--baseline", default="target", help="Arm label, or best_static after freeze")
    compare_exp.add_argument("--bootstrap-samples", type=int, default=2000)
    compare_exp.add_argument("--seed", type=int, default=0)
    collect_exp = exp_commands.add_parser("collect", help="Retain test correctness and comparisons against three baselines")
    collect_exp.add_argument("--plan", required=True)
    collect_exp.add_argument("--output", required=True, help="New report directory")
    collect_exp.add_argument("--bootstrap-samples", type=int, default=2000)

    memory = commands.add_parser("memory", help="Estimate dense target weights and KV; retain unknown overhead")
    memory.add_argument("--batch", type=int, default=1)
    memory.add_argument("--input-tokens", type=int, default=512)
    memory.add_argument("--output-tokens", type=int, default=512)
    memory.add_argument("--target-parameters", type=int, default=8_030_261_248)
    memory.add_argument("--draft-parameters", type=int)
    memory.add_argument("--weight-dtype-bytes", type=int, default=2)
    memory.add_argument("--layers", type=int, default=32)
    memory.add_argument("--kv-heads", type=int, default=8)
    memory.add_argument("--head-dim", type=int, default=128)
    memory.add_argument("--kv-dtype-bytes", type=int, default=2)
    memory.add_argument("--draft-kv-gib", type=float)
    memory.add_argument("--cuda-graph-gib", type=float)
    memory.add_argument("--workspace-gib", type=float)
    memory.add_argument("--device-capacity-gib", type=float, default=32)
    memory.add_argument("--reserve-gib", type=float, default=2)
    _output(memory)

    engine = commands.add_parser("engine", help="Version-bound SGLang launcher and real HTTP smoke test")
    engine_commands = engine.add_subparsers(dest="engine_command", required=True)
    command = engine_commands.add_parser("command", help="Print a shell-escaped launch command; do not execute")
    command.add_argument("--config", required=True)
    command.add_argument("--mode", required=True, choices=("target", "static", "adaptive"))
    command.add_argument("--step", type=int)
    command.add_argument("--bridge-config", help="Explicit worker bridge config; requires adaptive non-overlap mode")
    command.add_argument("--json", action="store_true", help="Print argv as JSON instead of a shell command")
    launch = engine_commands.add_parser("launch", help="Start SGLang in this terminal and retain command/config/logs")
    launch.add_argument("--config", required=True)
    launch.add_argument("--mode", required=True, choices=("target", "static", "adaptive"))
    launch.add_argument("--step", type=int)
    launch.add_argument("--bridge-config", help="Enable a validated worker bridge in an explicitly patched engine")
    launch.add_argument("--output", required=True, help="New directory for launch provenance and server.log")
    probe = engine_commands.add_parser("probe", help="Check installed SGLang version/API without launching a model")
    _output(probe)
    patch = engine_commands.add_parser("patch", help="Inspect or reversibly patch the exact pinned SGLang sources")
    patch.add_argument("action", choices=("inspect", "apply", "revert"), nargs="?", default="inspect")
    patch.add_argument("--sglang-root", help="Package directory containing srt/; defaults to this interpreter's installation")
    patch.add_argument("--write", action="store_true", help="Apply/revert source files; without this flag the command is a dry run")
    _output(patch)
    smoke = engine_commands.add_parser("smoke", help="Call a running server; this consumes real inference")
    smoke.add_argument("--base-url", default="http://127.0.0.1:30000")
    smoke.add_argument("--model", required=True)
    smoke.add_argument("--timeout", type=float, default=30.0)
    _output(smoke)

    trace = commands.add_parser("trace", help="Create and validate deterministic arrival traces")
    trace_commands = trace.add_subparsers(dest="trace_command", required=True)
    for name, description in (("example", "Create explicitly labelled smoke prompts"),
                              ("build", "Import prompts from your JSONL dataset")):
        trace_create = trace_commands.add_parser(name, help=description)
        if name == "build":
            trace_create.add_argument("--prompts", required=True)
        trace_create.add_argument("--kind", choices=("steady", "step", "burst"), default="steady")
        trace_create.add_argument("--count", type=int, default=12)
        trace_create.add_argument("--rate", type=float, default=1.0, help="Nominal offered requests/second")
        trace_create.add_argument("--seed", type=int, default=0)
        trace_create.add_argument("--split", choices=("train", "val", "validation", "test", "smoke"),
                                  default="test" if name == "build" else "smoke")
        trace_create.add_argument("--max-tokens", type=int, default=128)
        trace_create.add_argument("--temperature", type=float, default=0.0)
        trace_create.add_argument("--output", required=True)
    trace_check = trace_commands.add_parser("check", help="Validate records and reject exact-prompt split leakage")
    trace_check.add_argument("paths", nargs="+")
    _output(trace_check)

    benchmark = commands.add_parser("benchmark", help="Replay planned arrivals against a real streaming HTTP endpoint")
    benchmark.add_argument("--trace", required=True)
    benchmark.add_argument("--base-url", default="http://127.0.0.1:30000")
    benchmark.add_argument("--model", required=True)
    benchmark.add_argument("--output", required=True, help="New run directory")
    benchmark.add_argument("--workers", type=int, default=8, help="Client worker limit, not a GPU batch-size setting")
    benchmark.add_argument("--timeout", type=float, default=60.0)
    benchmark.add_argument("--slo-ttft", type=float, default=1.0)
    benchmark.add_argument("--slo-gap", type=float, default=0.2)
    benchmark.add_argument("--api-key-env", default="SPECPILOT_API_KEY", help="Environment variable name; never the key itself")
    benchmark.add_argument("--label", help="Human-assigned run label, such as target-r1")
    benchmark.add_argument("--engine-config", help="Record the intended launch config; does not attest server state")

    observe = commands.add_parser("observe", help="Replay bounded client observations without changing their input files")
    observe_commands = observe.add_subparsers(dest="observe_command", required=True)
    replay = observe_commands.add_parser("replay", help="Verify a request journal and recompute client-side JSON metrics")
    replay.add_argument("--run-dir", required=True, help="Observation directory containing journal.json and events.jsonl")
    replay.add_argument("--timeout", type=float, default=60.0, help="Finite replay time budget in seconds")
    replay.add_argument("--output", help="Optional new JSON file outside the input observation directory")

    report = commands.add_parser("report", help="Recompute metrics and write a self-contained HTML report")
    report.add_argument("--run-dir", required=True)
    report.add_argument("--output", required=True)

    correctness = commands.add_parser("correctness", help="Check greedy text agreement from two recorded HTTP runs")
    correctness.add_argument("--reference", required=True)
    correctness.add_argument("--candidate", required=True)
    correctness.add_argument("--trace", required=True)
    _output(correctness)

    rounds = commands.add_parser("rounds", help="Validate observed executed-round data")
    rounds_commands = rounds.add_subparsers(dest="rounds_command", required=True)
    rounds_check = rounds_commands.add_parser("check")
    rounds_check.add_argument("--input", required=True)
    rounds_check.add_argument("--allow-fixture", action="store_true")
    _output(rounds_check)

    capture = commands.add_parser("capture", help="Audit a closed recorder run before using its observations")
    capture_commands = capture.add_subparsers(dest="capture_command", required=True)
    audit = capture_commands.add_parser("audit")
    audit.add_argument("--run-dir", required=True)
    _output(audit)
    start = capture_commands.add_parser("start", help="Arm a paused capture at its next decode boundary after warmup")
    start.add_argument("--run-dir", required=True)
    merge = capture_commands.add_parser("merge", help="Merge compatible, closed captures with cross-run leakage checks")
    merge.add_argument("--run-dirs", nargs="+", required=True)
    merge.add_argument("--output", required=True, help="New merged rounds JSONL file; provenance is saved alongside it")
    merge.add_argument("--allow-fixture", action="store_true")

    fit = commands.add_parser("fit", help="Fit lookup or ridge models to observed complete train rounds")
    fit.add_argument("method", choices=("table", "ridge"))
    fit.add_argument("--rounds", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--allow-fixture", action="store_true", help="Explicitly permit synthetic protocol-test records")

    policy = commands.add_parser("policy", help="Evaluate a saved offline policy; does not change a running engine")
    policy_commands = policy.add_subparsers(dest="policy_command", required=True)
    decide = policy_commands.add_parser("decide")
    decide.add_argument("--model", required=True)
    decide.add_argument("--state", required=True, help="JSON file with pre-round Observation fields")
    decide.add_argument("--steps", type=int, nargs="+", default=[1, 3, 5])
    decide.add_argument("--fallback-step", type=int, default=1)
    decide.add_argument("--min-support", type=int, default=3)
    decide.add_argument("--max-uncertainty", type=float, default=0.5)
    decide.add_argument("--min-dwell-rounds", type=int, default=4)
    decide.add_argument("--switch-penalty-ms", type=float, default=0.0)
    decide.add_argument("--min-relative-gain", type=float, default=0.03)
    _output(decide)
    phase1 = commands.add_parser("phase1", help="Modern SGLang v0.5.23 Target-only adapter; separate from legacy v0.5.22")
    phase1_commands = phase1.add_subparsers(dest="phase1_command", required=True)
    resolve = phase1_commands.add_parser("resolve", help="Resolve a hashed Linux wheel dependency lock; never install packages")
    resolve.add_argument("--manifest", default="configs/phase1_compatibility_manifest.json")
    resolve.add_argument("--output", required=True, help="New directory for the lock and resolver evidence")
    resolve.add_argument("--uv", default="uv", help="Existing uv executable")
    resolve.add_argument("--python-version", default="3.12")
    resolve.add_argument("--timeout", type=float, default=600)
    locked = phase1_commands.add_parser("check-lock", help="Compare all installed distribution versions with a bound dependency lock")
    locked.add_argument("--manifest", default="configs/phase1_compatibility_manifest.json")
    locked.add_argument("--lock", required=True)
    locked.add_argument("--resolution", required=True, help="Resolver evidence associated with the lock")
    _output(locked)
    install = phase1_commands.add_parser("install", help="Install the frozen wheel lock into a new bounded environment")
    install.add_argument("--manifest", default="configs/phase1_compatibility_manifest.json")
    install.add_argument("--lock", default="environment/phase1/python312/requirements.lock")
    install.add_argument("--resolution", default="environment/phase1/python312/resolution.json")
    install.add_argument("--output", required=True, help="New directory for the environment and installation evidence")
    install.add_argument("--uv", default="uv")
    install.add_argument("--python", default=sys.executable, help="Existing interpreter; never downloaded or modified")
    install.add_argument("--checker-python", default=sys.executable, help="Controller interpreter with pip 26.2.2 for final dependency checks")
    install.add_argument("--timeout", type=float, default=1800)
    install.add_argument("--min-free-gib", type=float, default=2)
    install.add_argument("--min-start-free-gib", type=float, default=10)
    install.add_argument("--max-storage-gib", type=float, default=16)
    audit = phase1_commands.add_parser("audit-install", help="Audit this interpreter's RECORD files and version-bound engine source")
    audit.add_argument("--manifest", default="configs/phase1_compatibility_manifest.json")
    audit.add_argument("--lock", default="environment/phase1/python312/requirements.lock")
    audit.add_argument("--engine-inventory", required=True)
    audit.add_argument("--timeout", type=float, default=600)
    _output(audit)
    native = phase1_commands.add_parser("native-probe", help="Run isolated CPU native checks and separate driver diagnostics")
    native.add_argument("--python", default=sys.executable, help="Previously installed engine interpreter")
    native.add_argument("--output", required=True, help="New directory for native reports, logs and private caches")
    native.add_argument("--timeout", type=float, default=600)
    native.add_argument("--per-probe-timeout", type=float, default=90)
    verify = phase1_commands.add_parser("verify", help="Read-only byte verification against a pinned source/model inventory")
    verify.add_argument("--manifest", default="configs/phase1_compatibility_manifest.json")
    verify.add_argument("--kind", required=True, choices=("engine", "model"))
    verify.add_argument("--inventory", required=True)
    verify.add_argument("--root", required=True, help="Source package directory or full model snapshot directory")
    verify.add_argument("--timeout", type=float, default=3600)
    _output(verify)
    for name, help_text in (
        ("command", "Print the pinned Target-only argv; do not execute"),
        ("preflight", "Check local asset layout and package/GPU prerequisites; does not attest weights"),
        ("run", "Run an owned streaming HTTP smoke with bounded cleanup and retained evidence"),
    ):
        action = phase1_commands.add_parser(name, help=help_text)
        action.add_argument("--manifest", default="configs/phase1_compatibility_manifest.json")
        action.add_argument("--model-path", required=True, help="Locally staged model snapshot; provenance must be checked separately")
        action.add_argument("--host", default="127.0.0.1")
        action.add_argument("--port", type=int, default=30000)
        if name == "preflight":
            action.add_argument("--skip-gpu-probe", action="store_true", help="Inspect CPU prerequisites only; result remains blocked for execution")
        if name == "run":
            action.add_argument("--output", required=True, help="New directory for logs and execution evidence")
            action.add_argument("--startup-timeout", type=float, default=900)
            action.add_argument("--request-timeout", type=float, default=60)
            action.add_argument("--shutdown-timeout", type=float, default=40)
    return parser


def _run(args: argparse.Namespace) -> int:
    if args.command == "application":
        if args.application_command == "dataset":
            from .application_dataset import prepare_application_dataset, validate_application_dataset
            if args.application_dataset_command == "prepare":
                result = prepare_application_dataset(args.config, args.output, allow_fixture=args.allow_fixture)
            else:
                result = validate_application_dataset(args.dataset, allow_fixture=args.allow_fixture)
            _emit(result)
            return 0 if result["plan_ready"] else 1
        if args.application_command in {"outputs", "quality"}:
            from .application_outputs import (collect_application_outputs,
                replay_application_outputs, report_application_quality)
            if args.application_command == "quality":
                result = report_application_quality(args.run_dir, allow_fixture=args.allow_fixture,
                                                     private_output=args.private_output)
                _emit(result)
                # A valid score report is descriptive, not an automatic quality
                # promotion. No unconfigured accuracy threshold is invented.
                return 0 if result["capture"]["run_completed"] else 1
            if args.application_outputs_command == "collect":
                import asyncio
                from .application import load_application_credentials
                result = asyncio.run(collect_application_outputs(args.dataset,
                    base_url=args.base_url, credentials=load_application_credentials(args.credentials_file),
                    output_dir=args.output_dir, ca_file=args.ca_file, allow_fixture=args.allow_fixture,
                    limits={"max_response_bytes": args.max_response_bytes,
                            "max_total_response_bytes": args.max_total_response_bytes}))
            else:
                result = replay_application_outputs(args.run_dir, allow_fixture=args.allow_fixture)
            _emit(result)
            return 0 if (result["run_completed"] and result["accounting_complete"]
                         and result["captured_complete"] == result["offered"]) else 1
        if args.application_command == "experiment":
            from .application_experiment import (load_application_protocol, load_experiment_connections,
                replay_application_experiment, run_application_experiment, validate_application_protocol)
            from .application_workload import load_application_plan, public_plan
            if args.application_experiment_command == "validate":
                schedule = public_plan(load_application_plan(args.plan))
                protocol = validate_application_protocol(load_application_protocol(args.protocol), schedule)
                _emit({"schema_version": 1, "operation": "application_experiment_validate",
                       "valid": True, "configuration_only": True, "protocol": protocol, "schedule": schedule})
                return 0
            if args.application_experiment_command == "run":
                import asyncio
                result = asyncio.run(run_application_experiment(load_application_plan(args.plan),
                    load_application_protocol(args.protocol),
                    connections=load_experiment_connections(args.connections_file), output_dir=args.output_dir))
            else:
                result = replay_application_experiment(args.run_dir)
            _emit(result)
            return 0 if result.get("passed") is True and result.get("decision") == "pass" else 1
        from .application import (load_application_credentials, prepare_application_plan,
                                  replay_application_run, run_application)
        from .application_workload import load_application_plan, public_plan
        if args.application_command == "prepare":
            _emit(prepare_application_plan(args.tasks, args.output))
            return 0
        if args.application_command == "validate":
            _emit({"schema_version": 1, "operation": "application_validate", "valid": True,
                   "configuration_only": True, "schedule": public_plan(load_application_plan(args.plan))})
            return 0
        if args.application_command == "run":
            import asyncio
            result = asyncio.run(run_application(load_application_plan(args.plan),
                base_url=args.base_url, credentials=load_application_credentials(args.credentials_file),
                output_dir=args.output_dir, ca_file=args.ca_file))
        else:
            result = replay_application_run(args.run_dir)
        _emit(result)
        return 0 if (result.get("evidence_valid") is True and result.get("capture_complete") is True
                     and result.get("accounting_complete") is True
                     and result.get("all_requests_slo_passed") is True) else 1

    if args.command == "service":
        if args.service_command == "release":
            from .service_release import (prepare_service_release, replay_service_release,
                                          validate_service_release)
            if args.service_release_command == "prepare":
                from .application import _json_value, _read_regular
                deployments = _json_value(_read_regular(args.deployments, 1024 * 1024)[0])
                limits = None if args.limits is None else _json_value(_read_regular(args.limits, 16384)[0])
                result = prepare_service_release(args.comparison_dir, args.output_dir,
                    private_dir=args.private_dir,
                    configs={"baseline": args.baseline_config, "candidate": args.candidate_config},
                    source={"git_commit": args.source_commit, "git_tree": args.source_tree},
                    image_id=args.image_id, deployments=deployments, limits=limits)
                _emit(result)
                return 0
            if args.service_release_command == "validate":
                result = validate_service_release(args.release_dir, args.comparison_dir,
                                                  private_dir=args.private_dir)
                _emit(result)
                return 0 if result.get("eligible") is True else 1
            result = replay_service_release(args.run_dir)
            _emit(result)
            return 0 if result.get("outcome") == "promoted" else 1
        if args.service_command == "keygen":
            from .service_access import create_service_key
            print(json.dumps(create_service_key(args.output), indent=2, sort_keys=True))
            return 0
        if args.service_command == "validate":
            from .service import validate_service_config
            result = validate_service_config(args.config)
            _emit_service_validation(result, args.output, args.config)
            return 0 if result.get("passed") is True else 1
        if args.service_command == "managed":
            from .service_managed import run_managed
            return run_managed(args.config, args.state_dir, host=args.host, port=args.port)
        if args.service_command == "bundle":
            from .service_stack import prepare_stack
            result = prepare_stack(args.config, args.output_dir,
                tls_cert=args.tls_cert, tls_key=args.tls_key,
                admin_key_file=args.admin_key_file, grafana_password_file=args.grafana_password_file,
                images={component: getattr(args, component + "_image")
                        for component in ("service", "proxy", "prometheus", "grafana")},
                https_host=args.https_host, https_port=args.https_port,
                prometheus_port=args.prometheus_port, grafana_port=args.grafana_port,
                uid=args.uid, gid=args.gid)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result.get("passed") is True else 1
        from .service import run_service
        result = run_service(args.config, args.output_dir, host=args.host, port=args.port)
        return 0 if result is None else result

    if args.command == "observe":
        from .observability import replay_observations
        _observation_output(args.output, args.run_dir)
        result = replay_observations(args.run_dir, timeout_s=args.timeout)
        _emit_observations(result, args.output, args.run_dir)
        return 0 if result.get("passed") is True and result.get("capture_complete") is True else 1

    if args.command == "compatibility":
        from .compatibility import evaluate_compatibility, inspect_runtime, load_compatibility_manifest
        if args.output and Path(args.output).resolve() == Path(args.manifest).resolve():
            raise ValueError("Compatibility output must not overwrite the input manifest")
        manifest = load_compatibility_manifest(args.manifest)
        snapshot = inspect_runtime(manifest) if args.compatibility_command == "inspect" else None
        result = evaluate_compatibility(manifest, snapshot)
        if snapshot is not None:
            result["runtime_snapshot"] = snapshot
        _emit(result, args.output)
        return 0 if result["status"] in {"manifest_valid", "metadata_match"} else 1

    if args.command == "phase1":
        if args.phase1_command == "resolve":
            from .phase1_dependencies import resolve_dependencies
            result = resolve_dependencies(args.manifest, args.output, uv_executable=args.uv,
                                          python_version=args.python_version, timeout_s=args.timeout)
            _emit(result)
            return 0 if result["passed"] else result.get("exit_code", 130) if result["status"] == "interrupted" else 1
        if args.phase1_command == "check-lock":
            from .phase1_dependencies import inspect_locked_environment
            if args.output and Path(args.output).resolve() in {
                    Path(path).resolve() for path in (args.manifest, args.lock, args.resolution)}:
                raise ValueError("Lock-check output must not overwrite its inputs")
            result = inspect_locked_environment(args.lock, args.resolution, args.manifest)
            _emit(result, args.output)
            return 0 if result["ready"] else 1
        if args.phase1_command == "install":
            from .phase1_install import GIB, install_locked_environment
            budgets = (args.min_free_gib, args.min_start_free_gib, args.max_storage_gib)
            if any(not math.isfinite(value) or not math.isfinite(value * GIB) for value in budgets):
                raise ValueError("Installation disk budgets must be finite")
            result = install_locked_environment(
                args.manifest, args.lock, args.resolution, args.output,
                uv_executable=args.uv, python_executable=args.python, timeout_s=args.timeout,
                checker_python_executable=args.checker_python,
                min_free_bytes=int(args.min_free_gib * GIB),
                min_start_free_bytes=int(args.min_start_free_gib * GIB),
                max_storage_bytes=int(args.max_storage_gib * GIB))
            _emit(result)
            return 0 if result["passed"] else result.get("exit_code", 130) if result["status"] == "interrupted" else 1
        if args.phase1_command == "audit-install":
            from .phase1_wheels import audit_installed_environment
            if args.output:
                output = Path(args.output).resolve()
                if output.is_relative_to(Path(sys.prefix).resolve()):
                    raise ValueError("Audit output must be outside the audited interpreter prefix")
                for source in (args.manifest, args.lock, args.engine_inventory):
                    if output == Path(source).resolve() or (output.exists() and Path(source).exists()
                                                            and output.samefile(source)):
                        raise ValueError("Audit output must not overwrite its inputs")
            result = audit_installed_environment(args.manifest, args.lock, args.engine_inventory,
                                                 timeout_s=args.timeout)
            _emit(result, args.output)
            return 0 if result["passed"] else 1
        if args.phase1_command == "native-probe":
            from .phase1_native import probe_native_environment
            result = probe_native_environment(args.output, python_executable=args.python,
                                              timeout_s=args.timeout, per_probe_timeout_s=args.per_probe_timeout)
            _emit(result)
            return result.get("exit_code", 0 if result["passed"] else 1)
        if args.phase1_command == "verify":
            from .phase1_integrity import verify_inventory
            if args.output:
                output = Path(args.output).resolve()
                if (output in {Path(args.manifest).resolve(), Path(args.inventory).resolve()}
                        or output.is_relative_to(Path(args.root).resolve())):
                    raise ValueError("Verification output must be outside the verified files and input metadata")
            result = verify_inventory(args.inventory, args.root, args.manifest, args.kind,
                                      timeout_s=args.timeout)
            _emit(result, args.output)
            return 0 if result["ready"] else 1
        from .phase1_runtime import build_target_command, preflight_target, run_target_server
        if args.phase1_command == "command":
            _emit({"argv": build_target_command(args.manifest, args.model_path,
                                                 host=args.host, port=args.port),
                   "executed": False, "model_download_started": False})
            return 0
        if args.phase1_command == "preflight":
            result = preflight_target(args.manifest, args.model_path,
                                      probe_gpu=not args.skip_gpu_probe, host=args.host, port=args.port)
            _emit(result)
            return 0 if result["ready"] else 1
        result = run_target_server(
            args.manifest, args.model_path, args.output, host=args.host, port=args.port,
            startup_timeout_s=args.startup_timeout, request_timeout_s=args.request_timeout,
            shutdown_timeout_s=args.shutdown_timeout)
        _emit(result)
        return 0 if result["passed"] else result.get("exit_code", 130) if result["status"] == "interrupted" else 1

    if args.command == "assets":
        from .assets import check_tokenizer_assets, download_tokenizer_assets, import_tokenizer_assets
        if args.assets_command == "check":
            result = check_tokenizer_assets(args.config, asset_dir=args.directory)
        elif args.assets_command == "import":
            result = import_tokenizer_assets(args.config, args.source, output_dir=args.directory)
        else:
            result = download_tokenizer_assets(args.config, output_dir=args.directory,
                                               token_env=args.token_env, timeout_s=args.timeout)
        _emit(result, args.output)
        return 0 if result["ready"] else 1

    if args.command == "dataset":
        from .dataset import check_dataset, fetch_dataset_sources, prepare_dataset
        if args.dataset_command == "fetch":
            _emit(fetch_dataset_sources(args.config, args.output, timeout_s=args.timeout))
        elif args.dataset_command == "prepare":
            _emit(prepare_dataset(args.config, args.output, allow_fixture=args.allow_fixture))
        else:
            result = check_dataset(args.dataset, allow_fixture=args.allow_fixture)
            _emit({"dataset_path": str(result["root"]), "manifest_sha256": result["manifest_sha256"],
                   "valid": True, "manifest": result["manifest"]}, args.output)
        return 0

    if args.command == "compare":
        from .comparison import write_comparison
        result = write_comparison(args.manifest, args.output, baseline=args.baseline,
                                  bootstrap_samples=args.bootstrap_samples, confidence=args.confidence, seed=args.seed)
        _emit({"output": str(Path(args.output).resolve()), "planned_runs": result["planned_runs"],
               "usable_runs": result["usable_runs"], "fixture_workload": result["fixture_workload"],
               "performance_claims_allowed": False})
        return 0

    if args.command == "experiment":
        from .experiment import (collect_experiment, compare_experiment, experiment_status,
                                 fit_experiment, freeze_experiment, preflight_experiment, prepare_experiment, run_stage)
        action = args.experiment_command
        if action == "prepare":
            _emit(prepare_experiment(args.spec, args.output, allow_fixture=args.allow_fixture))
        elif action == "status":
            _emit(experiment_status(args.plan), args.output)
        elif action == "preflight":
            result = preflight_experiment(args.plan)
            _emit(result, args.output)
            return 0 if result["ready"] else 1
        elif action == "run":
            result = run_stage(args.plan, args.stage, max_jobs=args.max_jobs, retry_failed=args.retry_failed)
            _emit(result)
            return 0 if result["stages"][args.stage]["complete"] else 1
        elif action == "fit":
            _emit(fit_experiment(args.plan))
        elif action == "freeze":
            _emit(freeze_experiment(args.plan))
        elif action == "compare":
            result = compare_experiment(args.plan, args.stage, args.output, baseline=args.baseline,
                                        bootstrap_samples=args.bootstrap_samples, seed=args.seed)
            _emit({"output": str(Path(args.output).resolve()), "planned_runs": result["planned_runs"],
                   "usable_runs": result["usable_runs"], "performance_claims_allowed": False})
        else:
            result = collect_experiment(args.plan, args.output, bootstrap_samples=args.bootstrap_samples)
            _emit(result)
            return 0 if result["complete"] and result["correctness_passed"] else 1
        return 0

    if args.command == "doctor":
        from .environment import diagnose
        result = diagnose(args.workdir, probe_torch=not args.skip_torch)
        _emit(result, args.output)
        return int(args.require_gpu and not result["gpu_ready"])

    if args.command == "cloud":
        from .cloud import prepare_job, preflight_job, run_job
        if args.cloud_command == "prepare":
            _emit(prepare_job(args.config, args.output, mode=args.mode, step=args.step,
                              bridge_config_path=args.bridge_config, trace_path=args.trace,
                              request_count=args.count))
            return 0
        if args.cloud_command == "preflight":
            result = preflight_job(args.job)
            _emit(result, args.output)
            return 0 if result["ready"] else 1
        result = run_job(args.job, args.output, startup_timeout_s=args.startup_timeout,
                         request_timeout_s=args.request_timeout)
        _emit(result)
        return 0 if result["passed"] else 130 if result["status"] == "interrupted" else 1

    if args.command == "memory":
        from .memory import estimate_memory
        keys = ("batch", "input_tokens", "output_tokens", "target_parameters", "draft_parameters",
                "weight_dtype_bytes", "layers", "kv_heads", "head_dim", "kv_dtype_bytes",
                "draft_kv_gib", "cuda_graph_gib", "workspace_gib", "device_capacity_gib", "reserve_gib")
        _emit(estimate_memory(**{key: getattr(args, key) for key in keys}), args.output)
        return 0

    if args.command == "engine":
        from .integrations.sglang import build_launch_command, probe_installed_api, smoke_http
        if args.engine_command == "command":
            command = build_launch_command(args.config, args.mode, step=args.step)
            from .launcher import BRIDGE_ENV, prepare_bridge_config
            from .integrations.sglang import load_engine_config
            bridge = prepare_bridge_config(load_engine_config(args.config), args.mode, args.bridge_config)
            environment = {BRIDGE_ENV: str(Path(args.bridge_config).resolve())} if bridge is not None else {}
            if args.json:
                _emit({"argv": command, "environment": environment,
                       "unset_environment": [] if bridge else [BRIDGE_ENV], "executed": False})
            else:
                prefix = ["env", f"{BRIDGE_ENV}={environment[BRIDGE_ENV]}"] if bridge else ["env", "-u", BRIDGE_ENV]
                print(shlex.join(prefix + command))
        elif args.engine_command == "launch":
            from .launcher import launch_engine
            return launch_engine(args.config, args.mode, args.output, step=args.step,
                                 bridge_config_path=args.bridge_config)
        elif args.engine_command == "probe":
            _emit(probe_installed_api(), args.output)
        elif args.engine_command == "patch":
            from .integrations.sglang_patch import inspect_patch, apply_patch, revert_patch
            root = args.sglang_root
            if root is None:
                import importlib.util
                spec = importlib.util.find_spec("sglang")
                if spec is None or spec.origin is None:
                    raise ValueError("SGLang is not installed; pass --sglang-root for an offline checkout")
                root = str(Path(spec.origin).parent)
            if args.action == "inspect":
                if args.write:
                    raise ValueError("--write is only valid with apply or revert")
                result = inspect_patch(root)
            else:
                action = apply_patch if args.action == "apply" else revert_patch
                result = action(root, dry_run=not args.write)
            _emit(result, args.output)
            return 1 if result.get("state") == "unrecognized" else 0
        else:
            result = smoke_http(args.base_url, args.model, timeout_s=args.timeout)
            _emit(result, args.output)
            return 0 if result.get("ok") else 1
        return 0

    if args.command == "trace":
        from .trace import check_prompt_overlap, generate_trace, load_prompts, write_trace
        if args.trace_command == "check":
            _emit(check_prompt_overlap(args.paths), args.output)
        else:
            prompts = load_prompts(args.prompts) if args.trace_command == "build" else None
            records = generate_trace(args.kind, args.count, args.rate, args.seed, args.split,
                                     prompts=prompts, max_tokens=args.max_tokens, temperature=args.temperature)
            target = write_trace(args.output, records)
            _emit({"path": str(target), "requests": len(records), "scenario": args.kind,
                   "fixture": prompts is None, "last_planned_arrival_s": records[-1]["arrival_s"],
                   "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
        return 0

    if args.command == "benchmark":
        from .benchmark import run_benchmark
        # Validate intended configuration before making any inference requests.
        config = None
        if args.engine_config:
            from .integrations.sglang import load_engine_config
            config = load_engine_config(args.engine_config)
        result = run_benchmark(
            args.trace, args.base_url, args.model, args.output, max_workers=args.workers,
            timeout_s=args.timeout, api_key=os.environ.get(args.api_key_env),
            slo_ttft_s=args.slo_ttft, slo_gap_s=args.slo_gap,
        )
        if args.label is not None or config is not None:
            write_json(Path(args.output) / "client_context.json", {
                "schema_version": 1, "label": args.label,
                "intended_engine_config": config, "server_configuration_attested": False,
                "note": "Client-supplied launch intent; inspect separately captured server_info and launch logs.",
            })
        _emit(result)
        return 0

    if args.command == "report":
        from .reporting import write_report
        _emit(write_report(args.run_dir, args.output))
        return 0

    if args.command == "correctness":
        from .correctness import check_greedy_text
        result = check_greedy_text(args.reference, args.candidate, args.trace)
        _emit(result, args.output)
        return 0 if result["passed"] else 1

    if args.command == "rounds":
        from .rounds import load_rounds
        records = load_rounds(args.input, allow_fixture=args.allow_fixture)
        _emit({"records": len(records), "sources": dict(Counter(row.source for row in records)),
               "splits": dict(Counter(row.split for row in records)),
               "executed_steps": dict(Counter(str(row.step) for row in records)),
               "complete_rounds": sum(row.complete_round for row in records),
               "split_leakage_detected": False, "provenance_independently_attested": False}, args.output)
        return 0

    if args.command == "capture":
        if args.capture_command == "start":
            from .capture_control import start_capture
            _emit(start_capture(args.run_dir))
        elif args.capture_command == "merge":
            from .capture import merge_captures
            _emit(merge_captures(args.run_dirs, args.output, allow_fixture=args.allow_fixture))
        else:
            from .capture import audit_capture
            result = audit_capture(args.run_dir)
            _emit(result, args.output)
            return 0 if result["valid"] else 1
        return 0

    if args.command == "fit":
        from .modeling import fit_ridge, fit_table
        fit_method = fit_table if args.method == "table" else fit_ridge
        _emit(fit_method(args.rounds, args.output, allow_fixture=args.allow_fixture))
        return 0

    if args.command == "policy":
        from .modeling import load_predictor
        from .policy import CostAwarePolicy, Observation
        state = read_json(args.state)
        if not isinstance(state, dict):
            raise ValueError("Policy state must be a JSON object")
        observation = Observation(**state)
        model = load_predictor(args.model)
        policy = CostAwarePolicy(model, args.steps, fallback_step=args.fallback_step,
                                 min_support=args.min_support, max_uncertainty=args.max_uncertainty,
                                 min_dwell_rounds=args.min_dwell_rounds,
                                 switch_penalty_ms=args.switch_penalty_ms,
                                 min_relative_gain=args.min_relative_gain)
        _emit({"schema_version": 1, "decision": asdict(policy.choose(observation)),
               "observation": asdict(observation), "online_applied": False,
               "contains_fixture_data": model.contains_fixture_data,
               "model_metadata": model.metadata,
               "model_sha256": hashlib.sha256(Path(args.model).read_bytes()).hexdigest()}, args.output)
        return 0

    raise ValueError("Unknown command")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError, TypeError, ImportError, RuntimeError) as exc:
        if (getattr(args, "command", None) == "application"
                and getattr(args, "application_command", None) in {"outputs", "quality"}):
            reason = ("private_filesystem_operation_failed" if isinstance(exc, OSError) else
                      "optional_service_dependencies_required" if isinstance(exc, ImportError) else
                      "invalid_private_output_or_quality_evidence")
            print("specpilot: " + reason, file=sys.stderr)
            return 2
        print(f"specpilot: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("specpilot: interrupted", file=sys.stderr)
        return 130

