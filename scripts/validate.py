#!/usr/bin/env python3
"""Run CPU/localhost tests and save only evidence from this actual execution."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import os
from pathlib import Path
import platform
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from specpilot import __version__
from specpilot.io import write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT / "reports"))
    args = parser.parse_args()
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    stream = io.StringIO()
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    elapsed = time.monotonic() - start
    output = stream.getvalue()
    (destination / "tests.txt").write_text(output, encoding="utf-8")
    sys.stdout.write(output)
    report = {
        "schema_version": 1, "specpilot_version": __version__, "recorded_at_utc": started_at,
        "scope": "CPU contracts, actual localhost HTTP/SSE fixtures, exact upstream source patch, real upstream AdaptiveController with CPU worker fixtures, cloud process lifecycle, bound models, group/tokenizer preparation, replicated statistics and frozen experiment fixtures; pinned asset staging, two-environment preflight, Unicode JSONL and atomic data publication, extracted-release integrity; bounded installation and package-layout fixtures, installed-file audits and isolated native-probe subprocess fixtures; client request/attempt observations, strict replay, partial-stream failures, cancellation, recorder failure and absolute HTTP deadlines; ASGI gateway admission, bounded body/stream handling, shared protocol validation, downstream backpressure, observation v2 and repeated-cancellation cleanup; bearer credential boundaries, atomic tenant/global capacity, reservation-rate buckets, scoped status, tenant request limits, observation v3 and empty authenticated captures; bounded metrics, operational log rotation, integrity/failure handling and managed state locking/restart preservation; private immutable-image stack preparation, TLS key pairing, monitoring query/alert configuration, public bundle CLI and integration artifact/cleanup boundaries; fixed-duration soak plans, bounded samples, per-lifetime growth, sustained-progress accounting and evidence limits (actual Docker integration and measured soak are separate workflows); bounded coding/RAG preparation, verified application HTTP/TLS streams, fixed-arrival client scheduling, cancellation, private evidence boundaries and complete offered SLO replay; frozen paired application experiments, observed numeric deployment controls, private connection boundaries, all-offered per-group non-regression decisions, complete-pair bootstrap resolution and bounded sealed replay (actual container comparisons remain a separate workflow); comparison-bound configuration release preparation, immutable private bindings, authenticated rollout probes, bounded candidate/restore outcomes and sealed replay (actual Docker release and recovery remain a separate workflow)",
        "python_version": platform.python_version(), "platform": platform.system(),
        "tests": {"run": result.testsRun, "failures": len(result.failures),
                  "errors": len(result.errors), "skipped": len(result.skipped),
                  "expected_failures": len(result.expectedFailures),
                  "unexpected_successes": len(result.unexpectedSuccesses),
                  "elapsed_s": elapsed, "passed": result.wasSuccessful()},
        "failure_test_ids": [test.id() for test, _ in result.failures],
        "error_test_ids": [test.id() for test, _ in result.errors],
        "skipped_tests": [{"test_id": test.id(), "reason": reason} for test, reason in result.skipped],
        "test_log": "tests.txt", "gpu_hardware_tested": False,
        "sglang_model_executed": False,
        "github_ci_executed": os.environ.get("GITHUB_ACTIONS") == "true",
        "performance_speedup_measured": False,
        "fixture_data_is_performance_evidence": False,
        "application_dataset_preparation": {
            "software_contracts_in_suite": True,
            "official_data_and_frozen_tokenizer_qualification": "separate_application_data_workflow",
        },
        "application_private_output_quality": {
            "software_contracts_in_suite": True,
            "independent_http_and_quality_campaign": "separate_application_quality_workflow",
            "real_model_quality_measured": False,
            "generated_code_executed": False,
        },
        "sglang_source_reference": "v0.5.22",
        "source_patch_apply_revert_executed_on_fixture": True,
        "upstream_controller_executed_with_cpu_resources": True,
    }
    write_json(destination / "validation.json", report)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
