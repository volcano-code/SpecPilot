# Phase 1 — owned Target-only runtime smoke

## Purpose and current boundary

The modern adapter exercises one locally launched SGLang v0.5.23 server through
its HTTP API. It verifies which process owns the endpoint, checks the resolved
serving configuration, consumes a complete streaming response, and cleans up
the owned Linux session. It retains evidence when startup, inference or shutdown
fails. This is the foundation for reproducible GPU runs and later service controls.

The adapter is separate from the hash-guarded v0.5.22 worker bridge. Only the
pinned Target-only profile is launchable here. MTP and multi-request serving are
later gates. **No real model, GPU correctness or performance result has been
established by the CPU tests.**

## Pinned upstream contract

The launch recipe follows the pinned
[Qwen3.8 cookbook](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx)
and [command configuration](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx).
It uses one running request and decode graph batch size one. The cookbook's
published sweep used v0.5.19; it is not evidence for our v0.5.23 candidate.

The adapter also explicitly maps model dtype, KV dtype, GDN/SSM dtype, context,
prefill chunk, memory fraction and attention backend from the profile. Its
supported graph mode is full decode capture with prefill capture disabled;
unsupported graph recipes fail before launch. These flags and the resolved
`cuda_graph_config` structure are defined in the pinned
[execution fields](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/arg_groups/fields/exec_.py).

The probe checks the flat `/server_info` configuration and live `/model_info`
identity before inference, then rechecks live model identity afterwards. These
are the upstream [HTTP metadata endpoints](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/entrypoints/http_server.py).
The streaming contract follows the pinned
[OpenAI chat implementation](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/entrypoints/openai/serving_chat.py)
and [protocol definitions](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/entrypoints/openai/protocol.py).

## Commands

Use the engine environment's Python interpreter. An alternate interpreter path
is rejected by the Python API: checking one venv and launching another is not
supported. The source and model paths below are examples; a fully resolved engine
environment and verified model snapshot still need to be prepared.

```bash
# Print argv. No model process, dependency installation or download occurs.
python -m specpilot phase1 command \
  --manifest configs/phase1_compatibility_manifest.json \
  --model-path /data/SpecPilot_Development/models/qwen38-nvfp4

# CPU inspection only. It intentionally returns exit 1 / ready=false because
# the GPU prerequisite was skipped, even if all CPU checks pass.
python -m specpilot phase1 preflight \
  --manifest configs/phase1_compatibility_manifest.json \
  --model-path /data/SpecPilot_Development/models/qwen38-nvfp4 \
  --skip-gpu-probe

# Host prerequisite check; imports PyTorch in a bounded child probe.
python -m specpilot phase1 preflight \
  --manifest configs/phase1_compatibility_manifest.json \
  --model-path /data/SpecPilot_Development/models/qwen38-nvfp4

# Explicit GPU server execution, after dependency/source/model gates.
# The output directory must not exist yet.
python -m specpilot phase1 run \
  --manifest configs/phase1_compatibility_manifest.json \
  --model-path /data/SpecPilot_Development/models/qwen38-nvfp4 \
  --host 127.0.0.1 --port 30000 \
  --startup-timeout 900 --request-timeout 60 --shutdown-timeout 40 \
  --output /data/SpecPilot_Development/experiments/target-smoke-001
```

The adapter requires Linux procfs and pidfds for process identity and cleanup.
Only the explicit IPv4 loopback host `127.0.0.1` is accepted. Existing listeners
are rejected before launch; process/socket ownership is checked repeatedly after
launch to cover the port-allocation race. The ownership observations apply to the
current Linux namespace and are not cryptographic attestation.

`command` checks the profile and local directory, but does not inspect all model
files. `preflight` requires valid model/tokenizer JSON, a tokenizer asset, and all
nonempty safetensors shards named by the index (or a single weights file). It
rejects malformed metadata and unsafe shard paths, supports normal Hugging Face
cache symlinks, and records metadata digests and weight sizes. This is **file
layout inspection**, not safetensors payload validation or upstream provenance.

The child inherits the current Python/CUDA environment. The adapter removes the
legacy bridge variable and ambient `SGLANG_*` overrides, and enforces Hugging Face
offline switches. It records removed variable names, not their values. These
switches prevent ordinary Hub fallback; they are not a network sandbox. The
upstream recipe enables `--trust-remote-code`, so model code must already come
from a separately verified, trusted snapshot.

## Request and lifecycle guarantees

- Startup has one total deadline across readiness and metadata requests.
- HTTP deadlines cover slow response headers, body trickles and SSE heartbeats;
  socket inactivity alone cannot extend the request indefinitely.
- Requests do not use environment proxies or follow redirects. Responses and
  SSE lines/events have bounded sizes. Duplicate JSON keys and non-finite
  numbers fail validation.
- The fixed smoke sends one greedy, non-thinking, maximum-eight-token streaming
  chat request under the explicit served alias `specpilot-target-only`.
- A valid stream needs a stable id/model, one choice, nonempty assistant text,
  a normal finish reason, requested final usage within the token budget, and a
  complete `[DONE]` frame. Response text is recorded as a hash and character count.
- Graceful shutdown first signals the parent. Workers remaining in its owned
  session are cleaned even if the parent exited early or workers changed process
  groups. Signals use pidfds after identity checks.
- Shutdown gets the configured grace period plus at most two seconds for forced
  cleanup. A forced kill makes the overall run fail even if HTTP succeeded.
- SIGINT/SIGTERM interrupt the run, preserve its evidence and perform bounded
  cleanup. Signals during launch handoff or cleanup are deferred until ownership
  has been handed over or cleanup has completed. Original handlers are restored.

Cleanup covers the created Linux session. Workers that deliberately create a
separate session and GPU memory reclamation are outside this evidence scope.
Uncatchable termination, host loss or an unwritable/full filesystem can prevent
a final report; the earlier checkpoint still identifies the last recorded stage.

## Evidence schema 2

A new run directory contains `profile.json` (the normalized input snapshot),
`run.json` and, after launch is attempted, `server.log`. The report is created
before preflight, checkpointed before launch and inference, then finalized after
cleanup. Invalid CLI arguments or an existing/overlapping output path are
rejected before creating a run. Once a run directory exists, ordinary preflight
and process failures are retained.

Only selected metadata fields are saved from `/server_info` and `/model_info`.
Raw server configuration, including API-key-like fields, is not copied into
`run.json`. `server.log` is the engine's own stdout/stderr and may contain its
own diagnostics; this adapter does not promise to redact arbitrary engine logs.

| Field | Meaning |
| --- | --- |
| `preflight.ready` | Required local layout, installed-version and GPU-device prerequisites passed; ready for an HTTP smoke only |
| `preflight.cpu_checks_passed` | CPU/OS/package/layout checks passed; GPU may still be absent or skipped |
| `preflight.asset_layout_verified` | Required files and bounded JSON structures were observed; weight payloads/revisions remain unverified |
| `endpoint_ownership_verified` | Live process/socket ownership and startup identity checks passed |
| `http_smoke_verified` | Full streaming exchange and post-request model identity checks passed |
| `passed` | HTTP evidence passed and shutdown was clean, unforced, with an expected parent exit code |
| `source_integrity_verified`, `model_revision_verified`, `model_bytes_verified` | Always false in this increment; authoritative file verification is pending |
| `model_execution_verified`, `gpu_execution_verified` | Always false; this adapter does not promote HTTP evidence into a verified pinned-model GPU result |
| `dependency_lock_verified`, `performance_claims_allowed` | Always false; no complete lock or performance experiment is established |

`http_smoke_verified=true` can coexist with `passed=false`, for example when
shutdown requires SIGKILL. `status="passed"` always agrees with `passed=true`.
A failed startup, missing usage or incomplete SSE cannot pass. CLI exit codes
are 0 for passing command/smoke, 1 for blocked or failed checks, 2 for input errors,
130 for SIGINT and 143 for SIGTERM.

## Cloud validation and retained examples

CPU tests launch actual lightweight HTTP servers and subprocess trees, with
installed-host checks and engine argv explicitly substituted. They exercise
ownership, streaming, timeouts, early exits, signal interruption and cleanup
without importing SGLang or downloading weights.

```bash
python -m unittest tests.test_phase1_assets tests.test_phase1_http \
  tests.test_phase1_process tests.test_phase1_runtime \
  tests.test_phase1_run tests.test_phase1_cli

python scripts/validate_phase1_runtime.py \
  --output-dir ci-results/phase1-runtime-local
```

GitHub CI runs the full suite on Python 3.11 and 3.12. Its retained
`phase1-runtime/phase1_runtime_validation.json` checks four cases: success,
wrong server version, heartbeat timeout, and forced cleanup. Each case retains
its profile, run report and server log. Negative cases must fail for the expected
reason; a different crash cannot satisfy the validation. All fixture evidence is
labelled and keeps model/GPU/performance claims false.

## Environment preparation

The [environment tooling](PHASE1_ENVIRONMENT.md) provides hashed dependency resolution,
full installed-version inspection and pinned source/model byte comparison. These
results remain separate from this HTTP adapter's run evidence.

## Next gate

1. Resolve and freeze the complete SGLang dependency graph in an isolated cloud
   environment, recording actual wheel local versions and transitive dependencies.
2. Verify installed engine bytes and local model files against authoritative
   inventories at the pinned commits; directory names and metadata claims are
   insufficient.
3. Execute Target-only on the RTX 5090 D, retaining memory, environment and
   correctness evidence, then implement and validate in-checkpoint MTP.
