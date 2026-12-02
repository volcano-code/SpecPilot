# Phase 1 — modern Target-only runtime adapter

## Scope

The adapter is a separate modern SGLang v0.5.23 path. It does not reuse, enable,
or patch the legacy SGLang v0.5.22 worker bridge. This increment supports
Target-only only. The MTP profile remains a separate future gate.

The launch flags for the RTX 5090 NVFP4 recipe are grounded in the pinned
[SGLang v0.5.23 Qwen3.8 cookbook](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx)
and its
[command configuration](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx).
The published RTX 5090 recipe is explicitly one running request and decode
CUDA Graph batch size one. The upstream performance sweep cited by the cookbook
was performed on v0.5.19, not v0.5.23; this project does not treat it as a
v0.5.23 performance result.

## Commands

First, stage the exact model snapshot locally after checking its license and
file integrity. The adapter never downloads model weights.

~~~bash
python -m specpilot phase1 command \
  --manifest configs/phase1_compatibility_manifest.json \
  --model-path /models/qwen38-nvfp4

python -m specpilot phase1 preflight \
  --manifest configs/phase1_compatibility_manifest.json \
  --model-path /models/qwen38-nvfp4

# Explicit execution: starts a GPU model server and consumes GPU memory.
python -m specpilot phase1 run \
  --manifest configs/phase1_compatibility_manifest.json \
  --model-path /models/qwen38-nvfp4 \
  --host 127.0.0.1 --port 30000 \
  --startup-timeout 900 --request-timeout 60 \
  --output runs/phase1-target-only
~~~

- **command** prints argv only.
- **preflight** checks Python range, exact installed package metadata, local
  model directory, and (unless skipped) CUDA device count/name/compute
  capability/memory. It does not start SGLang.
- **run** starts SGLang, waits for /health, reads /server_info, sends one
  greedy OpenAI-compatible chat completion, then requests graceful SIGTERM.
  It uses a bounded forced-kill fallback and retains evidence if any step fails.

The model directory must be local and nonempty. The trust-remote-code flag is
included because it is part of the pinned upstream recipe; only use it with
the exact trusted model snapshot. The adapter does not download code or weights.

## Evidence and limitations

The output directory must be new/empty. It contains:

- server.log: server stdout/stderr.
- run.json: profile fingerprint, exact command, preflight checks, health
  result, server info, completion status, response hash/length, shutdown
  method, exit code, and explicit evidence flags.

A successful completion sets model_execution_verified=true for that single
request only. It does not certify source-byte integrity, model correctness
against a reference, MTP, sustained throughput, multi-request concurrency,
memory headroom under other workloads, or production readiness.
performance_claims_allowed remains false.

The 4096-token context and 512-token prefill chunk are bounded SpecPilot smoke
choices from the candidate manifest, not published upstream performance pins.
The adapter is CPU-tested with mocks in GitHub Actions; a real RTX 5090 D run
is still required before the profile can be considered GPU-validated.

## Next gate

1. Resolve and freeze the complete SGLang v0.5.23 dependency graph in an
   isolated Python environment, including CUDA wheel local versions.
2. Verify installed engine source identity and the staged model snapshot bytes.
3. Run this adapter on the RTX 5090 D; retain logs, memory snapshots, and the
   exact environment manifest.
4. Only after Target-only passes, implement and validate in-checkpoint MTP.
