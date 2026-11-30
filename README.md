# SpecPilot 2.0

**Production-oriented adaptive LLM serving infrastructure** for AI Coding, Agent and RAG workloads.

SpecPilot aims to reduce inference cost while meeting latency and service-quality objectives through:
- cost-aware speculative decoding;
- SLO-aware admission and workload control;
- KV/GDN resource accounting;
- runtime telemetry and GPU profiling;
- reproducible performance regression testing.

## Development model

Cloud-first software engineering with real GPU validation on NVIDIA RTX 5090 D or a trusted, isolated GPU runner. GitHub-hosted Actions run CPU tests and packaging; they are not treated as an RTX 5090 GPU environment.

## Project status

The repository is being initialized. The historical SpecPilot v0.5.0 baseline (commit `bbc1806`, tag `v0.5.0-imported`) has not yet been imported into this remote repository. The original SGLang v0.5.22 patch remains legacy-only and must not be applied to newer SGLang versions.

See:
- [Industrial roadmap](docs/ROADMAP_2.0.md)
- [Cloud-first workflow](docs/CLOUD_FIRST_WORKFLOW.md)
- [Phase 1 compatibility decisions](docs/PHASE1_COMPATIBILITY_DECISIONS.md)
- [Contributing](CONTRIBUTING_CLOUD_FIRST.md)

## Important

Performance targets are hypotheses until measured against tuned baselines with reproducible traces. No speedup claim is made by this repository initialization.
