# Phase 1 — model and engine compatibility

**Evidence snapshot: 2026-12-03.** The recovered source, CPU workflow, compatibility checker and bounded modern Target-only adapter are implemented. The [accepted cloud environment run](https://github.com/volcano-code/SpecPilot/actions/runs/47062454305) resolved 207 wheel packages, verified all 4,809 inventoried engine Python files and collected complete 19-file model metadata. [Full baseline evidence and the lock](../environment/phase1/README.md) are committed. The subsequent [installed-engine CPU run](../environment/phase1/installation/README.md) passed exact installation, RECORD/source audits and eight native probes, with one strictly identified missing-driver diagnostic pending. Model-byte integrity, GPU execution and performance remain separate gates.

## Pinned source identities

| Component | Candidate |
| --- | --- |
| Engine | SGLang v0.5.23 |
| Engine commit | `297e54fd105e974cdf401e5b4d20253a22c16f90` |
| Model | `nvidia/Qwen3.8-27B-NVFP4` |
| Model revision | `482ca0f3832238542f8f5295dde86b5f22711d80` |
| Model license | Apache-2.0, as declared at the pinned revision |
| Target device | RTX 5090 D, one GPU; no claim of device validation |
| First paths | Target-only; then in-checkpoint MTP |

The annotated engine tag was resolved to its commit, the pinned pyproject was read, and the model revision was checked. The [machine-readable source evidence](evidence/phase1_sources_2026-12-01.json) records source URLs and upstream blob identities.

The engine declares Python >=3.11, Torch 2.14.1, Transformers 5.19.0, Tokenizers 0.23.2, FlashInfer Python cu13 0.7.2, SGLang Kernel 0.4.10, CUDA Python >=13.0 and TorchAudio 2.11.0. These source declarations alone do not qualify an environment. The accepted Python 3.12 lock records the complete transitive graph, and the installed-engine run checks its actual distributions and CPU behavior. Runtime local CUDA suffixes and successful imports do not establish GPU ABI or kernel execution compatibility.

## Executable contracts

- [Target-only candidate](../configs/phase1_compatibility_manifest.json)
- [MTP candidate](../configs/phase1_mtp_manifest.json)
- [CLI, schema and evidence semantics](compatibility_contracts.md)

The former schema-1 planning manifest has been replaced by a strict schema-2 profile. Separate profiles prevent target-only and MTP evidence from sharing a configuration fingerprint.

The manifests are candidate identity contracts, not input for the legacy launcher. The modern Target-only adapter consumes the Target-only profile only; it requires a pre-staged local model directory and does not download weights. Configuration validation never installs the engine, executes a model, or promotes a candidate to GPU-validated status. See [Target-only adapter](PHASE1_TARGET_ONLY_ADAPTER.md).

## Hardware and recipe boundaries

The upstream cookbook exists at the pinned v0.5.23 commit, but its reported device measurements use **v0.5.19**. The 5090 recipes are specifically limited to one running request and decode graph batch size one. This is an initial functional test envelope, not an industrial serving concurrency result.

The NVIDIA export has no KV scheme that makes `auto` equivalent to FP8; the upstream recipe explicitly selects `fp8_e4m3`. Our candidate profiles record that choice, float32 GDN state, graph coverage and the speculative linear-state replay setting.

Static memory fractions are method-specific: target-only 0.90; float32-state MTP 0.94 in the upstream recipe. The profiles additionally propose a bounded 4096-token context and 512-token prefill chunk. Those bounded test choices are unmeasured. The user's desktop GPU allocations can prevent startup; no memory-fit guarantee is made.

The MTP path uses EAGLE, steps=3, topk=1, draft tokens=4 and the checkpoint's own MTP head. A new adapter still needs to map the pinned profile to the exact engine flags, verify startup and preserve complete failure evidence. The old v0.5.22 worker patch must not be applied.

DSpark gamma and DFlash block size have separate schema contracts, but their draft revisions are not pinned here. They remain later candidates, not launchable examples.

## Gates

| Gate | Current state |
| --- | --- |
| Source recovery and archive integrity | Complete; source snapshot provenance retained |
| Engine/model declared source identity | Verified against primary sources |
| CPU configuration/action contracts | Implemented and covered by unit/CLI tests |
| GitHub CPU execution | Read the actual linked Actions run; no archived report substituted |
| Complete dependency resolution | Actual Linux/Python 3.12 cloud run passed; 207 packages, 4,553 distribution hashes, all exact candidate pins matched |
| Source checkout Python bytes | Actual pinned checkout passed for all 4,809 inventoried files; installed-wheel equivalence remains separate |
| Installed distribution/RECORD audit | Passed for all 207 frozen packages and 77,460 hashed file entries; original RECORDs preserved, installed metadata self-consistency is not independent archive attestation |
| Packaged engine Python source | Passed for 4,718 Git-matching files, 91 explicitly permitted AOT omissions and one separately hashed generated file; legacy patch not applied |
| Native CPU checks | Eight of nine probes passed; SGLang Kernel import is narrowly deferred for missing `libcuda.so.1`; full GPU/native qualification pending |
| Local asset layout | Implemented: bounded JSON/tokenizer/index checks and referenced shard presence; no weight integrity claim |
| Local model asset integrity | Pending; no weights downloaded or attested |
| Modern target-only bounded smoke adapter | Implemented: owned endpoint, resolved/live identity, complete SSE/usage, bounded session cleanup and durable failure evidence; GPU execution pending |
| RTX 5090 D target-only execution | Pending |
| MTP execution, correctness and memory | Pending |
| Multi-request serving envelope and performance | Pending |

See [environment preparation and evidence semantics](PHASE1_ENVIRONMENT.md) for commands and the distinction between dependency, source-checkout, installed-wheel and model-byte checks.

## Primary sources

- [Release](https://github.com/sgl-project/sglang/releases/tag/v0.5.23)
- [Pinned pyproject](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/pyproject.toml)
- [Pinned cookbook](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx)
- [Pinned command recipe](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx)
- [Pinned model tree](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/tree/482ca0f3832238542f8f5295dde86b5f22711d80)
