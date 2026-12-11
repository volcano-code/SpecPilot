# Phase 1 compatibility contracts

## Problem addressed

A version string and a model name are insufficient to reproduce a serving deployment. Model revisions, engine source, KV precision, speculative method, graph coverage and memory settings can change the valid execution envelope. A CPU-only check must also avoid implying that a CUDA kernel or model has run.

This implementation adds an independently usable compatibility boundary while retaining the v0.5.22 integration.

## Commands and outcomes

```bash
python -m specpilot compatibility validate --manifest configs/phase1_compatibility_manifest.json
python -m specpilot compatibility validate --manifest configs/phase1_mtp_manifest.json
python -m specpilot compatibility inspect --manifest configs/phase1_compatibility_manifest.json
```

Both commands accept `--output path.json`. They reject overwriting the input manifest.

| Command | Exit 0 | Exit 1 | Exit 2 |
| --- | --- | --- | --- |
| validate | Schema and action contract valid | Not used | Invalid input/read/write error |
| inspect | Declared installed metadata matches | Missing/mismatched metadata | Invalid input/read/write error |

A report separates `configuration_valid`, `metadata_matches`, `source_integrity_verified`, `gpu_validated` and `performance_claims_allowed`. The last three remain false: these commands do not independently attest installed source bytes, run a model, or measure performance.

A matching `direct_url.json` Git commit is declared installation provenance only. Many wheels lack this field; the check reports the missing revision. Do not insert a fake commit into package metadata to make a check pass.

## Schema v2

Each profile pins one engine, one target snapshot, one method, and one set of execution settings. Exact revisions must contain 40 or 64 hexadecimal characters. Package pins use canonical distribution names and concrete versions. The Python range is an explicit interval, independent of the engine's broader advertised support.

The validator rejects duplicate JSON keys, unknown fields, non-finite numbers, booleans used as integers, mutable model revisions, inconsistent package/engine versions, unsupported method fields and insufficient declared graph coverage. It copies input values rather than mutating caller data.

The SHA-256 fingerprint covers all normalized fields, including model revision, precision, GPU target, method parameters, graph limits, state dtype and memory fraction. It is insensitive to JSON whitespace and object order. A saved runtime snapshot for one profile cannot silently be reused for another. A digest binds data; it does not authenticate who produced it.

### Method boundaries

| Method | Contract |
| --- | --- |
| target_only | No speculative parameters or separate draft |
| mtp | In-checkpoint head, EAGLE, topk=1, draft tokens=steps+1 |
| eagle3 | Separate pinned draft, EAGLE3, topk=1, draft tokens=steps+1 |
| dspark | Separate pinned draft, gamma |
| dflash | Separate pinned draft, block_size |

These are data contracts, not a claim that every model/runtime combination implements those methods. Only target-only and MTP candidate profiles are supplied. DSpark and DFlash drafts still require exact revision and hardware validation.

### Inspection behavior

Inspection uses `importlib.metadata` in the current interpreter. It does not import Torch, SGLang or FlashInfer, access the network, install dependencies, probe CUDA, patch files, or launch an engine. Package version comparison is exact, including local version suffixes; a deployment with different wheel variants needs its own recorded pins.

The public Python functions are `validate_compatibility_manifest`, `load_compatibility_manifest`, `manifest_sha256`, `inspect_runtime` and `evaluate_compatibility` in `specpilot.compatibility`.

## Pending runtime work

The new schema is intentionally separate from the legacy engine launcher schema. Passing a profile check cannot activate the old worker patch on a newer SGLang release.

Before adding a new launch adapter: resolve the complete engine dependency graph in isolation, verify source and model assets, freeze the actual hardware recipe, and implement bounded startup/shutdown and target-only HTTP smoke. Only then run MTP correctness and memory checks. Persist failure evidence as well as successful runs.

The candidate profiles bind a one-request 4096-token test target with an explicit 512-token prefill chunk. These bounded context/chunk choices are SpecPilot test hypotheses; they are not copied performance measurements. The static memory fractions originate from the upstream 5090 recipe, whose measurements used v0.5.19. They can still fail on the user's 5090 D with desktop memory in use. See the [source evidence](evidence/phase1_sources_2026-12-01.json).
