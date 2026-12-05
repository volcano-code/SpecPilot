# Accepted Phase 1 environment evidence

This snapshot preserves the actual cloud result from **2026-12-03** for
`qwen38-target-only-sm120`. It is a reproducible dependency and source baseline,
not an installed-engine or GPU qualification.

The subsequent **0.6.0.dev5 installed-engine CPU gate passed** using this exact
frozen lock. Its [separate acceptance snapshot](installation/README.md) records
the 207-package installation, installed-byte/source audit and native CPU checks.
The table below continues to describe this earlier dependency/source run only;
the historical reports and accepted lock have not been replaced.

## Verified result

| Gate | Observed result |
| --- | --- |
| Public PyPI wheel resolution | 207 packages and 4,553 distribution SHA-256 hashes; every direct version pin matches |
| Dependency target | Python 3.12, Linux x86_64, manylinux/glibc 2.34 minimum |
| Fixed engine source | All 4,809 inventoried Python files matched, totaling 68,917,196 bytes |
| Fixed model metadata | Complete 19-file inventory, totaling 21,945,291,730 declared bytes; no model files downloaded |
| Installed wheel/native libraries | Not verified |
| Local model bytes, GPU execution, correctness and speed | Not verified |

The accepted run is [Phase 1 environment 47062454305](https://github.com/volcano-code/SpecPilot/actions/runs/47062454305),
at SpecPilot commit [`d0606c7`](https://github.com/volcano-code/SpecPilot/commit/d0606c7388b98c5795ce74ef191ecdcde06aa3d0).
Both jobs completed successfully. [evidence.json](evidence.json) binds the run,
jobs, original artifact identities, profile fingerprint and retained file hashes.
These are copied execution records, not independently signed attestations.

## Retained files

| Location | Contents |
| --- | --- |
| `python312/requirements.lock` | Exact resolved versions with distribution SHA-256 hashes |
| `python312/resolution.json` | Full resolver result, command, target, package graph and artifact digests |
| `python312/profile.json`, `requirements.in`, `resolver.log` | Exact candidate input and original sanitized resolver log |
| `model/` | Complete model inventory and upstream collection record |
| `source/` | Upstream collection record, checkout provenance and readable verification summary |
| `artifacts/phase1-inventories-47062454305-1.zip` | Original, byte-exact Actions ZIP, including the complete engine inventory and per-file verification results |
| `initial-blockers/` | Actual failed first-attempt reports and resolver diagnostics |

The full engine report is kept in the original ZIP to avoid several megabytes
of repeated paths in the text diff. The summary is explicitly derived from that
report; its inventory digest and source revision are unchanged. Artifact expiry
on GitHub Actions does not remove these committed copies.

## Reuse without re-resolving

Run the installed-environment check with the intended engine interpreter:

```bash
python -m specpilot phase1 check-lock \
  --manifest configs/phase1_compatibility_manifest.json \
  --lock environment/phase1/python312/requirements.lock \
  --resolution environment/phase1/python312/resolution.json \
  --output ci-results/phase1-installed-environment.json
```

This checks all locked installed versions plus Python, architecture and the
glibc minimum. It does not install packages. A development interpreter without
the engine dependency set correctly returns exit 1 even when the saved lock's
consistency checks pass. Installation must enforce the lock's hashes. Use the
[managed installer and qualification commands](../../docs/PHASE1_ENGINE_QUALIFICATION.md)
to reproduce the accepted installed layout and CPU checks; real GPU execution
remains a separate gate.

Extract the complete inventory evidence into a fresh ignored results directory:

```bash
python -m zipfile -e \
  environment/phase1/artifacts/phase1-inventories-47062454305-1.zip \
  ci-results/phase1-accepted-inventories
```

The engine inventory is then available at
`ci-results/phase1-accepted-inventories/engine/inventory.json` for `phase1 verify`.
The checked source is SGLang commit
`297e54fd105e974cdf401e5b4d20253a22c16f90`. The recorded sparse selection omits
only `multimodal_gen/.claude/skills`, a non-Python directory alias, and retains
its actual `.agents/skills` target and every inventoried Python file. The
verifier continues to reject directory symlinks. Generated wheel files,
packaging omissions and native libraries are outside this checkout's scope.

For a complete locally staged model snapshot, use `model/inventory.json` with
`phase1 verify --kind model`. Its revision is
`nvidia/Qwen3.8-27B-NVFP4@482ca0f3832238542f8f5295dde86b5f22711d80`.
This metadata snapshot does not claim the weights were downloaded or loaded.

## Updating the snapshot

A new network run produces a candidate result. It does not silently replace
this accepted lock. Review changes to the full dependency graph, profile,
source/model revisions and resulting checks before committing a replacement.
Keep failed results visible: the first run exposed an insufficient default
manylinux floor and the upstream directory alias; the next run exposed an unset
Git config key in hosted checkout. The workflow fixes preserve the exact
dependency pins and the complete Python-file inventory.

See [the environment workflow guide](../../docs/PHASE1_ENVIRONMENT.md) for the
command and evidence contracts.
