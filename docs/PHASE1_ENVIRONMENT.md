# Phase 1 — dependency locks and source/model inventories

## Purpose

A candidate manifest contains a few direct version pins. It is insufficient to
recreate the complete engine environment or establish which model files will be
loaded. This increment adds three separate checks:

1. Resolve a complete, target-specific wheel dependency graph with SHA-256 hashes.
2. Compare every locked distribution with the current interpreter's installed metadata.
3. Compare local source/model bytes with a complete inventory for an immutable upstream revision.

The normal CPU workflow remains offline with respect to engines and models.
The separate **Phase 1 environment** workflow uses public package/metadata APIs
on GitHub-hosted Ubuntu 24.04. It targets **Linux x86_64 / Python 3.12 / glibc
2.34 or newer** for the first engine lock. The resolver explicitly selects
`x86_64-manylinux_2_34`: the generic GNU/Linux target in uv uses an older
manylinux compatibility floor and cannot select the pinned SGLang wheel.
Python 3.11 remains part of software regression, without a claim that a 3.12
lock qualifies 3.11 binary dependencies. The local host's libc must be checked
before installation; the GPU driver version does not establish libc compatibility.

## Resolve, preserve and inspect the environment

The resolver is an existing `uv` executable, pinned to 0.13.9 in the cloud workflow.
It uses public PyPI, accepts wheel distributions only, disables project/config
and credential discovery, and writes into new private scratch/cache directories.
It does not modify HOME, use the user's global cache, install the engine, or run
build backends. Registry metadata fallback may download a distribution to inspect
it; this is bounded separately from any installation.

```bash
# Network operation: resolve dependencies, never install them.
python -m specpilot phase1 resolve \
  --manifest configs/phase1_compatibility_manifest.json \
  --python-version 3.12 --timeout 600 \
  --output ci-results/phase1-resolution

# Later, run this with the interpreter that contains the installed engine.
# Missing or different distributions return exit 1 and a mismatch report.
python -m specpilot phase1 check-lock \
  --manifest configs/phase1_compatibility_manifest.json \
  --lock ci-results/phase1-resolution/requirements.lock \
  --resolution ci-results/phase1-resolution/resolution.json \
  --output ci-results/installed-lock-check.json
```

Resolution outputs include `requirements.in`, `requirements.lock` on success,
`profile.json`, `resolution.json` and sanitized `resolver.log`. Failed attempts
retain their reason and any unverified candidate output, with no usable-lock
claim. The output directory must be new. The resolver has total time, output,
cache and individual-file limits; exceeding a limit blocks the gate. SIGINT and
SIGTERM stop the supervised resolver and preserve an interrupted report.

No dependency is silently changed to make resolution succeed. In particular,
PEP 440 matching can select a wheel version with a local suffix such as `+cu130`.
The full resolved version is recorded. If it differs from the manifest's exact
version string, readiness remains blocked until the profile is deliberately
reviewed and updated. The reported graph is the **published wheel's dependency
metadata**, not proof that a wheel equals every file in the engine Git commit.

The offline installed check first binds the lock bytes, saved resolver record,
original direct requirements, profile fingerprint and command policy. It then
compares **all** locked distribution versions, Python version, target platform
and the glibc minimum. Older or unrecognized libc versions block the check.
A copied JSON `passed` flag alone cannot satisfy these checks. The checker does
not import torch/SGLang or load native libraries, and cannot authenticate a
caller-supplied execution report independently; use reviewed CI artifacts or a
reviewed repository snapshot as the provenance source.

The separate [installed-engine qualification workflow](PHASE1_ENGINE_QUALIFICATION.md)
installs the accepted lock with enforced hashes, checks installed bytes and runs
CPU native probes. Installation, native-library loading and GPU execution remain
separate gates; the resolution workflow itself does not perform them.

## Collect authoritative file metadata

The collector reads public HTTPS APIs at the full revisions in the profile.
It refuses redirects, incomplete/truncated trees, unexpected pagination targets,
duplicate paths and malformed digests. Reports retain response URL/digest/size
and a deterministic digest of the completed inventory.

Local collection is anonymous by default and never discovers stored credentials.
The hosted engine-collection step explicitly selects
`--github-token-env SPECPILOT_GITHUB_TOKEN`, supplied by that step's existing
`contents: read` GitHub job token. The token is sent only to `api.github.com`;
it is never sent to Hugging Face, stored in evidence, or inherited by other
steps through this option. An explicitly selected missing or empty token blocks
before a request. This addresses the anonymous GitHub API HTTP 403 observed
during cloud validation without weakening the metadata or file checks.

```bash
python scripts/collect_phase1_inventory.py \
  --manifest configs/phase1_compatibility_manifest.json \
  --kind engine --output-dir ci-results/engine-inventory

python scripts/collect_phase1_inventory.py \
  --manifest configs/phase1_compatibility_manifest.json \
  --kind model --output-dir ci-results/model-inventory
```

Each command writes `collection.json` and, only after complete collection,
`inventory.json`. These commands download metadata, never model weights or source
file bodies. The separate workflow checkout step retrieves source code for the
actual source-byte comparison.

| Inventory | Metadata origin | Digest and scope |
| --- | --- | --- |
| Engine | GitHub commit and recursive `python/sglang` Git tree | Every tracked `.py` file; Git blob SHA-1 with its object header |
| Model | Hugging Face revision identity and every recursive tree page | Every repository file; ordinary Git blob SHA-1 or actual LFS payload SHA-256 and byte size |

An LFS pointer's Git hash is not the model weight's content hash. The collector
uses the original payload size and SHA-256 for LFS files. Model metadata collection
alone does not verify any locally staged weight file.

### Source checkout versus installed wheel

The pinned SGLang [pyproject](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/pyproject.toml)
excludes `kernels/aot/**` from packaging and generates `_version.py` during the
build. Therefore the complete Git Python inventory describes a **source checkout**.
It must not be treated as automatic installed-wheel equivalence. The verifier
will block if files are omitted, changed, or added within its Python scope.
Native libraries and other non-Python package data are outside that scope.

The immutable upstream tree contains the directory alias
`multimodal_gen/.claude/skills -> ../.agents/skills`. The cloud workflow uses
non-cone sparse checkout to omit only this non-Python alias, while retaining
the real `.agents/skills` tree and every inventoried Python file. This does not
relax the verifier's rejection of directory symlinks. `checkout-provenance.json`
records the actual commit and checkout selection. The resulting verification
applies to the complete tracked Python-file inventory, not all non-Python
content or a complete installed distribution.

## Verify actual local bytes

```bash
# Example: the Python package directory inside an exact source checkout.
python -m specpilot phase1 verify --kind engine \
  --manifest configs/phase1_compatibility_manifest.json \
  --inventory ci-results/engine-inventory/inventory.json \
  --root /path/to/pinned-sglang/python/sglang \
  --output ci-results/engine-source-verification.json

# Later: a complete locally staged model snapshot, including repository metadata.
python -m specpilot phase1 verify --kind model \
  --manifest configs/phase1_compatibility_manifest.json \
  --inventory ci-results/model-inventory/inventory.json \
  --root /data/SpecPilot_Development/models/qwen38-nvfp4 \
  --timeout 3600 --output ci-results/model-byte-verification.json
```

The verifier is read-only; its optional report must be outside the verified root
and must not overwrite input metadata. Files are streamed in 1 MiB chunks. It
checks regular-file type, size and digest, and rechecks inode, timestamps, symlink
targets and file sets to detect changes during inspection. Ordinary HF cache file
symlinks are supported. Directory symlinks are rejected. Extra engine `.py` files
or extra model snapshot files block verification; model download bookkeeping
under `.cache/huggingface` and standard `__pycache__/*.pyc` files are out of scope.

The deadline is checked between file operations and reads. It does not guarantee
interruption of a stalled network filesystem, nor prevent a file being modified
after the check finishes. Inventory origin is declared metadata, not a signature;
a modified inventory can only establish agreement with that modified inventory.

## Evidence interpretation

| Result | What it establishes | What remains unverified |
| --- | --- | --- |
| `resolution_verified` | A real resolver completed and produced a valid hashed graph | Installation, source equivalence and GPU compatibility |
| `dependency_lock_verified` from resolution | That graph also matches every exact candidate version pin | Installed environment and native library behavior |
| `lock_consistency_verified` | Saved report, lock and profile agree structurally and by digest | Independent authenticity of the saved execution report |
| `installed_environment_verified` | All locked distribution versions and target interpreter/platform match | Installed file integrity or executable behavior |
| `source_scope_verified` | All inventoried Python source bytes match; no extra Python files | Native libraries, generated-wheel equivalence or later mutations |
| `model_snapshot_files_verified` | All inventoried snapshot file bytes match | Model execution, correctness or performance |

These commands leave model-execution, GPU-execution and performance flags false.
The modern HTTP adapter continues to report its own evidence separately; a
successful metadata or lock check does not automatically promote an HTTP smoke
into a qualified GPU run.

## Cloud evidence and remaining gates

The **CPU contracts** workflow tests the parser, hashing, failure handling,
subprocess cleanup and CLI with explicitly labelled fixtures on Python 3.11/3.12.
The **Phase 1 environment** workflow performs actual public-registry resolution,
actual upstream metadata reads, and a byte comparison against the pinned source
checkout. It retains evidence even when resolution or metadata collection fails.
A blocked network/dependency gate is reported as a failed job, not relabelled as
successful environment qualification.

The accepted [2026-12-03 evidence snapshot](../environment/phase1/README.md)
preserves the result of [run 47062454305](https://github.com/volcano-code/SpecPilot/actions/runs/47062454305):
207 resolved packages with 4,553 distribution hashes, all 4,809 inventoried
engine Python files verified, and complete 19-file model metadata collected.
Both environment jobs passed. Full original source/model evidence, the resolver
record and the usable lock are committed so Actions artifact expiry does not
erase the accepted baseline. Earlier blocked attempts are retained and explained.

The subsequent [installed-engine CPU acceptance](../environment/phase1/installation/README.md)
passed with the unchanged frozen lock: 207 installed packages, 77,460 hashed
RECORD entries, 4,718 Git-matching packaged Python files, eight successful native
probes and one narrowly identified missing-driver diagnostic. A fresh resolver
run observed FastAPI 0.165.1 instead of the frozen 0.165.0; this candidate was
recorded separately and did not replace the accepted installation input.

Remaining gates are complete local model-byte verification, driver-dependent
native/CUDA execution, and real RTX 5090 D Target-only inference before MTP
correctness and memory qualification. Installed RECORD consistency does not
independently attest original wheel archives or establish GPU compatibility.
