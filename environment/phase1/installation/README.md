# Accepted installed-engine CPU qualification

**0.6.0.dev5 / 2026-12-03.** The real GitHub-hosted installation and CPU-native
gate passed using the unchanged [accepted dependency lock](../python312/requirements.lock).
This establishes a reproducible installed CPU environment. GPU kernels, model
execution, MTP, memory fit and serving performance remain unverified.

## Execution and inputs

- [Engine installation run 47115527135](https://github.com/volcano-code/SpecPilot/actions/runs/47115527135), job `144285366441`, attempt 1: **success**.
- Source head: [`ee439f646055d9026c2b611358b5d20db4b9b5db`](https://github.com/volcano-code/SpecPilot/commit/ee439f646055d9026c2b611358b5d20db4b9b5db).
- Frozen lock SHA-256: `14f77d13b5a8ae3e5652a099733547f8517951ed86dbd5abf6453019bc4635b0`.
- Engine: SGLang `0.5.23`, source commit `297e54fd105e974cdf401e5b4d20253a22c16f90`.
- Target: Linux x86_64, Python 3.12, glibc >= 2.34. Installer: uv `0.13.9`; external final dependency checker: pip `26.2.2`.

[evidence.json](evidence.json) records selected results, input identities, original
report hashes and the checksum-verified Actions artifact. It is a public summary
of an observed execution, not an independently signed attestation.

## Observed results

| Gate | Actual result | Scope |
| --- | --- | --- |
| Frozen installation | All 207 packages installed with enforced hashes and wheel-only policy | No version upgrades, source builds or extra distributions |
| Dependency consistency | Initial flat uv check and final external pip check passed | Final check uses the target interpreter and approved additional site directory; checker is not added to the engine |
| Installed RECORD audit | 207/207 distributions; 77,460 hashed file entries; 10,067,579,254 bytes checked | File-entry counts may include shared paths; installed RECORD self-consistency is separate from original archive authenticity |
| Engine Python source | 4,718 files / 68,291,131 bytes matched the fixed Git inventory | 91 permitted `kernels/aot/` omissions and one separately hashed generated `_version.py`; 4,719 installed Python files total |
| Required CPU operations | All five passed: Torch matrix multiply, DLPack interoperability, tokenizer, safetensors/NumPy, SGLang import | Tiny local inputs; no model or CUDA workload |
| Native diagnostic imports | torchaudio, torchvision and FlashInfer passed | SGLang Kernel deferred only for the separately evidenced missing `libcuda.so.1` |
| Combined native suite | Nine completed: eight passed, one `hardware_blocked`, zero unexplained blockers | `cpu_passed_hardware_pending`; `all_native_imports_passed=false` |
| Probe isolation | Separate OS network namespace and intended interpreter verified | Hosted probe step only; the reusable Python audit hook is not an OS sandbox |
| Observed owned storage | Peak 10,398,941,184 allocated bytes, below the 16 GiB bound | Cache hardlinks counted once; an observed installation bound, not a model-memory estimate |

The generated engine file is explicitly outside Git-source verification. The 207
unhashed RECORD entries are the distributions' generated RECORD-self entries;
hashed payloads still require matching digest and size. Installation timing in
the machine-readable summary is workflow timing, not inference performance.

## Upstream wheel collision resolved without rewriting RECORD

The first real full installation exposed two different upstream
`build_backend.py` files at the same top-level path: FlashInfer `0.7.2` and
torch-c-dlpack-ext `0.1.5`. Their original wheels and RECORDs were internally
valid, but a flat installation overwrote one payload. The byte audit caught
the collision after dependency metadata checks had passed.

The managed installer applies an explicit version/hash-bound layout: the entire
small DLPack distribution, its own backend and unchanged RECORD move together
to a dedicated site directory. FlashInfer's exact original backend is restored
from this installation's private wheel cache. A path-only `.pth` entry enables
the additional site; package versions and the dependency graph stay unchanged.
All 207 distributions then pass the byte audit, and the added DLPack CPU probe
verifies that the relocated package actually imports and interoperates.

Use the [managed installation procedure](../../../docs/PHASE1_ENGINE_QUALIFICATION.md)
to recreate this layout. uv `0.13.9` does not discover the added `.pth` site for
its own check/list/sync operations. Re-syncing the finished environment can
reinstall a duplicate and recreate the collision. The final pinned external
pip check sees the effective interpreter paths and does not add a 208th package.
`phase1 check-lock` and `phase1 audit-install` provide read-only checks afterward.

The [initial blocker summaries](initial-blockers/packaging-driver/README.md)
retain the failure, wheel identities and investigation. Historical failed runs
remain failures; the stricter current missing-driver classifier does not rewrite
their outcome.

## Software regression and fresh resolution

[CPU contracts run 47115527261](https://github.com/volcano-code/SpecPilot/actions/runs/47115527261)
passed on Python 3.11.18 and 3.12.16 at the same head. Each interpreter passed
721 tests with zero failures, errors or skips, 28 CLI scenarios and all 12
installed SpecPilot-wheel checks. All 42 packaged source/license files matched.
The [public CPU summary](cpu-contracts.json) distinguishes the PR source head
from its actual merge checkout and records the verified artifact hashes.
These lightweight software checks are separate from the engine installation.

[Fresh environment run 47115527110](https://github.com/volcano-code/SpecPilot/actions/runs/47115527110)
also succeeded. Re-resolution selected FastAPI `0.165.1` instead of frozen
`0.165.0`; the other 206 packages and both canonical upstream inventories were
unchanged. The new lock is a candidate only. The accepted installation used
the original frozen lock, whose bytes remain unchanged.

## Retention and remaining acceptance

The original installation artifact is
[`phase1-installed-engine-47115527135-1`](https://github.com/volcano-code/SpecPilot/actions/runs/47115527135/artifacts/15724746914),
708,955 bytes, SHA-256
`f5d52bc49dcf23189a0f90917b01e6bb6120be5f56957325dfe7b2e467e6d96e`.
It was downloaded and checksum-verified before selecting these public facts.
Complete runtime reports and logs remain in Actions with 30-day retention.
Host paths, environment context and raw runtime logs are not copied into this
public snapshot. The committed summary and hashes survive artifact expiry;
hashes alone cannot recover or re-inspect an expired original artifact.

The next hardware gate is a fresh disk/glibc/driver inspection, complete model
snapshot staging and byte verification under `/data/SpecPilot_Development`,
then RTX 5090 D Target-only inference with retained execution and memory evidence.
MTP follows that baseline with separate correctness and memory checks.
No model weights were downloaded in this cloud stage. GPU execution,
performance and deployment readiness flags remain false.
