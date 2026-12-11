# Phase 1 — installed engine qualification

## Purpose and acceptance

A resolver can produce a consistent dependency graph while the actual environment
still fails to install, contains incompatible native libraries, or differs from
the reviewed source. This gate installs the accepted 207-package Python 3.12
lock on a GitHub-hosted Ubuntu 24.04 runner and records those separate outcomes.
It is the next step after the [accepted dependency/source baseline](../environment/phase1/README.md).

**Accepted execution:** [run 47115527135](https://github.com/volcano-code/SpecPilot/actions/runs/47115527135)
passed on 2026-12-03. Its [public evidence snapshot](../environment/phase1/installation/README.md)
records all 207 installed packages, 77,460 hashed RECORD entries, 4,718
Git-matching packaged Python files, eight passed native probes and one
missing-driver diagnostic. This qualifies the installed CPU environment only.

The **Phase 1 engine installation** workflow runs independently of the small
Python 3.11/3.12 software regression matrix. It installs engine wheels, including
CUDA runtime dependencies, but does not download model weights, start a serving
endpoint, or request a CUDA-kernel workload. No paid GPU runner is required.

| Check | Required result | Evidence boundary |
| --- | --- | --- |
| Frozen input/host | Profile, resolver record and lock bind; Python 3.12, Linux x86_64, glibc >= 2.34 | The committed snapshot is the reviewed baseline, not an independent signature |
| Installation | Wheel-only hash-locked sync, dependency check, exact versions and no extra distributions | Observed installer execution, not native ABI compatibility |
| Installed RECORD | Every locked distribution's hashed files match its RECORD | Self-consistency of installed metadata and bytes; not independent archive attestation |
| Engine Python source | All non-excluded reference files match Git blob identity; generated file is separately reported | Version-bound Python packaging scope, not all native libraries or all Git files |
| Required CPU operations | Torch matrix multiplication, local tokenizer encoding, safetensors round trip, SGLang package import, DLPack CPU interoperability | No model inference or GPU correctness claim |
| Native diagnostics | Import succeeds or a narrowly recognized missing-driver/device condition is recorded | An ABI error, missing dependency, crash, timeout or guarded operation blocks qualification |
| Network isolation | Parent and all probe reports identify a different network namespace and the intended interpreter | Applies to the hosted native-probe step; the reusable Python API alone is not an OS sandbox |

An accepted CPU result still leaves model bytes, SM120 kernels, NVFP4 execution,
MTP correctness, memory fit and performance unqualified. The normal CPU workflow
continues to use lightweight fixtures and never installs the engine.

## Installation into a new owned environment

```bash
python -m specpilot phase1 install \
  --manifest configs/phase1_compatibility_manifest.json \
  --lock environment/phase1/python312/requirements.lock \
  --resolution environment/phase1/python312/resolution.json \
  --python /path/to/python3.12 --uv /path/to/uv \
  --checker-python /path/to/controller-with-pip/bin/python \
  --timeout 1800 --min-start-free-gib 10 --min-free-gib 2 \
  --max-storage-gib 16 --output ci-results/engine-install
```

The standalone equivalent is `scripts/install_phase1_environment.py` with
`--output-dir`. The selected Python, uv and controller with pip must already
exist. GitHub pins uv to 0.13.9 and the external checker to pip 26.2.2. The
checker is outside the engine environment; pip is never seeded as an extra
engine distribution. The output must not exist; the installer never reuses an existing
environment. Successful and failed runs retain `install.json`, exact input
copies, bounded stage logs, the interpreter inspections and `env/bin/python`.

The installer first inspects the selected interpreter, then creates an unseeded
venv without system site packages. It uses `uv pip sync --require-hashes`,
wheel-only/no-build policy, explicit public PyPI and the accepted manylinux
platform. No manifest pin is upgraded automatically. Private uv/cache/temp
directories share the environment's filesystem; cache hardlinks are counted
once when measuring allocated storage. Credentials, proxy/index overrides and
user Python paths are not inherited by installer children.

Initial free-space, ongoing reserve, owned physical allocation and individual
file limits are separate. Defaults are 10 GiB initial free space, 2 GiB reserve,
16 GiB owned allocation and 4 GiB per file. The storage check polls, so these
are observed bounds rather than an operating-system quota. Actual free space
must be measured; runner advertising is not a capacity guarantee. A total
deadline and the existing owned-session supervisor bound child execution and
clean up workers on timeout or signals. Logs and failure reports are retained.

The installer runs `uv pip check` on the initial flat installation, applies the
explicit package layout described below, and checks the effective environment
using the external controller's `pip --python TARGET check`. It then inspects
every installed distribution in the main and approved additional site directory
using the new interpreter. Exact package names/versions, no duplicates/extras,
the expected venv prefix and disabled user site are required. `passed=true`
at this stage means installation, layout and metadata checks passed only.

## Preserve both wheels when a top-level path collides

The first real installation passed dependency metadata checks but failed its
byte audit. Two unchanged official wheels install different files at the same
top-level path:

| Distribution | `build_backend.py` bytes | File SHA-256 |
| --- | ---: | --- |
| `flashinfer-python==0.7.2` | 48,458 | `54a69428da79de604d4b7d21d96cfa7574ca37c48191bcd391669af5cb28b20d` |
| `torch-c-dlpack-ext==0.1.5` | 3,802 | `59480145c7bb8be2bb86d4dda092763953d22d550056ff03bfe704b5af204f89` |

Both original wheel archives match the frozen lock; their own RECORDs are
internally correct. A flat installation overwrote the FlashInfer file. Full
source/member evidence is retained with the [failed run](../environment/phase1/installation/initial-blockers/packaging-driver/README.md).

The installer applies a narrowly bound layout policy for these versions and
file hashes. It places the complete small DLPack distribution, its unchanged
RECORD and its own backend file into a dedicated site directory at the same
depth as the main `site-packages`. It restores FlashInfer's exact original
backend bytes from this installation's private uv cache and adds a path-only
`.pth` entry. The extension's package-relative native-library paths are
preserved. No dependency version or original RECORD is rewritten; the final
byte audit still requires every locked distribution to pass.

The layout report retains the planned/moved paths, metadata and RECORD hashes,
approved extra site path and `.pth` identity. Unknown versions, unexpected files,
changed inputs, pre-existing destinations and unsafe paths block the operation.
Failed attempts remain unqualified and retain their evidence.

**Use the managed installer to recreate this environment.** uv 0.13.9's
`pip check/list/sync` does not follow the added path-only `.pth` directory.
Running a new full sync against the finished environment can reinstall a second
copy and recreate the collision. This is why the flat uv dependency check is
recorded before layout, and the final check uses pinned external pip against
the target interpreter's actual import paths. The checker does not add pip to
the 207-package engine. `phase1 check-lock` and `phase1 audit-install` remain
the read-only checks for the completed managed layout.

## Audit the environment with its interpreter

The hosted job verifies the SHA-256 of the committed source-evidence ZIP,
extracts its single `engine/inventory.json` entry within a metadata size budget,
and checks the canonical inventory digest and profile binding. It never replaces
the reference with a newly generated inventory of the installed files.

```bash
ci-results/engine-install/env/bin/python -I -B \
  scripts/audit_phase1_wheels.py \
  --manifest configs/phase1_compatibility_manifest.json \
  --lock environment/phase1/python312/requirements.lock \
  --engine-inventory /path/to/accepted-engine-inventory.json \
  --timeout 600 --output ci-results/installed-audit.json
```

`specpilot phase1 audit-install` exposes the same operation when SpecPilot is
available to that interpreter. The standalone script needs no additional
SpecPilot distribution in the engine venv and preserves its exact package set.
The report path must be outside the audited interpreter prefix and must not
overwrite any input, including an existing hardlink to that input.

RECORD entries are streamed and checked for size and SHA256/384/512, with time,
file-count and total-byte limits. Missing files, duplicate records, malformed
digests, path escape, non-regular files and observable mutations block the gate.
Legitimate console-script paths such as `../../../bin/...` are accepted only
when their resolved target stays within the same interpreter prefix. Generated
unhashed metadata is narrowly distinguished from hashed installed payloads.

For SGLang **0.5.23 / 297e54fd105e974cdf401e5b4d20253a22c16f90**, the reviewed
packaging policy permits omitted `kernels/aot/` source and generated `_version.py`.
The actual wheel comparison found 91 omitted AOT Python files, 4,718 matching
reference files and one generated Python file. The audit reports the complete
omission list, actual coverage and generated file hash. It rejects unexplained
missing, changed, extra or unrecorded Python files. Unknown engine revisions
must receive an explicit policy review; these exceptions are not inferred from
whatever a package happens to contain.

Local RECORD metadata can be changed together with its files. Thus
`record_consistency_verified` does not mean independently verified wheel origin.
The Git inventory provides a distinct byte reference for the engine's Python
scope; native libraries are still checked against their installed RECORD only.
The installation report separately records hash enforcement by uv. No one
report silently promotes those observations into a signed attestation.

## CPU native operations and driver diagnostics

```bash
python -m specpilot phase1 native-probe \
  --python /absolute/path/to/engine-install/env/bin/python \
  --timeout 600 --per-probe-timeout 90 \
  --output ci-results/native-probes
```

The fixed nine-probe suite runs each check in its own owned child process. Its
five required CPU checks use tiny local data. The DLPack check explicitly imports
the isolated distribution and records its origin before testing a CPU round trip.
Four diagnostic imports cover torchaudio,
torchvision, sgl_kernel and FlashInfer. A specific missing GPU driver/library or
device can produce `hardware_blocked`; generic ImportError, undefined symbol,
unsupported operation, crash or timeout cannot be converted to a passing skip.
If required CPU checks pass and all diagnostics pass or are hardware-blocked,
the suite can report `cpu_passed_hardware_pending`. GPU readiness remains false.

SGLang Kernel 0.4.10 aggregates several loader failures into a new ImportError.
Its narrowly bound missing-driver classification requires the exact loader
source hash, package origin and version, expected candidate paths, an independent
`libcuda.so.1` load failure and the complete known aggregate error. An additional
ABI error or missing non-driver dependency still blocks the probe. Historical
reports lacking this extra evidence are not retrospectively marked as passed.

Children disable bytecode writes and use fresh cache directories, bounded
stdout/stderr/result channels and deadlines. A dedicated result pipe prevents
library stdout from impersonating a successful report. The Python audit hook
blocks Python network calls and build/subprocess operations, except fixed
read-only loader discovery commands. It is installed before `site.main()` and
therefore covers site startup hooks as well. Venv identity is recorded after
site initialization.

The hosted workflow additionally creates an OS network namespace with
`unshare --net`, drops to the runner UID/GID before executing the probe script,
and checks the observed namespace identities and interpreter prefixes. The
Python API's audit hook alone cannot isolate native C network activity; the
workflow records OS isolation in a separate `network-isolation.json` report.

## Retained evidence and next hardware gate

Actions uploads reports, exact inputs, inventory provenance and bounded logs
for 30 days, including on failure. The venv, downloaded wheels and private
caches are never uploaded. Selected public acceptance facts, package hashes
and check counts are committed as a reviewed snapshot. Host paths, environment
context and raw runtime logs remain in the Actions artifact and are not copied
to the public source repository. A failing installation, audit or
non-hardware native check fails the job rather than being masked by artifact
upload or summary steps.

With this cloud gate passed, the next hardware task is to inspect current
local disk/glibc/driver conditions, stage the immutable model snapshot under
`/data/SpecPilot_Development`, verify all model bytes, and execute the modern
Target-only adapter on the RTX 5090 D. No previous CPU or metadata result can
substitute for that hardware evidence. MTP follows a successful target-only
baseline and its correctness/memory checks.
