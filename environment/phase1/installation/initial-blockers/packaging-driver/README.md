# Original wheel packaging conflict

`packaging-conflict.json` records a read-only investigation of the failing file
audit in [run 47109641160](https://github.com/volcano-code/SpecPilot/actions/runs/47109641160).
The original result remains a failure: 206 of 207 installed distributions
passed, and FlashInfer's `build_backend.py` differed from its RECORD entry.

## Verified cause

The two public wheels were downloaded into memory and their complete SHA256
digests matched the committed `requirements.lock`. Every non-directory archive
member was checked against the wheel's own RECORD, including its content hash
and size. There were no missing, extra or mismatching members:

| Distribution | Wheel bytes | Hashed members | Hashed uncompressed bytes |
| --- | ---: | ---: | ---: |
| flashinfer-python 0.7.2 | 65,195,219 | 10,341 | 451,478,252 |
| torch-c-dlpack-ext 0.1.5, CPython 3.12 Linux x86_64 | 897,846 | 20 | 2,208,242 |

Both wheels install a different file named `build_backend.py` at the root of
site-packages. FlashInfer's member contains 48,458 bytes; the DLPack extension's
contains 3,802. Their exact hashes, original RECORD rows and public download
URLs are in the JSON report. Each wheel is internally consistent, but those two
different contents cannot simultaneously occupy one physical path.

The failed CI audit passed the DLPack distribution and found exactly one
FlashInfer size mismatch at this path. This supports the inference that the
DLPack member won the installation collision. The original CI report did not
retain a separate hash of the overwritten path, so this is identified as an
inference rather than a new observation of that runner's filesystem.

## Runtime scope and release status

All 3,378 shipped FlashInfer Python files and all three DLPack wheel Python files
parsed successfully. Static AST inspection found no direct or literal dynamic
imports of `build_backend`. FlashInfer mentions it in build-related comments or
messages. Static inspection does not prove the absence of computed imports.

The DLPack package imports its `core` module. That module selects native
libraries relative to its own package directory, or returns early if Torch
already supplies the C DLPack exchange API. Its wheel has no console entry
points or `.data` installation scheme members. This makes the smaller DLPack
wheel a plausible candidate for a separately validated site directory while
retaining all its original payload bytes and RECORD.

The version-specific PyPI metadata also declares this package as a dependency
of Quack and, for Python below 3.14, TileLang. Removing it would leave declared
dependencies unsatisfied. At the UTC observation time recorded in the JSON,
[PyPI](https://pypi.org/project/torch-c-dlpack-ext/) still exposed 0.1.5 as its
latest release; no newer published correction was available.

## Remediation boundary

Keep the original failed CI evidence. Do not omit the conflicting entry, edit
its expected hash, or relabel a modified wheel as the original distribution.
An isolated directory requires explicit validation of all 207 distributions,
dependency checks over the effective import paths, runtime import locations,
and each distribution's intact RECORD. Installer visibility of a `.pth` path
must be tested; ordinary package-manager operations must not silently reinstall
the isolated package into the conflicting root.

An upstream packaging correction is the longer-term solution. A downstream
repacked wheel would instead be a separate derived artifact requiring a new
identity, hash lock and recorded transformation. This investigation made no
such changes, installed no package, imported no engine, and retained no wheel
archive or model weights. Archive hash agreement is not an independent build
attestation or GPU qualification.
