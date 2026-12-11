## Problem and resulting behavior

Describe the concrete problem, what changes, and what users can now do.

## Validation

- Commands and actual results:
- CPU, localhost fixture, or real GPU evidence:
- Runtime/model revisions and hardware (when relevant):

Link current CI artifacts. Historical release reports and CPU fixtures are not GPU
measurements. A compatibility manifest passing validation does not mean its
runtime has passed the hardware gate.

## Compatibility and operational impact

Describe configuration/schema changes, supported actions, rollback, and any
remaining blockers. Keep upstream contributions separate from SpecPilot changes.

For GPU workflow changes, confirm that self-hosted execution remains manual,
limited to the trusted default branch, and guarded by the `specpilot-gpu`
environment. Never execute arbitrary pull-request code on that runner.
