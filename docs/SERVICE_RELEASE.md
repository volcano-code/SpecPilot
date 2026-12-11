# Comparison-bound configuration release and recovery

Dev14 turns an accepted application comparison into an explicit, bounded
configuration rollout. It verifies a working baseline, attempts a candidate,
and restores the prepared baseline if the candidate fails its checks after the
deployment operation has ended. If an activation's completion cannot be
established, the deployment remains unresolved rather than racing another
mutation. A restore
is successful only after new deployment observations and actual application
requests pass. Sending a restart command alone is insufficient.

This increment releases **admission configuration changes within the same
source and image identity**. It does not infer that another image, engine,
model, credential set or upstream endpoint has passed the comparison. The
public candidate is reviewable without exposing those private inputs.

## Product use

The intended operator workflow is to compare two bounded gateway policies on a
fixed workload, retain all offered outcomes, review the resulting candidate,
and run it through an owned deployment adapter. This makes a configuration
change traceable from its experiment to observed rollout and recovery. It also
distinguishes a rejected candidate that was successfully restored from a
failed restoration requiring operator action.

The reusable Python controller owns comparison validation, transition order,
deadlines, authenticated status checks and application probes. Its adapter owns
the narrowly defined deployment operations. The supplied hosted adapter uses
the existing immutable Compose stack; manifests do not contain executable
commands, shell fragments or dynamic plugin names.

## What is bound

| Material | Retained information | Scope |
| --- | --- | --- |
| Accepted comparison | Sealed comparison identity and independently recomputed pass, baseline qualification, complete slots and numeric policies | The observed application protocol; a saved `report.json` cannot substitute for source evidence |
| Candidate | Source commit/tree, actual image ID, opaque candidate/configuration identities and execution limits | One source/image and two admission policies |
| Private bindings | Exact baseline/candidate configuration snapshots and the mapping to comparison deployments | Private directory; endpoints, model aliases, credentials and private configuration digests are excluded from public evidence |
| Deployment observations | Actual container/image identity, read-only configuration mount checks and authenticated process-lifetime identity | Observations made by the executing adapter/controller |
| Application probes | Frozen body-free schedule, real client journals and delivery outcomes | Every planned tenant probe, including failures and missing outcomes |
| Rollout evidence | Action intent, ordered observations, bounded per-stage evidence and integrity seal | Read-only outcome reconstruction |

Content hashes establish local byte consistency. Container inspection and HTTP
status establish observations made by this execution. They are not signed
provenance, remote attestation, a trusted builder certificate or proof that an
arbitrary supplied comparison came from an independent operator. Private
comparison receipts must originate from the owned execution that observed the
deployments. The hosted protocol produces and consumes them in one execution.

## State and failure handling

```mermaid
flowchart TD
  A[Prepared candidate] --> B[Verify baseline and probes]
  B -->|Pass| C[Persist candidate switch intent]
  B -->|Fail| H[Stop before candidate switch]
  C --> D[Switch and verify candidate]
  D -->|Pass| E[Promoted]
  D -->|Failure after operation ended| F[Attempt baseline restore]
  D -->|Operation completion unknown| I[Unresolved restoration]
  F -->|Observed probes pass| G[Baseline restored]
  F -->|Missing or failed verification| I[Unresolved restoration]
```

The baseline, candidate and restored baseline each require the expected image
and immutable private configuration, authenticated running/idle state, the
expected admission policy and actual per-tenant streaming requests. A process
identity must remain stable through its probe. Switching deployments must
produce fresh identities. An admission-ready endpoint alone cannot prove that
the upstream can complete a request.

The canary workload is a small, predeclared availability/SLO probe. It does not
repeat the statistical comparison and does not estimate production capacity.
Every attempted stage keeps its planned requests in `canary_offered`, including
stages that fail before HTTP begins. `canary_observed_offered` counts retained
replayed reports, while `canary_missing` exposes the difference. For example,
baseline success, candidate failure before its probe, and successful restoration
with two requests per stage yield six planned, four observed, two missing and
four completed requests. Recovery does not erase the failed candidate's demand.
In this single-gateway adapter, replacement can cause an interruption; it is
not percentage-based traffic splitting, blue/green routing or a zero-downtime
deployment guarantee.

There is at most one candidate attempt and one automatic restore attempt per
execution. Both use finite limits. A failed or interrupted baseline check does
not authorize the candidate switch. A candidate failure is retained even when
the baseline is restored successfully. An unresolved restore remains a failed
release. Process termination or host loss can leave incomplete intent/evidence;
the controller does not claim unattended recovery after its own death.

Activation adapters must settle their owned mutation work before allowing
restoration. An ordinary activation timeout/error leaves settlement unknown and
the result unresolved. A trusted adapter can explicitly report a settled failure
only after draining its bounded work. This prevents a late candidate switch from
overwriting a restored baseline. The fixed Compose adapter serializes these
operations, waits for its worker after cancellation, and refuses another automatic
mutation if a Docker operation's completion remains uncertain.

Candidates carry a finite validity period, one day by default. Execution checks
the expiry before the candidate switch and during candidate verification; an
already necessary restore has its own time budget. Historical replay checks
validity at the recorded execution start rather than rejecting old evidence
because the candidate has since expired.

The local ownership lock covers one operator-owned private binding directory;
it is not an endpoint-wide or distributed deployment lock. Adapter ownership
must therefore also prevent unrelated operators from changing the same stack.
The controller enforces cooperative timeouts, while adapters bound and drain
their owned work. Historical replay validates outcomes and intent order; it
does not independently prove elapsed wall-clock or monotonic execution budgets.

## Commands

All three CLI commands are available without the optional HTTP dependencies.
They prepare or inspect evidence and do not start a deployment.

```bash
python -m specpilot service release prepare \
  --comparison-dir /path/to/completed-comparison \
  --baseline-config /private/baseline.json \
  --candidate-config /private/candidate.json \
  --deployments /private/observed-comparison-deployments.json \
  --source-commit "$SP_SOURCE_COMMIT" \
  --source-tree "$SP_SOURCE_TREE" \
  --image-id "$SP_IMAGE_ID" \
  --output-dir /path/to/new-release-candidate \
  --private-dir /private/new-release-bindings

python -m specpilot service release validate \
  --release-dir /path/to/new-release-candidate \
  --comparison-dir /path/to/completed-comparison \
  --private-dir /private/new-release-bindings

python -m specpilot service release report \
  --run-dir /path/to/completed-release-run
```

`--deployments` contains the observed receipts produced by the comparison
adapter. It is not a manually invented template that turns an unobserved
deployment into accepted evidence. `--limits` optionally supplies a strict,
bounded JSON execution policy. Preparation requires new, separate public and
private directories and preserves existing inputs. Omitting `--private-dir`
from validation checks the public contract and comparison only.

`prepare` exits 0 only after preparation succeeds. `validate` exits 0 only when
the candidate remains eligible. `report` exits 0 only for an observed promotion;
a successfully restored rejected candidate still exits 1. Invalid or incomplete
evidence and operational input errors exit 2. These distinctions prevent a
successful cleanup from being treated as a successful rollout.

`report` independently reconstructs rollout outcomes and probes from the sealed
run. It identifies the original comparison by its immutable seal; requalifying
that comparison requires `validate` with the retained comparison directory.

## Python integration

`specpilot.service_release` exposes:

```python
prepare_service_release(
    comparison_dir,
    output_dir,
    private_dir=private_dir,
    configs={"baseline": baseline_path, "candidate": candidate_path},
    source={"git_commit": source_commit, "git_tree": source_tree},
    image_id=image_id,
    deployments=observed_comparison_deployments,
)

validate_service_release(release_dir, comparison_dir, private_dir=private_dir)

await run_service_release(
    release_dir,
    comparison_dir,
    private_dir=private_dir,
    plan=private_probe_plan,
    connection=private_connection,
    output_dir=new_run_dir,
    activate=activate_owned_deployment,
    inspect_deployment=inspect_owned_deployment,
)

replay_service_release(completed_run_dir)
```

The trusted adapter implements the fixed activation/inspection callbacks and
retains ownership of its containers. It must use the supplied immutable
configuration snapshot, bounded subprocess/transport operations and exact
resource ownership. The controller performs its own status requests and runs
the real application probe; a callback cannot substitute a `passed: true`
result for those observations. Fixture-only hooks support fault injection and
additional evidence reconciliation in the acceptance protocol.

Private request contents and credentials are provided at execution time. The
public probe schedule uses generated tenant/request identities and numeric
limits. Public evidence never includes model aliases, prompts, responses,
private endpoints, key material or private payload hashes.

## Hosted acceptance

Run the fixed protocol on a Linux Docker host with the service extra installed:

```bash
python scripts/validate_service_release.py \
  --output-dir ci-results/service-release-local

python scripts/validate_service_release.py \
  --verify-artifacts ci-results/service-release-local
```

The `service-release.yml` workflow builds the actual source once, starts the
TLS/Prometheus/Grafana stack and performs one five-pair comparison with ten fresh
gateway lifetimes. It then prepares a comparison-bound candidate and exercises
a successful rollout and a second rollout with a real malformed upstream
stream, followed by observed baseline restoration. Baseline verification and
post-switch probes are actual authenticated HTTPS requests. Request histories
remain bounded and retain the complete campaign; counters are reconciled per
gateway lifetime, since a restart resets them.

The runner checks immutable image/mount identity, private configuration equality,
client-to-gateway request joins and closed journals. Monitoring is checked
against the final restored process while it is still running. Owned cleanup,
privacy scanning, artifact size/file budgets and a final independent seal gate
the upload. A failed acceptance can retain sanitized failure evidence; upload
eligibility never changes the acceptance result to pass.

Local tests use actual managed gateway processes and HTTP probes where possible.
They are explicitly separate from hosted Docker/TLS execution. Negative cases
include invalid eligibility, changed identities/evidence and unsuccessful
restoration. The separately accepted dev11 two-hour result remains bound to its
own revision; this workflow does not rerun or inherit a two-hour qualification.

## Remaining gates

This release increment establishes bounded gateway configuration rollout and
observed recovery on the supplied CPU fixture. Real engine/model output quality,
GPU resource behavior, engine cancellation, production throughput, public
certificate operations, external notification delivery and distributed control
remain separate work. Model or image upgrades need their own comparison and
identity contract; they are not covered by this same-image admission release.

Dev15 now adapts local HumanEval+ and HotpotQA files into [private chat plans
with separate evaluation labels](APPLICATION_DATASET_PREPARATION.md). Its
source-pinned preparation and local chat-token counts do not qualify a serving
engine. Dev16 adds [private response collection and fixed Hotpot quality
scoring](APPLICATION_QUALITY.md), with every offered request retained in the
denominator and actual HTTP software fixtures independently checked. The next
application gates are isolated code correctness evaluation and binding the
actual model/host/template to the prepared workload. Official Hotpot full-file
qualification remains pending.
