# Repeated deployment comparisons and SLO regression gates

Dev13 adds a release-review step for the application clients introduced in
[dev12](APPLICATION_WORKLOADS.md). An operator can compare a baseline gateway
configuration with a candidate under the same private coding/RAG request plan,
retain every planned run and request, and obtain a reproducible SLO regression
decision. The experiment never deploys a production change or performs an
automatic rollback.

One practical use is reviewing an admission-policy change. Increasing a queue
can reduce rejections while increasing waiting time; decreasing a queue can
make the surviving requests look faster while excluding more offered work.
The comparison therefore uses the fraction of **all offered requests** that
complete and meet the declared SLO. Rejected requests, timeouts and client queue
expiry remain failures. A missing run is missing evidence, not an invented zero
and not a reason to discard its paired baseline.

## Fixed protocol before execution

The comparison has exactly two arms, `baseline` and `candidate`. One validated,
detached private application plan supplies both arms and every repeat. This
keeps model alias, messages, generation budget, arrival schedule, client
concurrency and request SLOs fixed within the experiment. Retrieval and task
preparation happen before the serving clock, as in the ordinary application
runner.

The public protocol fixes the repeat count, random seed, numeric admission
policies and decision thresholds before any generation request. Five through
twenty pairs are supported. The coordinator generates a seeded, balanced order
of baseline-first and candidate-first pairs; an odd number of pairs differs by
one in the two order counts. It records the complete slot inventory before the
first run. Each slot gets one execution attempt and a fresh output directory.
There is no retry that replaces a failed replicate with a successful one.

The numeric deployment projection is intentionally narrow: it describes
observable admission capacities and tenant request-credit limits. It is not a
hash or attestation of a model, upstream endpoint, credential, image or complete
service configuration. The hosted acceptance separately checks its actual
immutable image, mounted configuration and source revision.

The coordinator observes authenticated gateway status before and after each
run. The policy must match the planned arm, the gateway must be idle at the
boundary, and the same process identity must survive the run. Fresh gateway
identities across slots are required for the comparative gate. Repeated calls
to two persistent endpoints remain useful descriptive measurements but cannot
claim the fresh-process evidence required by this protocol. A restarted
gateway also does not prove that a shared model engine, cache or GPU has been
reset; those remain controlled factors for a future hardware experiment.

## What the decision means

The gate checks both SLO attainment and completion rate for the whole offered
plan, each declared tenant and each workload. Groups are declared by the fixed
schedule; the evaluator cannot remove a disadvantaged tenant after observing
its result. Each group uses its own full offered denominator.

| Result | Meaning for release review |
| --- | --- |
| Non-regression supported | Every required run and group has complete valid evidence, the candidate meets the declared floors, and the lower bound of each required paired difference is above the tolerated loss. |
| Regression supported | Complete evidence establishes a declared candidate floor violation or a paired interval entirely worse than the allowed loss. |
| Inconclusive | An interval crosses the allowed-loss boundary; a non-significant result is not a pass. |
| Insufficient evidence | Runs, outcomes, deployment identity or other required bindings are missing or invalid; comparative intervals cannot justify promotion. |

Baseline floor qualification is reported separately. A regression decision
does not make an already unhealthy baseline safe to restore. Recommendations
are review information, not commands that mutate a deployment.

Thresholds are supplied explicitly in the protocol. The checked-in example
uses deliberately permissive fixture floors to exercise overload behavior;
they are not a recommended production availability target. A team must choose
its floor and tolerated loss before collecting the evaluation data, based on
its own service objective. Changing the protocol requires a new experiment.

The JSON result uses `decision: "pass"`, `"regression"` or `"inconclusive"`.
`decision_reasons` distinguishes incomplete evidence, inadequate bootstrap
resolution, an unqualified baseline and an uncertainty interval that crosses
the margin. `passed` is true only for `decision: "pass"`. A successfully
recorded experiment can still have a failed or inconclusive comparison gate.

## CLI and deployment integration

Prepare the private application plan with the ordinary application command,
then validate its complete comparison policy without contacting a service:

```bash
mkdir -p runs/application-private
python -m specpilot application prepare \
  --tasks examples/application_tasks.json \
  --output runs/application-private/plan.json

python -m specpilot application experiment validate \
  --plan runs/application-private/plan.json \
  --protocol examples/application_comparison.json
```

The [example protocol](../examples/application_comparison.json) specifies the
two observed numeric policies and all seven gate options. Validation prints
only that public protocol and the body-free schedule. It works without HTTPX,
Uvicorn or engine dependencies. It rejects unknown fields, duplicate JSON
keys, inconsistent tenants, invalid bounds and insufficient bootstrap
resolution before dispatch.

The private connections file has exactly two keys, `baseline` and `candidate`.
Each maps to the following fields:

| Field | Private input |
| --- | --- |
| `base_url` | Generation gateway root, verified HTTPS or literal-loopback HTTP. |
| `admin_base_url` | Gateway management root. It may be a distinct loopback HTTP listener when the TLS proxy intentionally excludes management routes. |
| `credentials` | Every private application tenant alias mapped to its existing generation bearer token. |
| `admin_token` | Existing gateway administrator bearer token. |
| `ca_file` | Trusted PEM CA path, or `null` for system trust. There is no insecure TLS switch. |

Create this file from existing private key material and restrict it to mode
0600. Tokens are file inputs, not command-line arguments. Management probes
authenticate each tenant, map actual service aliases to the plan's opaque
tenant identities, and check numeric admission policy and counter changes.
They do not download or retain the service's private configuration. The two
operator-selected endpoints and correlated counters are consistency evidence;
they are not a cryptographic proof that the entire generation route or model
matches a deployment declaration.

For descriptive repeated measurement of already running endpoints:

```bash
python -m specpilot application experiment run \
  --plan runs/application-private/plan.json \
  --protocol examples/application_comparison.json \
  --connections-file runs/application-private/connections.json \
  --output-dir runs/application-comparison

python -m specpilot application experiment report \
  --run-dir runs/application-comparison
```

`run` and `report` return **0** only when the frozen gate passes, **1** for a
recorded regression or inconclusive comparison, **2** for invalid input or an
operational evidence error, and **130** when interrupted. An output directory
must be new. Reporting is read-only and uses the retained evidence, not the
original private input or a live endpoint. An already running service will
usually reuse its process identity, so this command cannot qualify the fresh
deployment requirement by simply sending more requests.

For a controlled configuration experiment, integrate the async Python
coordinator with an owned deployment lifecycle:

```python
from specpilot.application_experiment import (
    load_application_protocol, load_experiment_connections,
    run_application_experiment,
)
from specpilot.application_workload import load_application_plan

# The operator supplies async before_run(slot) and after_run(slot, report).
# before_run activates the prewritten arm configuration, starts a fresh
# gateway and waits for readiness. after_run drains/stops that owned gateway
# and preserves its closed audit evidence. Neither hook receives prompts or
# credentials from the coordinator.
result = await run_application_experiment(
    load_application_plan("runs/application-private/plan.json"),
    load_application_protocol("examples/application_comparison.json"),
    connections=load_experiment_connections(
        "runs/application-private/connections.json"),
    output_dir="runs/application-controlled-comparison",
    before_run=before_run,
    after_run=after_run,
)
```

These are explicit caller-owned Python hooks, not shell-command strings loaded
from an untrusted protocol. Hooks receive detached slot/report values, so they
cannot mutate the frozen plan through their arguments. A hook failure stops
further dispatch, retains the failed slot and leaves unstarted slots visible.
The caller owns the hook's deployment cleanup and time bounds. The
[hosted acceptance implementation](../scripts/validate_application_comparison.py)
provides an actual immutable Compose configuration switch, readiness barrier,
shutdown and capture audit using this API.

## Statistics and coverage

The sampling unit is a **matched pair of run aggregates**. Requests from one
run share admission state, queues and arrival timing, so they are not treated
as independent samples. The implementation reuses the existing
[`paired_bootstrap`](statistical_comparison.md) rather than maintaining a
second statistics implementation.

Each effect is `mean(candidate run metric) - mean(baseline run metric)`.
Completion and SLO effects are absolute fraction differences: `0.05` means five
percentage points, not a five-percent relative change. A loss margin of `0.05`
therefore sets a non-regression boundary of `-0.05`.

Fraction-margin decisions use exact offered-count arithmetic with the same
seeded paired bootstrap indices. Each draw is an integer difference divided
by the fixed group size and pair count; percentile interpolation and margin
comparison use rational numbers. The report retains those numerator and
denominator values in `exact_decision_interval`. An exact change from 100% to
95% therefore meets a declared five-percentage-point boundary, without a loose
floating-point tolerance accepting a loss that is actually beyond the margin.
The shared helper's ordinary floating-point summaries remain descriptive.

The gate predeclares the complete family of group/metric comparisons and uses
a Bonferroni-adjusted nominal confidence for their bootstrap intervals. This
is a declared multiplicity adjustment, not a proof of exact finite-sample
coverage. Percentile bootstrap intervals with few pairs remain exploratory;
even five identical fixture outcomes can produce a degenerate interval.
Fresh process IDs, alternating order and repeated execution do not eliminate
all shared-host, upstream-cache or temporal dependence.

The number of bootstrap draws must also resolve the adjusted tails. The
protocol requires at least five expected resamples in each tail, computed
before execution. With two tenants and two workloads, there are ten guards;
a 95% nominal family confidence and 2,000 draws meet that numerical floor.
More groups or a higher confidence require more draws, up to the fixed 20,000
draw limit. This rule improves numerical resolution but does not establish
statistical coverage.

Finite-trace goodput is descriptive and its run-level uncertainty is reported
separately from the SLO decision. It measures the offered trace and its complete
observation window, not a sustainable production throughput limit. Latency
comparisons require complete successful response coverage in both arms; a
configuration cannot win a P95 comparison by losing its slowest requests.
Available per-run latency summaries remain visible when this comparison is
unavailable.

No comparative interval is produced from a convenient subset of planned
pairs. Partial observations stay visible, but a missing, incomplete or
mismatched run blocks the gate. Copied client run identities, reused gateway
lifetimes and altered evidence cannot supply additional independent repeats.

## Privacy and reproducibility boundary

The coordinator retains a public numeric schedule, the frozen protocol,
opaque local identities, execution outcomes, deployment observations and
hash-bound application journals. It does not retain prompts, source code,
retrieved documents, response text, private model aliases, endpoint URLs,
credentials or hashes of private request bodies.

The same private plan snapshot is reused in memory during execution. The
public schedule hash covers only public timing/policy fields. It cannot
independently establish equality of the missing private bodies. This limitation
is explicit in the report. The controlled CI upstream checks exact private
payloads in memory; that check is supported by the executed source and live
acceptance, not reconstructed from body-free archives.

Replay recomputes every available application result from its sealed schedule,
delivery map and event journal. Saved `report.json` files are derived outputs,
not authoritative metric inputs. The experiment envelope binds planned slots
to their evidence; bounded file reads, fixed paths, hash checks and identity
checks reject malformed or changed records. These hashes detect consistency
errors and changes relative to a retained seal. They are not signatures or
protection against someone rewriting an entire evidence directory and every
seal.

The coordinator permits at most 128 requests per run, 40 slots and 5,120
planned requests, with a 128 MiB / 256-file evidence budget. It checks the
cumulative budget between slots. A hard budget or storage failure can leave
unsealed partial files and returns an operational error; those files cannot be
replayed as an accepted campaign. The runner never deletes observations or
excludes failed requests to fit a passing result inside the budget. The hosted
upload has its own smaller 48 MiB / 320-file envelope covering both campaign
and deployment evidence.

## Hosted acceptance scope

The dedicated cloud workflow runs actual TLS clients through the real Nginx,
gateway, Prometheus and Grafana deployment. It builds the service image once,
prepares two private immutable configurations, and starts a fresh gateway
process for every planned slot. Five pairs offer the same eight coding/RAG
requests per arm: eighty offered requests in total.

The deliberately controlled admission scenario changes per-tenant queue
capacity from one to three, with the corresponding global queue capacity.
Requests wait at an observed barrier until all eight have reached admission,
so the fixture exercises capacity accounting without relying on an arbitrary
sleep to create overload. The baseline is expected to complete four and reject
four; the candidate is expected to complete all eight under generous fixture
SLOs. These are protocol expectations, not recorded results until the workflow
actually passes.

Every gateway ID must join the expected client request and tenant, every
backend request must match the private fixed payload, and each closed gateway
capture must replay. Negative contract tests cover regression, missing pairs,
copied identities and changed evidence. Reevaluating existing records is
labelled as a diagnostic, never counted as another live experiment.

The independent upload gate checks the completed privacy scan, evidence budget
and hash manifest after cleanup. Artifacts have 14-day retention; reviewed
source, documentation and PR summaries remain after raw archive expiry.

This validates a deployment-comparison implementation with controlled CPU
HTTP/SSE responses. It does not establish model answer quality, GPU execution,
real engine cancellation, sustainable capacity or a performance improvement.
The existing two-hour result remains bound to its tested dev11 revision;
ordinary PRs continue to run only the fixed short rehearsal.
