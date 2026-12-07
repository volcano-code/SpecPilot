# Sustained deployment acceptance

Dev11 adds a measured operating-duration gate to the [TLS and monitoring
deployment](SERVICE_STACK.md). It exercises the actual gateway, Nginx,
Prometheus and Grafana containers with a deterministic CPU HTTP/SSE fixture.
The result qualifies this service protocol and its declared resource envelope.
It does not measure an inference engine, model throughput or GPU memory.

## Two fixed profiles

| Property | PR rehearsal | Two-hour acceptance |
| --- | --- | --- |
| CLI mode | `rehearsal` | `two-hour` |
| Minimum measured load duration | 180 seconds | 7,200 seconds |
| Nominal successful generation cadence | One per second | One per second |
| Resource sampling cadence | 15 seconds | 15 seconds |
| Periodic stream fault cycle | Every 30 seconds | Every 300 seconds |
| Planned gateway restart interval | 60 seconds | 1,800 seconds |
| Minimum normal successful generations | 120 | 6,000 |
| Minimum completed fault cycles | 4 | 20 |
| Minimum measured-phase restarts | 1 | 3 |
| Eligible for `two_hour_soak_completed=true` | Never | Only after all required checks pass |

Image pulls, image construction, TLS setup, startup and the initial alert test
are outside the measured load interval. Final shutdown, the final journal replay
and artifact sealing are also outside it. Replay during planned intermediate
restarts remains inside the continuous interval. The interval is measured with a monotonic
clock; wall-clock timestamps identify the execution. Restart time within the
load phase remains part of the interval. The run cannot resume an old partial
interval or combine several short runs into a two-hour pass.

The driver sends real HTTPS requests, checks the complete SSE response and
records each observed completion. It requires successful work throughout the
interval, with bounded gaps between normal completions and minimum request and
fault counts. A process that simply sleeps until the deadline cannot pass.
There is no catch-up burst intended to compensate for a long outage.

The short profile exercises the same collection, faults, restart, capture and
cleanup paths at a shorter schedule. Its resource observations are useful for
diagnosing the protocol, but do not qualify two-hour resource behavior.
The full run normally contains four approximately 30-minute gateway lifetimes.
It qualifies two hours of deployment operation with planned restarts; it does
not establish two uninterrupted hours for a single gateway process.

## Faults, restarts and monitoring

Before the measured phase, the inherited stack acceptance checks trusted TLS,
wrong trust/hostname rejection, role and route boundaries, partial-upload
deadlines, early SSE, malformed streams, disconnects and capacity recovery.
It also runs the actual Prometheus `promtool` checks and verifies the provisioned
Grafana datasource through its backend query API. A stopped gateway must make
the real scrape alert fire and a restart must resolve it.

During the measured phase, periodic failures exercise partial malformed SSE,
held-stream deadline expiry and client disconnect cancellation. Successful
generation after each cycle verifies recovery. The driver checks that backend
sockets close and gateway capacity returns to zero.

Scheduled gateway restarts close the current audit capture and start a fresh
process lifetime. The previous capture remains intact. Unexpected process
replacement is a failure, even if the container's restart policy would make
the endpoint available again. Container identity, process start identity and
the expected restart sequence are checked privately; public resource samples
use numeric epochs rather than host PIDs or filesystem paths.

The initial alert test is explicitly separate from sustained load. It establishes
functional alert firing and resolution, not notification delivery or a public
uptime SLO. The planned load-phase restarts measure operation through controlled
service interruptions; they do not claim zero-downtime deployment.

## Resource measurement contract

Measurements distinguish resources with different meanings:

- Gateway RSS, open file descriptors and threads describe the live gateway
  process. Admission counters check active, queued and live tickets after
  completed work has settled.
- Each container's cgroup v2 `memory.current` includes memory charged to that
  cgroup and descendants, including charged cache and kernel allocations. It
  is distinct from process RSS. `pids.current` counts kernel tasks, including
  threads. Missing or unreadable counters fail collection.
- Gateway audit bytes, gateway operational-log bytes, Prometheus state and
  Grafana state are accounted separately. Immutable request history is expected
  to grow with accepted requests; it is not classified as a leak or silently
  discarded to obtain a flat disk curve.

The collector reads host `/proc` and cgroup files for the exact inspected
container processes. It avoids spawning a collector inside each container,
which would itself increase that container's task and memory observations.
Collection remains a sampled view rather than a continuous peak measurement.

Resource analysis never compares a pre-restart value directly with a
post-restart value. Each gateway lifetime has its own warm-up and first/last
sample windows. The full profile requires enough samples in every lifetime;
extra restarts cannot erase a growing lifetime or manufacture an acceptable
aggregate slope. Fixed absolute bounds also apply to every retained sample.

The full profile requires at least 30 samples covering at least 300 seconds per
lifetime. The rehearsal requires at least three samples covering 30 seconds.
The full profile excludes the
first 30 seconds of each observed lifetime and compares the medians of the
first and last three remaining samples. Every sampling gap and normal-completion
gap, including interval endpoints, must be at most 30 seconds. The measured
interval must finish within 60 seconds of its fixed target; a stalled collector
cannot pass merely because its final timestamp exceeds the target.

| Resource | Absolute sampled limit | Maximum within-lifetime median growth |
| --- | --- | --- |
| Gateway process RSS | 512 MiB | 64 MiB |
| Gateway open file descriptors | 128 | 16 |
| Gateway threads | 64 | 8 |
| Gateway cgroup memory | 1 GiB | Absolute bound only |
| Nginx cgroup memory | 256 MiB | Absolute bound only |
| Prometheus / Grafana cgroup memory | 1 GiB each | Absolute bound only |
| Kernel tasks per container | 256 | Absolute bound only |
| Gateway immutable audit files | 256 MiB | Expected to grow with traffic |
| Gateway operational logs across owned runs | 64 KiB | Per-run rotation checked separately |
| Prometheus state files | 1 GiB | Absolute bound only |
| Grafana state files | 256 MiB | Absolute bound only |

MiB and GiB are binary units. State measurements sum logical regular-file sizes;
they exclude Docker image layers, overlay storage, Docker's separately rotated
stdout logs and unrelated host files. The limit is checked at sample times,
not installed as a filesystem quota. Monitoring-state limits cover the observed
run rather than promise steady-state retention behavior over days.

The exact, versioned thresholds and sample schema live in
[`specpilot/service_soak.py`](../specpilot/service_soak.py). They are engineering
acceptance limits for this bounded synthetic deployment, not statistical proof
that a leak is impossible, an RSS limit enforced by the kernel, or a safe
capacity estimate for a model-serving workload. Changing a threshold is a code
change requiring review and a new execution.

## Evidence and storage

Each gateway lifetime must close cleanly and independently replay to the exact
request, attempt and terminal-outcome counts observed by the driver. Operational
log rotation is checked separately from the complete request audit. The report
records actual load duration, normal completions, faults, restarts, bounded
resource samples and the acceptance findings.

All evidence has finite count and byte budgets. Exceeding a budget fails the
gate; the validator does not truncate a journal into a passing capture. Resource
samples are limited to 1,024 entries and 2 MiB of compact JSONL, with no eviction
of earlier samples. The fixture history holds at most 10,000 requests; retained
wire examples have a separate 128-record cap. The upload permits at most 160
payload files and 128 MiB, excluding the small upload manifest. Progress
summaries are bounded. The private deployment includes
ephemeral TLS keys, bearer credentials and verifier-bearing configuration;
these remain outside the upload directory and are removed during cleanup.

Public provisioning, source/image identities, body-free captures and sanitized
reports can be retained. A discovered credential or content canary fails the
execution even when the retained copy is sanitized. The independent upload
command requires the completed privacy scan, supported regular files, evidence
bounds and an unchanged SHA-256 file manifest. A valid failure artifact is
eligible for diagnosis; that does not make the acceptance successful.

The artifact is scoped to one exact source tree and one actual execution. A
hash manifest detects changes to the retained files; it is not a signature or
remote hardware attestation. Raw captures and archives belong in ignored
`ci-results/`, not the public source history.

## Execution in GitHub

The `Service sustained operation acceptance` workflow runs a rehearsal on pull
requests. A push to `acceptance/service-soak-*` selects the fixed two-hour mode.
This separate branch prevents ordinary PR edits from repeatedly spending two
hours of runner time. The acceptance branch must point to the reviewed source
commit; a result from another tree cannot qualify the current PR.

The workflow also declares a manual mode choice. GitHub's availability rules
for manual workflows still apply; the acceptance-branch push route works while
this workflow is being developed in an unmerged draft PR. The job has a finite
15-minute rehearsal or 150-minute full-run limit, allowing setup and teardown
outside the measured load phase. A cancelled, timed-out or incomplete job is
not a soak pass. No runner in this workflow receives GPU or model credentials.

Sanitized artifacts have 14-day retention. The reviewed PR summary and source
remain available after artifact expiry, but cannot reconstruct an expired raw
archive. Review both the workflow conclusion and the retained summary; the
static workflow description does not assert a successful execution.

## Reproduction on a Linux Docker host

Run from a clean checkout using Python 3.11 or 3.12, a working Docker/Compose
daemon, OpenSSL and readable host cgroup v2 counters. The collector fails when
these capabilities are missing. The runner pulls the explicit image versions
used by the stack validator and records their observed immutable digests.

```bash
python scripts/validate_service_soak.py \
  --mode rehearsal --output-dir ci-results/service-soak-rehearsal

python scripts/validate_service_soak.py \
  --verify-artifacts ci-results/service-soak-rehearsal
```

For the complete gate, use a new output directory and allow the actual load
phase to finish:

```bash
python scripts/validate_service_soak.py \
  --mode two-hour --output-dir ci-results/service-soak-two-hour

python scripts/validate_service_soak.py \
  --verify-artifacts ci-results/service-soak-two-hour
```

Container cleanup is limited to the validator's owned Compose project and
one-off containers. It does not prune unrelated Docker objects or delete other
deployments' state.

## Remaining qualification

After a passing full execution, representative workload and experiment
integration can proceed in cloud development. Public certificate operations,
renewal, external alert routing, engine/model readiness, real RTX 5090 D
cancellation and resource release, workload SLOs and inference performance
remain separate evidence gates. A two-hour synthetic service run does not
establish production capacity, long-term retention policy or high availability.

## Primary references

- [Linux cgroup v2 memory and task counters](https://docs.kernel.org/admin-guide/cgroup-v2.html)
- [GitHub workflow branch filters and job timeouts](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax)
