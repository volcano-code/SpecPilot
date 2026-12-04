# Client runtime observations and independent replay

The benchmark and modern smoke continue to write the schema 1 contract described
below. Dev7 also reads/writes [gateway schema 2](SERVICE_GATEWAY.md#service-observation-schema-2),
which adds admission events and separates backend completion from downstream
request completion. Old schema 1 files retain their existing validation and report
shape; a dev6 reader intentionally rejects the new gateway version.

Dev8 adds [authenticated service schema 3](SERVICE_TENANCY.md#rotation-status-and-observation-schema-3),
which binds configured tenant aliases at registration, records no-attempt quota
rejections and groups observed metrics by tenant. Authentication failures remain
outside its request journal in fixed gateway counters. A clean empty schema 3
capture can be complete; schema 1/2 retain their existing nonempty requirement.
Existing schema 1/2 writers and report shapes are unchanged.

## Purpose and implemented scope

The dev6 increment makes a request's client-side lifecycle inspectable even when
the stream fails before a normal result is returned. It shares one event contract
between the existing fixed-arrival benchmark and modern Target-only smoke, using
their actual HTTP implementations. It does not add a third HTTP or SSE parser.

This is the first part of roadmap M2. The events can explain client queue delay,
time to first nonempty content, stream gaps and termination. They do not establish
engine admission time, prefill/decode/speculative phases, CUDA execution, or
accepted/committed draft-token accounting. Those fields require explicit engine
hooks. The legacy RoundRecord v1 and its capture/training contract are unchanged.

## Automatic recording and CLI

`benchmark` now always creates an `observations/` subdirectory. Each request
in the original `requests.jsonl` has `observation_request_id` and, only after an
actual attempt begins, `observation_attempt_id`. The original trace IDs and
measurement files remain available to existing reports and correctness checks.
Observation IDs are generated locally; they are not engine request identities.
The same prompt can produce multiple distinct requests.

The modern `phase1 run` adapter records its generation request in the same
format. Readiness polls are outside that generation journal. A startup failure
does not fabricate a request or HTTP attempt. The adapter retains observation
results when it cleans up its owned process after failure or interruption.

Replay an existing capture into a new output file outside its input directory:

```bash
python -m specpilot observe replay \
  --run-dir ci-results/benchmark-run/observations \
  --timeout 60 \
  --output ci-results/benchmark-observations-replayed.json
```

The output option is optional; JSON is also written to standard output. Exit 0
means a valid complete capture, exit 1 means invalid or incomplete evidence, and
exit 2 means an invalid command or output operation. Existing output files,
output symlinks/hardlinks and output paths inside the input journal are rejected.
Replay is read-only and never rewrites source events or a historical summary.

To run the explicitly labelled CPU acceptance scenarios without a model:

```bash
python scripts/validate_observability.py \
  --output-dir ci-results/observability-local
```

The output directory must be new. The script runs actual localhost HTTP/SSE
requests and checks independently specified success/failure expectations. Its
fixture timing is diagnostic software evidence, not serving capacity or GPU
performance evidence.

## Stored evidence

| File | Role |
| --- | --- |
| `observations/events.jsonl` | Typed, ordered, body-free request/attempt events, flushed after each write |
| `observations/journal.json` | Schema, run/clock identity, limits, recording state, final event count/bytes/hash and recorder overhead counters |
| Benchmark `observations.json` | A derived replay snapshot; it is not an independent source of truth |
| Benchmark `metadata.json` or modern smoke `run.json` | Integration result and observation reference, separate from HTTP and process-cleanup success |

The journal does not copy prompts, response text, raw server IDs, URLs,
authorization headers or exception strings. Only fixed event types, bounded
local IDs, numeric observations and allowlisted outcome/finish categories are
accepted. Unknown server finish labels are recorded as `other`.

The pre-existing benchmark `content_events.jsonl` still stores redacted response
text for its correctness workflows. The body-free guarantee applies to the new
observation journal, not to every legacy file in a benchmark directory. Treat the
complete run directory according to its actual contents when sharing it.

## Identity, clock and lifecycle

Each event has schema version 1, `run_id`, global contiguous `sequence`,
`observed_ns`, `kind`, `request_id`, nullable `attempt_id` and a strict `data`
object. The clock is monotonic nanoseconds relative to this client's run origin;
its domain is the run ID. A request's timestamps cannot move backward. Concurrent
requests may be appended in a different order from their sampled timestamps.

| Event | Meaning |
| --- | --- |
| `request_registered` | One logical request and its declared completion rule; planned arrival may be unknown |
| `request_queued` | Actual insertion into the benchmark's client queue; omitted when queueing was not observed |
| `attempt_started` | One real HTTP attempt, including connection establishment |
| `response_headers` | Observed HTTP status; no response header values are copied |
| `content_observed` | A nonempty content event with consecutive content index and UTF-8 byte count; no text or inferred tokens |
| `usage_observed` | Latest server-reported completion-token count, or null when unavailable |
| `finish_observed`, `done_observed` | Separately observed stream termination markers |
| `attempt_finished` | One explicit attempt outcome after the response context exits |
| `request_finished` | Logical request outcome; an expired queue can end without an HTTP attempt |

The integrations do not automatically retry generation requests. The journal
can represent explicit sequential attempts with unique IDs; overlapping attempts,
retries after success, duplicate terminals and events after a terminal are invalid.
Experiment job retry directories and speculative depth are separate concepts.
Neither a prompt hash nor legacy `RoundRecord.step` creates a request/round link.

A complete attempt requires a successful HTTP status, finish and DONE markers,
plus content and/or usable usage when required by its declared rule. The modern
smoke keeps its stronger existing protocol checks. Recording a fully framed DONE
does not prematurely mark success: deadline or response-context failure can still
produce a failed attempt. HTTP failure, timeout and cancellation remain failures
even if some useful content or usage arrived first.

The benchmark registers all offered requests before dispatch, so interruption
cannot silently remove unsent requests from coverage. Its run origin precedes this
recording; recording overhead is included in client measurements. Queue expiry
has no attempt ID and does not claim the server received or cancelled anything.

## Recomputed metrics and their limits

| Metric | Definition |
| --- | --- |
| `http_first_content_s` | Latest attempt's HTTP start to first nonempty content observed by the client |
| `planned_first_content_s` | Planned arrival to that first content; null when no arrival plan exists |
| `http_e2e_s` | Latest attempt's HTTP start to its explicit terminal event |
| `planned_e2e_s` | Planned arrival to the logical request terminal |
| `client_queue_s` | Observed queue insertion to the first actual HTTP attempt only |
| `max_content_gap_s` | Largest gap between consecutive content events in the latest attempt |
| `final_stream_stall_s` | Last content to the latest attempt terminal |

The replay report includes every request and attempt, partial observations,
outcome counts, latency distributions for all observed requests and separately
for completed requests, and server-reported usage coverage. Missing observations
remain null. A single content burst has no measured inter-content interval.
These gaps are not per-token ITL. The legacy `server_ttft_s` and `server_e2e_s`
remain compatible client-observed aliases in the older request records; they do
not become server-internal metrics.

Only completed requests contribute successful token totals. Full output-token
rate is unavailable if their usage coverage is incomplete. Rates use the full
journal duration and do not establish steady-state serving capacity. Usage is
server-reported; it does not verify engine-committed tokens, model bytes or GPU
execution. Prefill/decode/draft/verify/extend timing and round linkage are absent.

`valid` means the observed structure and local file/manifest consistency passed.
`capture_complete` additionally requires normal close, no recorder failure, at
least one registered request and every registered request/attempt terminal.
`passed` is the complete-capture gate. A correctly recorded HTTP failure or
cancelled request can belong to a normally closed complete capture; this does
not make the request or runtime successful. Empty, open or damaged captures,
interrupted recordings and missing-terminal captures cannot pass. GPU,
engine-phase, round-link, training-eligibility and performance-claim flags
remain false.

## Recording bounds and failure handling

The standard-library recorder serializes producers with a lock and writes and
flushes each event synchronously. It has no silent-drop queue. Defaults are
1,000,000 events, 64 MiB event bytes, 100,000 requests and 4 KiB per record.
Validation, lock contention, serialization, write and flush wall time are
recorded as producer overhead. The implementation makes no zero-overhead or
per-event fsync durability claim. It can affect the client timings it observes.

An invalid event, record/byte/count limit or write failure stops further admission
and raises an observation error. A failed recorder cannot yield a successful
benchmark or a passing modern smoke. A legacy benchmark content-log write/flush
failure also fails the benchmark; it is never reclassified as a network failure.
Cleanup still closes owned sockets and processes; partial evidence remains
available for diagnosis.

After connection establishment the benchmark now has a socket watchdog, so
slowly trickled response headers or heartbeat/content streams do not restart the
planned-arrival deadline. The same deadline is checked before each already
buffered SSE frame. An in-progress synchronous storage operation can outlast the
deadline; later buffered frames are not processed after the deadline is observed.
This does not independently kill a blocking OS DNS lookup. The modern adapter
retains its explicit loopback endpoint and existing absolute-deadline watchdog.

Replay rejects duplicate JSON keys, non-finite numbers, unknown fields/schema,
invalid lifecycle transitions, sequence gaps, timestamp regressions, symlink or
non-regular evidence files, truncated lines and inconsistent final counts/hash.
It streams within byte/count/request/time budgets and checks file identity and
metadata before and after reading. These are bounded observations, not locks
against later file mutation. Locally editable records and hashes are not signed
attestations of source or hardware.

## Cloud acceptance and next development

The CPU workflow retains actual success, partial-stream failure and queue-expiry
journals with freshly replayed reports. Unit/integration checks also cover slow
headers, midstream timeouts, no-attempt expiry, writer failure, interrupted
process cleanup, identity separation and malformed evidence. Package validation
checks the new CLI and installed module outside the source tree.

Dev7 adds the [service boundary](SERVICE_GATEWAY.md): admission, shared deadlines,
backpressure and cancellation of owned HTTP connections. Tenant controls remain
the next cloud increment. Engine phase hooks, confirmed engine-side cancellation,
GPU overhead and real model performance remain separate integration tasks.
