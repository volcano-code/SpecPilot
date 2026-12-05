# Bounded ASGI text-stream gateway

## Purpose and scope

Dev7 adds a runnable service boundary in front of one configured local inference
endpoint. The gateway limits admitted and queued requests, forwards validated
streaming text, and closes its upstream connection when a request expires or its
downstream client disconnects. These controls keep gateway-owned work bounded
and explain failures using the same event-replay foundation as the benchmark.

The first service profile is one ASGI worker on `127.0.0.1`, with one upstream
`http://127.0.0.1:<port>`. SGLang continues to own model execution, continuous
batching and device resources. Closing an upstream HTTP connection does not prove
that a particular engine stops its GPU work or releases KV state.

This increment implements a specific OpenAI-compatible **text-stream subset**.
Dev8 adds opt-in [bearer authentication and tenant quotas](SERVICE_TENANCY.md).
The default configuration retains local anonymous access. The listener remains
loopback; external TLS deployment, distributed scheduling, GPU capacity
qualification and long-running telemetry rotation remain separate tasks.

## Separate environment and commands

The gateway dependencies are separate from the accepted engine lock. The service
extra pins `httpx==0.28.1` and `uvicorn==0.52.1`; the frozen engine uses different
versions. Do not add this extra to the managed 207-package engine environment.
The two direct service dependencies are pinned; their resolved transitive CPU
environment is recorded in CI, not represented as a new fully hash-locked engine
environment.

From a cloud development checkout in its own Python 3.11/3.12 environment:

```bash
python -m pip install -e '.[learning,service]'

python -m specpilot service validate --config configs/service_local.json

python scripts/validate_service.py --output-dir ci-results/service-demo
```

The validator supplies an actual localhost HTTP fixture as the upstream and
starts the SpecPilot service CLI, which runs Uvicorn, in a subprocess. It does not need a model, SGLang,
CUDA or a GPU. Its output directory must be new.

When a separately configured engine endpoint is available, configure its served
model alias and port, then start the gateway:

```bash
python -m specpilot service serve \
  --config configs/service_local.json \
  --output-dir ci-results/service-session \
  --host 127.0.0.1 --port 18080
```

The example targets `http://127.0.0.1:30000`, model alias
`specpilot-target-only`, matching the modern adapter's served-model name. The
gateway does not start or take ownership of that engine and does not silently
verify its source, weights or device identity.

`service validate` is read-only. Optional validation output must be a new file
and cannot replace the configuration or an alias of it. `service serve` requires
a new evidence directory and rejects a non-loopback listener. CLI help and core
module imports work without installing service dependencies.

## Configuration and resource envelope

Unknown configuration keys and duplicate JSON keys are rejected. Defaults are
materialized in the validated config and its SHA-256 fingerprint.
Configuration files are bounded to 256 KiB. An optional `access` object selects
explicit local or bearer mode. In bearer mode, public reports and the public
configuration fingerprint omit verifier values; the tenancy guide defines this
scope and the stricter per-tenant limits.

| Field | Default | Meaning |
| --- | --- | --- |
| `upstream_base_url` | required | One explicit loopback HTTP endpoint; clients cannot select another upstream |
| `model` | required | One bounded served-model alias, matched in requests and upstream chunks |
| `max_active_requests` | 4 | Concurrent gateway request owners, including body processing and downstream backpressure |
| `max_queued_requests` | 16 | Additional waiting request owners |
| `request_timeout_s` | 60 | Shared request budget from the ASGI request entry |
| `max_request_bytes` | 262144 | Maximum request-body bytes, with or without Content-Length |
| `max_output_tokens` | 2048 | Maximum accepted `max_tokens`; not a measured memory estimate |
| `shutdown_timeout_s` | 5 | Finite drain/cleanup waiting budget per cleanup stage |
| `journal_max_events` | 1000000 | Event count bound for this service session |
| `journal_max_bytes` | 67108864 | Event-byte bound for this service session |
| `journal_max_requests` | 100000 | Request-state bound for this service session |

The gate retains at most `max_active_requests + max_queued_requests` live tickets.
Queued request bodies are bounded too; they can be consumed while waiting so the
gateway can observe disconnects. An active slot covers body parsing, upstream
HTTP and downstream sending. Slow uploaders therefore consume an active slot,
within the same request deadline. There is no separate unbounded upload queue.

The relay awaits each downstream send before processing further SSE events.
It has no unbounded relay queue or thread-per-request bridge. The shared protocol
decoder limits responses to 4 MiB, individual lines to 64 Ki characters and
events to 256 Ki characters. Text hashes and lengths are computed incrementally.
The HTTP client has a connection limit equal to active capacity and no idle
connection pool, redirects, cookies, environment proxies or automatic retries.

These are logical application bounds, not a measured total-memory ceiling.
Uvicorn adds a connection/task cap with headroom for status/rejections and a
separate finite TCP backlog. Kernel buffers, parser objects and deployment
infrastructure also consume resources. Per-process limits do not become global
limits if someone creates several workers or replicas.

## HTTP contract

| Endpoint | Behavior |
| --- | --- |
| `GET /healthz` | Gateway liveness |
| `GET /readyz` | Operational readiness: started, not failed and not draining/closed; explicitly `upstream_verified=false` |
| `GET /status` | Active/queued/live counts, limits, peaks and outcomes; bearer mode requires a credential and restricts tenant keys to their own view |
| `POST /v1/chat/completions` | Validated single-choice text SSE forwarding |

Readiness does not advertise a free slot: a fully occupied active/queued capacity
still returns 200 here, while a new generation receives 503. Check `/status` for
current capacity counts. Readiness does not check engine health, loaded
weights, device compatibility or capacity. A broken upstream produces request
failures; it does not automatically enable a circuit breaker in this increment.

An accepted request has the configured `model`, `stream=true`, and 1–128 messages
with exactly `role` and string `content`. Roles are `system`, `user` or `assistant`.
Supported optional fields are `max_tokens`, `temperature`, `top_p`, `stop`, `n=1`
and `stream_options.include_usage`. Unknown fields, images, tool calls, other
choice counts and nonstreaming requests are rejected. `max_tokens` defaults to
the configured cap; absent stream options default to `include_usage=true`.
Temperature/top-p and stop values have explicit finite bounds.

```bash
curl --no-buffer http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-SpecPilot-Timeout-Ms: 10000' \
  -d '{"model":"specpilot-target-only","messages":[{"role":"user","content":"Reply briefly."}],"stream":true,"max_tokens":64,"stream_options":{"include_usage":true}}'
```

The optional timeout header must be a positive integer no larger than the
configured budget. It can shorten the existing budget; it cannot reset the clock
or extend it. Duplicate timeout/content headers, compressed request bodies and
unsupported query parameters are rejected.

The response includes a generated `X-SpecPilot-Request-Id`; external request IDs
are not used as trusted internal identities. Upstream SSE must retain a valid
model/response identity and finish with text, a supported `stop`/`length` reason,
the requested usage when enabled, and a fully framed DONE. Smoke and gateway use
the same incremental SSE/chat validator, including split UTF-8, multiline data,
CRLF and CR-only framing. Tools, refusal-only output and other finish modes are
outside this first profile.

## Deadline, overload and cancellation behavior

FIFO admission is distinct from SGLang's scheduling. Local mode preserves global
FIFO; bearer mode promotes the oldest eligible request and preserves tenant FIFO.
Overload is rejected before
starting a backend attempt, and no queue event is invented for a rejected ticket.
Expired queue entries cannot be promoted. All ticket releases are idempotent.

The same absolute deadline includes body upload, admission wait, backend connect,
response headers, content parsing and downstream sending. It is checked between
already-buffered frames too. ASGI entry is the clock origin for this budget; TCP
accept backlog and time before the ASGI application is called are not observed.

| Condition | Before stream headers | After stream headers |
| --- | --- | --- |
| Invalid request | 400 JSON error | Validation occurs before backend streaming |
| Request body too large | 413 JSON error | Validation occurs before backend streaming |
| Admission full / service unavailable | 503 JSON error | An active recording failure terminates with an error if sending remains possible |
| Shared deadline exceeded | 504 JSON error | Fixed SSE error, no successful DONE |
| Upstream HTTP/protocol failure | 502 JSON error | Fixed SSE error, no successful DONE |
| Downstream disconnect | Close owned work | Close owned upstream HTTP connection; no further success marker |

Raw upstream error bodies and exception text are not echoed in gateway errors.
A stream whose headers were sent already keeps HTTP 200; clients must check the
SSE error and missing DONE rather than treating headers alone as success.

The backend's framed DONE is withheld from the downstream until its response
context closes successfully and the deadline still permits delivery. A completed
backend attempt can therefore have a failed downstream request. Completion means
the ASGI server accepted the gateway's final send; it does not prove that a remote
application consumed all bytes.

ASGI disconnect notifications and send-side `OSError` both trigger cleanup. A
separate bounded finalizer ensures a second cancellation does not abandon a
closing backend connection or an occupied slot. Capacity is released only after
owned request tasks have stopped. If cleanup does not finish, admission closes
and the run fails instead of pretending the slot is safely reusable.

Generation never receives a new budget after timeout. Cleanup has finite stage
budgets, and delivering a final error has up to 250 ms of additional grace.
Synchronous file I/O cannot be preempted by an asyncio timer. These limits are not
a hard real-time wall-clock guarantee.

Graceful shutdown stops admission, drains for a bounded interval, cancels remaining
owners, closes the client and then closes the journal. Uvicorn can re-raise SIGTERM
after clean shutdown, producing process status `-15`; acceptance checks the final
evidence and released resources as well as process exit. Residual owners/tickets,
failed recording, failed derived-report persistence or incomplete cleanup block
the service run's acceptance.

## Service observation schema 2

The gateway writes `observations/events.jsonl` and `observations/journal.json`,
then `observations.json` and `run.json` on shutdown. Schema 2 adds a
`service_gateway` producer, `request_admitted`, and explicit no-attempt rejection
states. Every backend attempt must follow registration, accepted queue entry and
observed admission. Existing benchmark/smoke schema 1 writers and report shapes
remain unchanged; the new replay command reads both versions.

Service requests have no fixed arrival plan, so `planned_ns` and derived planned
metrics remain null. Gateway metrics include:

- `admission_queue_s`: observed queue entry to observed admission;
- `gateway_e2e_s`: registration to the gateway request terminal;
- `gateway_first_content_s`: registration to the latest backend attempt's first
  observed content, retained on partial failure;
- existing backend HTTP timings, content-event gaps and usage coverage.

These are gateway/client observations. `client_queue_s` remains queue-to-backend
attempt and can include body processing after admission; it is not the dedicated
admission-wait metric. Stream gaps are not per-token ITL, and none of these fields
measure engine queues, prefill/decode phases, KV release or GPU work.

The minimum replay completion rule is text + finish + DONE. The live protocol
validator additionally enforces the request's usage option. A complete capture
may contain intentionally rejected or failed requests. `run.json.passed` requires
clean shutdown and complete recording, not that every inference succeeded.
Outcomes and failure counters remain visible separately.

The journal does not store prompts, response text, raw engine IDs or request
headers. The service config/report does contain the configured model alias and
local backend endpoint. The evidence directory is not a signed attestation.
No authentication or tenant-isolation claim follows from body-free telemetry.

Records flush synchronously, with explicit overhead counters and no per-event
fsync guarantee. Reaching a session recording budget or encountering a recording
error stops admission and blocks acceptance. This bounded session journal does
not rotate yet. A failure after a final response was already sent cannot retract
those bytes; the capture and run still fail and further admission closes.

```bash
python -m specpilot observe replay \
  --run-dir ci-results/service-demo/cases/queue-timeout/gateway/observations
```

See the validator's report for the exact retained per-case directory names when
using other scenarios.

## Cloud acceptance and remaining work

Both Python jobs start actual Uvicorn subprocesses and actual HTTP upstream
fixtures. The service validator covers success, overload, queue timeout, queued
disconnect, streaming disconnect, upstream timeout, malformed SSE and SIGTERM.
It checks backend request counts and observed connection closure independently,
replays body-free journals, verifies file hashes, and requires active/queued/live
counts to return to zero on clean shutdown.

Additional tests cover input/body limits, slow upload, ASGI backpressure, a
completed backend with failed downstream DONE, repeated cancellation during
asynchronous cleanup, observation budgets and derived-report write failure.
These fixture timings are not production serving or GPU performance results.

Dev8 implements authenticated tenant admission, per-tenant limits and schema 3
replay in the [tenancy guide](SERVICE_TENANCY.md). Next cloud work is deployment,
rotating telemetry and a fault/soak protocol. Engine cancellation,
device memory accounting and real model performance still require their own
integration gates.

Protocol references: [ASGI HTTP/disconnect semantics](https://asgi.readthedocs.io/en/stable/specs/www.html),
[Uvicorn resource and shutdown settings](https://uvicorn.dev/settings/),
[WHATWG event-stream parsing](https://html.spec.whatwg.org/multipage/server-sent-events.html#parsing-an-event-stream).
