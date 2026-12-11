# Application clients and all-offered SLO accounting

Dev12 connects the deployed text gateway to two concrete application paths:
source-code assistance and retrieval-grounded question answering. A reusable
async client performs the actual chat requests. A fixed-arrival runner accounts
for every offered request, including rejection, local queue expiry and missing
outcomes, and recomputes results from retained body-free evidence.

This provides an integration and regression gate for an inference-service team:
can its clients use the gateway, can one tenant recover after another bursts,
and does a seemingly successful response meet its declared service objective?
It does not evaluate model answer quality, execute generated code or establish
GPU throughput. The hosted acceptance uses actual service containers and a
deliberately controlled CPU HTTP/SSE upstream.

## Application boundary

| Entry point | Behavior |
| --- | --- |
| `coding_messages(task, code, history=())` | Builds a text coding-assistance turn with optional user/assistant history. The application supplies source text explicitly. No repository traversal, code execution or tool call occurs. |
| `retrieve_documents(question, documents, top_k=3)` | Selects bounded local documents by distinct lexical overlap; input order resolves ties. NFKC/casefolded words and adjacent Han-character bigrams support Latin and Chinese text. |
| `rag_messages(question, documents, top_k=3)` | Includes the selected documents and their IDs in a private text request, asks for supported citations, and explicitly identifies a no-match result. |
| `ApplicationClient.complete(...)` | Performs one authenticated `/v1/chat/completions` stream, validates the shared text protocol and optionally delivers text to an async in-memory callback. |
| `run_application(...)` | Executes the predeclared schedule under a bounded global client-concurrency limit, preserving planned-arrival deadlines and every request identity. |
| `replay_application_run(...)` | Checks evidence hashes and journal structure, then independently joins all planned requests to observed outcomes and recomputes SLO statistics. |

The local retriever is a deterministic integration component, not an embedding
index or a demonstrated relevance/grounding guarantee. Model instructions about
citations do not prove citation correctness. A coding-assistance turn is useful
for review and patch suggestions; the current text API does not implement an
autonomous tool-calling coding agent. Additional model/tool schemas require a
separate compatibility gate.

Preparation and lexical retrieval happen before the measured serving run. The
reported client latencies cover the planned text-generation arrivals, client
queue, HTTP connection, stream processing and callback/drain; they are not
end-to-end timings of document ingestion or retrieval.

## Private tasks and plans

The checked-in [task example](../examples/application_tasks.json) contains only
public demonstration text. Copy it to an ignored `runs/` location before adding
private code or documents. Set its `model` to the exact configured gateway alias.

```bash
mkdir -p runs/application-private
cp examples/application_tasks.json runs/application-private/tasks.json

python -m specpilot application prepare \
  --tasks runs/application-private/tasks.json \
  --output runs/application-private/plan.json

python -m specpilot application validate \
  --plan runs/application-private/plan.json
```

`prepare` creates a new mode-0600 plan. It refuses an existing file or symlink.
Its console result and `validate` output contain only the public schedule;
messages, model alias, documents and private tenant-key aliases are omitted.
Neither command contacts a service or loads optional HTTP dependencies.

A task file has exactly these top-level fields:

```json
{
  "schema_version": 1,
  "model": "specpilot-model",
  "max_concurrency": 2,
  "documents": [{"id": "local-document", "text": "Explicitly supplied document text"}],
  "requests": [
    {
      "tenant": "knowledge",
      "workload": "rag",
      "arrival_s": 0,
      "deadline_s": 30,
      "max_tokens": 256,
      "slo": {"ttft_s": 10, "gap_s": 5, "e2e_s": 30},
      "input": {"question": "What does the supplied document say?", "top_k": 1}
    }
  ]
}
```

Coding inputs use `input: {"task": "...", "code": "..."}` and optional
`history`, a list of `{role, content}` text messages. Prepared plans have exactly
`schema_version`, `model`, `max_concurrency`, and `requests`. Each prepared row
replaces `input` with `messages` and retains the other request fields. API callers
may construct this private plan directly with the two message builders.

Inputs reject unknown fields, duplicate JSON keys, non-finite numbers, invalid
types and decreasing arrivals. The supported transport payload contains one
choice, text messages, `temperature: 0`, `stream: true`, and requested usage.

| Bound | Maximum |
| --- | ---: |
| Requests per plan | 1,000 |
| Private tenant aliases | 32 |
| Concurrent client requests | 128 |
| Last planned arrival | 3,600 s |
| Per-request deadline budget | 600 s |
| Private plan input | 16 MiB |
| Encoded request body | 1 MiB |
| Documents / one document / corpus | 128 / 64 KiB / 1 MiB |
| Retrieved documents | 16 |
| Client observation journal | 100,000 events / 64 MiB |

These client limits do not enlarge gateway tenant limits. A configured gateway
can reject a valid client request whose body/output budget exceeds that tenant's
policy. The rejection remains an offered failure.

## Connect to a deployed service

Use the separate service/development environment with `.[service]` installed.
The application credential file is a mode-0600 JSON object mapping each private
plan tenant alias to its existing generation bearer token. Every plan alias
must appear exactly once; unrelated aliases are rejected. The tokens must
already have matching tenant verifiers in the gateway configuration, as
described in [SERVICE_TENANCY.md](SERVICE_TENANCY.md).

For example, create a credential mapping from two **existing** private `service
keygen` files without printing their token values:

```python
import json
import os
from pathlib import Path

mapping = {
    "developer": json.loads(Path("runs/private/developer-key.json").read_text())["token"],
    "knowledge": json.loads(Path("runs/private/knowledge-key.json").read_text())["token"],
}
path = Path("runs/application-private/credentials.json")
descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(descriptor, "w") as stream:
    json.dump(mapping, stream)
```

Execute a fresh run against the [TLS deployment](SERVICE_STACK.md):

```bash
python -m specpilot application run \
  --plan runs/application-private/plan.json \
  --base-url https://localhost:18443 \
  --credentials-file runs/application-private/credentials.json \
  --ca-file runs/private/trusted-ca.crt \
  --output-dir runs/application-result-001

python -m specpilot application report \
  --run-dir runs/application-result-001
```

Omit `--ca-file` when the system's normal trust store already trusts the server.
HTTPS always verifies the chain and hostname; there is no insecure verification
switch. Plain HTTP is accepted only for the literal addresses `127.0.0.1` and
`::1`. URLs may name the gateway root or `/v1`; embedded credentials, arbitrary
paths, query strings and fragments are rejected. Redirects, environment proxies,
cookie persistence and automatic retries are disabled.

`run` and `report` exit **0** only when evidence/accounting is complete and every
offered request passes its declared SLO; they exit **1** for an observed failure,
missing result or SLO miss, and **2** for invalid input or an operational error.
A caller interrupt exits **130**. Intentionally injected failures can therefore
produce fully valid evidence with a nonzero application gate. The cloud
acceptance checks those expected outcomes explicitly through the Python API.

### Streaming into an application

The batch CLI deliberately prints a body-free report. A product can receive and
render text through the async callback while preserving the same transport and
deadline behavior:

```python
import asyncio
from specpilot.application import load_application_credentials, run_application
from specpilot.application_workload import load_application_plan

async def display(request_id, text):
    # Application-owned output; text is not included in SpecPilot evidence.
    print(request_id, text, flush=True)

async def main():
    report = await run_application(
        load_application_plan("runs/application-private/plan.json"),
        base_url="https://localhost:18443",
        credentials=load_application_credentials("runs/application-private/credentials.json"),
        ca_file="runs/private/trusted-ca.crt",
        output_dir="runs/application-result-002",
        on_content=display,
    )
    print(report["slo_attainment_offered"])

asyncio.run(main())
```

The callback must cooperate with asyncio cancellation and avoid blocking the
event loop. Its awaited processing consumes the same deadline; a callback may
see partial text before a later stream failure. Render success only after the
returned request outcome is `completed`. No response text is saved by this runner.

## Scheduling and SLO definitions

The public schedule is written before the run clock starts. All logical requests
are registered before any is dispatched. Arrivals depend on their planned
offsets, not on previous completions; a full client pool cannot silently stretch
the offered workload or omit demand. Local queue time consumes the same
per-request deadline as connection, TLS, headers, response reads and callbacks.
Queue expiry records a terminal with **no HTTP attempt**. External cancellation
closes started calls and keeps future unobserved arrivals missing rather than
inventing future terminal timestamps.

Every request passes SLO only when all of the following hold:

1. The stream has valid nonempty text, a successful finish, requested usage and
   a framed `[DONE]`, followed by successful context cleanup.
2. Planned-arrival-to-first-content time is at most `ttft_s`.
3. Maximum observed content-event gap or final stream stall is at most `gap_s`.
4. Planned-arrival-to-request-terminal time is at most `e2e_s` and the absolute
   planned-arrival deadline budget.

TTFT is an HTTP client observation, including local queue and connection time;
it does not isolate engine prefill. A streamed content event is not necessarily
one token. The final stall covers last observed content to attempt termination;
request E2E additionally covers the request terminal. Missing measurements remain
null, never zero.

SLO attainment is `good_requests / offered`, including HTTP 429/503, network and
TLS failures, deadlines, cancellations, incomplete streams and missing outcomes.
Goodput is `good_requests / full_run_duration`; incomplete accounting makes rates
unavailable. Groups use their own offered denominator but the same complete run
clock. Reported overall, per-tenant and per-workload distributions distinguish
all observed outcomes from the completed subset. Small-run percentiles are
descriptive, with no stable tail-capacity or improvement claim.

## Retained evidence and replay

| File | Scope |
| --- | --- |
| `plan.json` | Fixed public schedule with generated `r000001` request IDs and `t001` tenant aliases, workload enum and numeric budgets. |
| `observations/journal.json`, `events.jsonl` | Existing strict schema-1 body-free journal, with producer `application_client`, actual attempt/terminal events and retained partial failures. |
| `delivery.json` | Local IDs, one attempt identity, outcome and optional validated 32-hex gateway correlation ID. No upstream response ID. |
| `run.json` | Exact size/SHA-256 references for the schedule, deliveries and two journal files. |
| `report.json` | Derived output; `application report` recomputes without trusting this saved summary. |

The canonical `schedule_sha256` binds only the public schedule/policy.
`plan_file_sha256` separately identifies the retained JSON bytes. Neither binds
omitted private prompts, model names, credentials or retrieved documents. The
local hashes are consistency checks, not signed source attestation or proof of
the historical TLS peer. Endpoint and CA paths are not copied into evidence.
The Docker acceptance separately verifies the actual TLS path and exact private
fixture payloads in memory, then removes those inputs.

Replay refuses changed files, symlinked evidence, unknown or duplicate request
IDs, shifted planned times, more than one attempt, and delivery/journal
disagreement. A valid partial capture still reports every offered request and
missing outcome. An invalid or exhausted recorder cannot yield an accepted run.
Audit writes are flushed, with no fsync/crash-durability guarantee.

## Hosted deployment acceptance

`.github/workflows/application-acceptance.yml` builds and starts the actual
Nginx, SpecPilot, Prometheus and Grafana deployment. It runs the new application
client through verified TLS with two generation tenants. Its upstream verifies
the complete expected request payload in memory rather than accepting arbitrary
text and returning an unconditional success.

The fixed protocol covers balanced coding/RAG requests, controlled tenant
overload, a complete response that misses its stream-gap SLO, client-pool expiry,
partial-stream timeout, malformed stream, recovery and wrong-CA rejection.
Controlled holds are released using observed state barriers; the public arrival
schedule remains fixed. Each application journal is replayed and correlation IDs
are reconciled with the closed gateway journal and actual upstream attempt counts.
Direct counters, Prometheus and Grafana queries must agree.

Private inputs, tokens, certificate keys, prompt/answer canaries and raw process
output stay outside the uploaded directory. The validator removes owned service
and one-off containers, closes private inputs, scans canaries and seals a bounded
artifact manifest. An independent hash/privacy/budget gate precedes upload;
failed validation is not converted to success by retaining sanitized diagnostics.

This short integration gate complements the separately accepted dev11
[two-hour deployment protocol](SERVICE_SOAK.md). A routine application PR does
not repeat the full two-hour run. The new workflow's own execution records are
the evidence for this increment; historical soak numbers apply to their tested
source revision.

## Remaining product gates

The next cloud increment is repeatable deployment-configuration comparisons and
application SLO regression decisions, including all offered requests and paired
run-level uncertainty. Real retrieval/answer-quality datasets and a compatible
tool-using client require their own contracts. Public certificate operations and
external notification delivery remain separate deployment work.

Driver-dependent native qualification, model-weight verification, actual engine
readiness, RTX 5090 D resource release, MTP correctness and model-performance
comparisons remain hardware gates. None of the synthetic response delays or
small workload counts here are evidence of model speed, cost savings or
production capacity.
