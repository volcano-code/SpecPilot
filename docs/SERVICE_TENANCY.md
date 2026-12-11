# Authenticated tenant admission

Dev8 adds bearer API keys and per-tenant controls to the existing single-worker
[text-stream gateway](SERVICE_GATEWAY.md). A configured alias owns its active
requests, queue, request-credit bucket, body/output limits and deadline. Multiple
keys for that alias share all of those controls.

This is a gateway access boundary for a local deployment. The listener and
upstream remain on loopback. It does not provide OAuth issuance, JWT, SSO, TLS,
distributed quota storage, engine resource isolation or billing.

## Access modes and roles

Omitting `access` preserves the dev7 local profile. Explicit `{"mode":"local"}`
has the same behavior and cannot contain tenants or credentials. A malformed
access object, unknown mode, or explicit `access: null` is rejected; none falls
back to local mode. Bearer mode requires an admin verifier and at least one
tenant. Configuration files have a 256 KiB limit.

| Route | Local mode | Bearer mode |
| --- | --- | --- |
| `GET /healthz`, `GET /readyz` | Minimal public response | Same minimal public response, without capacity or tenant data |
| `GET /status` | Gateway status | Tenant key: own counters/limits only; admin key: complete gateway status |
| `GET /metrics` (dev9) | Loopback operational metrics | Admin key only; tenant keys receive 403 |
| `POST /v1/chat/completions` | Existing anonymous profile | Tenant key required; an admin key cannot generate |

Only one `Authorization: Bearer <key>` header is accepted. Header names and the
Bearer scheme are case-insensitive; keys are case-sensitive. The key is 43–128
URL-safe ASCII characters, with exactly one space after the scheme and no
surrounding whitespace. Duplicate, missing, malformed and unknown credentials
receive the same 401 error and a `WWW-Authenticate: Bearer realm="specpilot"`
challenge. A recognized admin key used for generation receives 403.

Client tenant headers have no authority. A tenant label in a generation JSON
body is an unsupported field and is rejected. The configured key identifies the
tenant; the backend receives independently constructed headers without caller
credentials. Tenant status responses do not include other tenants, global
request counters, authentication counters or a credential verifier.

The authentication scan hashes the supplied key and compares every configured
verifier with `hmac.compare_digest`. Configuration is bounded to 128 aliases,
1–4 keys per tenant and 1–4 admin keys. Verifiers must be unique across the whole
configuration, including admin keys. This describes the comparison primitive;
it is not a claim that an entire HTTP request has constant timing.

## Create credentials and a private configuration

Use the separate service/development environment from the gateway guide. The
frozen engine environment is not changed by these commands.

```bash
mkdir -p -m 700 ci-results/service-keys

python -m specpilot service keygen --output ci-results/service-keys/team-a.json
python -m specpilot service keygen --output ci-results/service-keys/team-b.json
python -m specpilot service keygen --output ci-results/service-keys/admin.json
```

Each new file contains `token` and `token_sha256`. The CLI prints only the
verifier and generation metadata. The helper uses 32 random bytes, writes a
private staged file, flushes/syncs/closes it, and publishes it using an exclusive
hard link. The final key file has mode 0600. Existing files and symlinks are not
replaced; failed staging does not publish a partially written destination. The
parent directory must already exist. This publication mechanism targets the
Linux service environment and requires a filesystem supporting hard links.

The following constructs a usable configuration from those generated verifiers,
without embedding any plaintext key in the configuration:

```bash
python - <<'PY'
import json
import os
from pathlib import Path

root = Path("ci-results/service-keys")
config = json.loads(Path("configs/service_local.json").read_text())

def verifier(name):
    return json.loads((root / f"{name}.json").read_text())["token_sha256"]

def tenant(name, *, rpm, burst):
    return {
        "tenant_id": name,
        "token_sha256": [verifier(name)],
        "max_active_requests": 2,
        "max_queued_requests": 8,
        "request_timeout_s": 60,
        "max_request_bytes": 262144,
        "max_output_tokens": 2048,
        "requests_per_minute": rpm,
        "burst": burst,
    }

config["access"] = {
    "mode": "bearer",
    "admin_token_sha256": [verifier("admin")],
    "tenants": [tenant("team-a", rpm=60, burst=4),
                tenant("team-b", rpm=120, burst=8)],
}
fd = os.open(root / "gateway.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "w") as output:
    json.dump(config, output, indent=2)
    output.write("\n")
PY

python -m specpilot service validate \
  --config ci-results/service-keys/gateway.json

python -m specpilot service serve \
  --config ci-results/service-keys/gateway.json \
  --output-dir ci-results/authenticated-session
```

The example retains the configured model alias `specpilot-target-only` and
upstream `http://127.0.0.1:30000`. Start and validate the engine separately. The
gateway does not infer an engine identity from a caller's credential.

Example client, with its key read from a file rather than placed in a command-line
argument:

```bash
python - <<'PY'
import http.client
import json
from pathlib import Path

key = json.loads(Path("ci-results/service-keys/team-a.json").read_text())["token"]
body = {"model": "specpilot-target-only", "stream": True, "max_tokens": 32,
        "messages": [{"role": "user", "content": "Reply briefly."}]}
connection = http.client.HTTPConnection("127.0.0.1", 18080, timeout=65)
try:
    connection.request("POST", "/v1/chat/completions", json.dumps(body),
        {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    response = connection.getresponse()
    print("HTTP", response.status)
    for line in response:
        print(line.decode("utf-8"), end="", flush=True)
finally:
    connection.close()
PY
```

Keep key files and operational configuration outside source control. The
`ci-results/` example paths are ignored by this repository. Production callers
need protected credential delivery and transport; bearer keys alone do not add
TLS. A future external deployment must also prevent callers from bypassing the
gateway to reach the raw engine endpoint.

## Policy and accounting semantics

Every tenant must explicitly supply these fields; unknown/missing keys fail
validation. Aliases use `[A-Za-z0-9][A-Za-z0-9._-]{0,63}` and should be opaque
operational labels, not personal identifiers.

| Tenant field | Bound / behavior |
| --- | --- |
| `tenant_id` | Unique configured alias, at most 64 characters |
| `token_sha256` | 1–4 unique lowercase SHA-256 verifiers |
| `max_active_requests` | 1–256, no greater than the global active limit |
| `max_queued_requests` | 0–4096, no greater than the global queue limit |
| `request_timeout_s` | Positive and at most the global request budget |
| `max_request_bytes` | 256–1048576, no greater than the global byte bound |
| `max_output_tokens` | 1–65536, no greater than the global output cap |
| `requests_per_minute` | Integer 1–100000, continuous refill rate for request credits |
| `burst` | Integer 1–100000, maximum request credits and initial balance |

There is one atomic admission gate, not two independently acquired semaphores.
An accepted reservation checks global and tenant capacities and charges one
tenant request credit without yielding. Every active slot includes upload/body
validation, upstream work, downstream backpressure and cleanup. Queued requests
also count toward both queue limits. The existing absolute deadline starts at
ASGI entry, including authentication, and a caller header can only shorten the
tenant's budget. Body limits cover declared Content-Length and streamed bytes;
an omitted `max_tokens` uses the tenant's cap.

Queue promotion chooses the oldest eligible waiting request. A tenant at its
active limit is skipped so that another tenant can use free global capacity.
FIFO is preserved within each tenant. This is not weighted fair queuing, a
minimum capacity reservation, or a measured latency-isolation guarantee. A
tenant may use its configured share, and the global queue can still become full.

The rate bucket refills continuously at `requests_per_minute / 60` credits per
second, up to `burst`. One credit means one accepted gateway reservation, not an
LLM token. This is not a fixed/rolling minute counter: bursts are intentionally
allowed. A successfully reserved request remains charged after body rejection,
expiry, disconnect or cancellation. Authentication failures, header validation
failures, and rejected capacity/rate offers do not consume a credit. A queued
request is charged once on reservation, never again on promotion.

| Rejection | HTTP result | Journal / backend behavior |
| --- | --- | --- |
| Invalid credential | 401 + challenge | Aggregate auth counter only; no body read, ticket or request journal entry |
| Admin attempts generation | 403 | Aggregate authorization counter only; no ticket or attempt |
| Tenant capacity full | 429 `tenant_capacity` | `quota_rejected`, no queue/admission/attempt |
| Request credits exhausted | 429 `rate_limited` + integer `Retry-After` | `quota_rejected`, no attempt |
| Global capacity full | 503 `overload` | `admission_rejected`, no attempt |

If tenant and global queue limits both reject, tenant capacity takes precedence.
Capacity is checked before the rate bucket. `Retry-After` estimates when one rate
credit can refill; it does not promise a future active slot. Counters and buckets
are per process and reset on restart. No distributed or durable quota is claimed.
Output limits constrain accepted requests; they are not measured GPU memory or
billable token budgets.

## Rotation, status and observation schema 3

For key rotation, generate a new key, add its verifier to the same alias, restart
with that configuration, and migrate callers. Remove the old verifier and restart
after migration. Both keys share the alias's limits. There is no hot reload or
zero-downtime rotation mechanism in this increment; restarting also resets the
request-credit bucket. Keep the admin verifier separate from every tenant key.

Admin status includes the global gate, per-tenant gate snapshots, per-tenant
generation counters and fixed authentication/authorization counters. Tenant
status includes only that alias's gate, generation counters and body/output/time
limits. `/readyz` retains operational readiness semantics; it does not check
credentials, upstream health or available capacity.

Bearer-mode journals use schema 3, producer
`service_gateway_authenticated`. A validated alias is bound at request
registration. `quota_rejected` is legal only before queueing/admission/attempts.
Replay adds `requests[*].tenant_id`, `counts.requests_quota_rejected`, and
per-observed-tenant counts, outcomes and gateway latency distributions. It
rejects malformed labels, excess tenant cardinality and invalid lifecycle
transitions. The label is a gateway-authentication assertion, not independent
proof of a real person's identity. Schema 1 and schema 2 keep their existing
report shapes and behavior.

Authentication failures are deliberately outside the per-request journal and
are recorded as fixed aggregate counters in status/final `run.json`. Their
supplied token or alleged tenant is never recorded. A clean schema 3 session
with zero authenticated generations can have a complete empty capture; that
does not attest successful authentication or exclude rejected credentials.
Global session journal bounds remain finite and recording failure still stops
admission. Rotation and durable export are subsequent work.

`service validate`, status, `run.json` and observation reports exclude credential
verifiers. The public configuration includes policy limits and key counts;
`config_sha256` hashes that public policy, excluding verifier values. It cannot
attest which keys were installed. `ServiceConfig.as_dict()` is an explicit private
configuration export and does include verifiers; use `summary()` for reporting.
The `keygen` command intentionally prints the newly created verifier for setup.
Prompts, completion text and authorization headers are absent from the journal.

## Cloud acceptance and remaining gates

```bash
python scripts/validate_tenancy.py --output-dir ci-results/tenancy-demo
```

The validator starts an actual Uvicorn process and a local HTTP fixture server with
ephemeral keys. It exercises authentication and roles, scoped status, eligible FIFO,
tenant/global capacity, burst rate limits, body/output/deadline limits,
disconnects, overlapping rotation keys and shutdown. It verifies upstream counts and headers,
replays schema 3 per-tenant records, checks resource release, and scans retained
reports/logs for key/verifier canaries. Credential-bearing staging lives outside
the uploaded artifact directory. A canary violation fails acceptance.

Both Python CPU CI jobs retain this evidence under `tenancy/`. Existing local
gateway and schema 1/2 evidence remain separate. These are actual software and
HTTP checks with synthetic upstream data; they do not execute a model or prove
engine abort, KV release, GPU isolation, throughput or production readiness.

Next work is deployment packaging, telemetry export/rotation and sustained
failure/soak acceptance. External access needs a designed TLS/network boundary;
engine resource accounting and performance need independent hardware evidence.

Protocol references: [Bearer usage and credential protection, RFC 6750](https://www.rfc-editor.org/rfc/rfc6750),
[429 and Retry-After, RFC 6585](https://www.rfc-editor.org/rfc/rfc6585).
