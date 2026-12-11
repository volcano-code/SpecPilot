# TLS and monitoring deployment

Dev10 adds a reusable Linux deployment bundle and an actual four-container cloud
acceptance gate. Nginx terminates TLS and forwards the supported text-stream API;
Prometheus scrapes authenticated gateway metrics; Grafana provisions a datasource
and operational dashboard. The upstream remains one separately configured
loopback engine. This stage exercises a synthetic HTTP/SSE engine on a hosted
CPU runner. It does not attest a real model or GPU.

## Deployment boundaries

| Component | Default listener | Responsibility |
| --- | --- | --- |
| Nginx | `127.0.0.1:18443`, HTTPS | Certificate termination, bounded HTTP parsing and streaming proxy |
| SpecPilot | `127.0.0.1:18080`, HTTP | Bearer roles, tenant admission, request deadline, audit and metrics |
| Prometheus | `127.0.0.1:19090`, HTTP | Authenticated metrics scrape, recording rules and alert evaluation |
| Grafana | `127.0.0.1:13000`, HTTP | Password-protected operational dashboard |
| Engine | Separately configured loopback port | Model execution; not included in the bundle |

All containers use Linux host networking. The gateway and monitoring listeners
remain loopback. Only the proxy's IP binding is configurable; changing it to a
nonloopback address requires an appropriate certificate and operator-managed
network access. Port publishing does not apply to this profile. These containers
share a host network namespace and are not a mutually isolated tenant sandbox.

The proxy routes `POST /v1/chat/completions` and minimal `GET /healthz` and
`GET /readyz` responses. `/status`, `/metrics` and all other routes return 404 at
the proxy. Health/readiness retain their admission-only semantics: they do not
test engine model readiness. A valid tenant key is required for generation;
admin keys are reserved for management and cannot generate.

Nginx forwards only the gateway's supported application headers and its own
parsed body framing. Caller tenant selectors and forwarding headers are not
passed through. Request and response buffering, proxy retries, response caching
and compression are disabled. Closing a client connection can propagate to the
gateway and upstream instead of leaving an intentional background generation.
The acceptance suite checks early SSE delivery while the fixture is still held,
upstream socket closure, and capacity reuse through the real TLS proxy.

The gateway's absolute deadline begins when its ASGI request handling starts,
after TLS and request headers. It covers body receipt, admission, upstream,
downstream and finalization. Nginx's 10-second header/initialization timeout and
its `ceil(gateway_timeout) + 10` second body/proxy/send idle timers are separate
bounds. Idle timeouts do not establish a whole TLS-to-last-byte deadline. A real
incomplete-body TLS test verifies that a caller's shorter supported gateway
timeout can expire before the rest of the body arrives.

## Prepare a private bundle

Use a nonroot Linux operator, Docker with Compose v2, and a separate SpecPilot
service/development environment. The [tenant guide](SERVICE_TENANCY.md) creates
`ci-results/service-keys/admin.json`, tenant key files and `gateway.json`.
Configure the intended engine alias/address and add bounded operational logging
as shown in the [operations guide](SERVICE_OPERATIONS.md). Keep this environment
separate from the frozen SGLang environment.

Prepare a TLS certificate chain and matching unencrypted PEM private key. Use
the actual hostname clients will verify. The generator checks that the key and
certificate can be loaded together, but does not certify trust, hostname,
expiration, revocation or renewal. Supply your trusted CA to clients; the CI-only
ephemeral CA is not a public deployment certificate.

The following uses the requested `/data` location. Its parent must already be
writable by the operator; the bundle destination itself must not exist.

```bash
export SPECPILOT_STACK_ROOT=/data/SpecPilot_Development/service-stack
install -d -m 700 "$SPECPILOT_STACK_ROOT" "$SPECPILOT_STACK_ROOT/inputs"

python - <<'PY'
import os
from pathlib import Path
import secrets

root = Path(os.environ['SPECPILOT_STACK_ROOT'])
fd = os.open(root / 'inputs/grafana-password', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, 'w') as output:
    output.write(secrets.token_urlsafe(32) + '\n')
PY
```

Place the prepared certificate at `inputs/server.crt` and its private key at
`inputs/server.key`, both under the private parent. The Grafana password is a
raw 16–256 character printable ASCII file, with an optional final newline.
The Prometheus credential input is the existing admin **keygen JSON**; a tenant
key or token/hash mismatch is rejected. Neither credential is a CLI argument.

Build the service image from the reviewed checkout. Resolve explicit third-party
tags to registry-observed immutable identities before bundle creation:

```bash
docker build -t specpilot-service:0.6.0.dev13 .
docker pull nginx:1.30.8
docker pull prom/prometheus:v3.16.0
docker pull grafana/grafana:13.3.2

export SPECPILOT_SERVICE_IMAGE=$(docker image inspect --format '{{.Id}}' specpilot-service:0.6.0.dev13)
export SPECPILOT_PROXY_IMAGE=$(docker image inspect --format '{{index .RepoDigests 0}}' nginx:1.30.8)
export SPECPILOT_PROMETHEUS_IMAGE=$(docker image inspect --format '{{index .RepoDigests 0}}' prom/prometheus:v3.16.0)
export SPECPILOT_GRAFANA_IMAGE=$(docker image inspect --format '{{index .RepoDigests 0}}' grafana/grafana:13.3.2)

python -m specpilot service bundle \
  --config "$SPECPILOT_SERVICE_DIR/config/service.json" \
  --output-dir "$SPECPILOT_STACK_ROOT/deployment" \
  --tls-cert "$SPECPILOT_STACK_ROOT/inputs/server.crt" \
  --tls-key "$SPECPILOT_STACK_ROOT/inputs/server.key" \
  --admin-key-file ci-results/service-keys/admin.json \
  --grafana-password-file "$SPECPILOT_STACK_ROOT/inputs/grafana-password" \
  --service-image "$SPECPILOT_SERVICE_IMAGE" \
  --proxy-image "$SPECPILOT_PROXY_IMAGE" \
  --prometheus-image "$SPECPILOT_PROMETHEUS_IMAGE" \
  --grafana-image "$SPECPILOT_GRAFANA_IMAGE"
```

`SPECPILOT_SERVICE_DIR/config/service.json` is the authenticated, logging-enabled
configuration prepared by the operations guide. Images must be `repo@sha256:...`
or local `sha256:...` image IDs. Mutable tags are rejected by the bundle command;
the command itself does not pull or inspect images. Local IDs require that image
to remain available on the deployment daemon. The external tags above were
selected from the official stable release pages on 2026-12-07; each acceptance
run records the digests it actually pulled. Service build/runtime transitive
dependencies are recorded, not completely hash-locked.

The command reads bounded regular input files once, rejecting symlinks in their
paths. It publishes one new directory atomically without replacing an existing
destination, including an empty directory or symlink. All generated directories
use mode 0700 and files 0600. A root caller must explicitly select a nonroot
`--uid` and `--gid`; normal callers use their own identity. Configured ports must
be unprivileged, distinct, and separate from the engine upstream port.

The JSON response is a public preparation report. Its `secrets_included=false`
and `credential_verifiers_included=false` describe that report, **not the private
bundle**. The bundle necessarily contains the copied certificate key, admin
token, Grafana password and verifier-bearing service configuration. Do not
commit, upload, print or share the bundle as a CI artifact. Its configuration
hash binds public policy only, not the actual credential values. A preparation
pass explicitly keeps container, upstream, model and GPU verification false.

## Start, inspect and preserve state

```bash
docker compose --project-name specpilot-stack \
  --file "$SPECPILOT_STACK_ROOT/deployment/compose.json" up -d

curl --fail --cacert /path/to/trusted-ca.pem https://localhost:18443/readyz

docker compose --project-name specpilot-stack \
  --file "$SPECPILOT_STACK_ROOT/deployment/compose.json" ps

docker compose --project-name specpilot-stack \
  --file "$SPECPILOT_STACK_ROOT/deployment/compose.json" stop
```

All four services run nonroot with a read-only root filesystem, dropped
capabilities, no-new-privileges, bounded PID count, a private temporary filesystem
and bounded Docker log rotation. Bind mounts grant each service only its
configuration, required secret files and writable state. Prometheus/Grafana see
the public monitoring subtree rather than the complete bundle. Nginx access
logging is off; its raw request errors are suppressed. Retained operational
evidence comes from the gateway's body-free journal and logs.

Grafana is available on `http://127.0.0.1:13000` with user `admin` and the private
password file's contents. Use a private tunnel for remote administration; the
bundle does not expose its login through TLS. Anonymous access, signup, external
telemetry, plugin preinstallation and public dashboards are disabled. The
password file initializes the admin password on a fresh Grafana database;
changing it alone does not rotate an existing database's password. Manage an
existing Grafana password through Grafana's supported administration process.

Persistent state lives under `state/gateway`, `state/prometheus` and
`state/grafana`. Gateway restarts create new audit run directories and preserve
old ones. Never delete a running deployment directory or repoint an active
gateway's state. A full rollback needs the previously verified images and
compatible configuration/state; image downgrades do not guarantee compatibility
with an already migrated Grafana or Prometheus database. Keep verified backups
before upgrades. Audit history is not automatically pruned. Prometheus has
24-hour/256 MB TSDB retention settings; this is not an absolute disk quota because
WAL/head and filesystem overhead also consume storage.

## Monitoring behavior

Prometheus scrapes every five seconds with a separately mounted admin token.
Its rules evaluate every five seconds. Recording rules retain distinct global
and tenant families for completion/failure rates and per-outcome p95 request
lifetimes. These lifetimes include gateway work; they do not measure model TTFT,
GPU decode time or released KV memory.

| Alert | Condition and hold |
| --- | --- |
| `SpecPilotScrapeUnavailable` | Gateway scrape fails for 15 seconds |
| `SpecPilotAdmissionUnavailable` | Scrape succeeds but admission is unready for 15 seconds |
| `SpecPilotRequestFailures` | Failure ratio exceeds 20% and failure rate exceeds 0.1/s over a two-minute rate window, held for 30 seconds |
| `SpecPilotQueueSaturated` | A configured nonzero queue is full while admission is ready, held for 30 seconds |

The dashboard includes readiness, active/queued limits, completion/failure and
rejection rates, global/tenant p95 and tenant controls. Its datasource UID is
`specpilot-prometheus`; dashboard UID is `specpilot-service`. There is no
Alertmanager, pager, email delivery or GPU exporter in this deployment. Alert
evaluation and firing/recovery are checked; notification delivery is not.

## Actual cloud acceptance

```bash
python scripts/validate_service_stack.py --output-dir ci-results/service-stack-local
python scripts/validate_service_stack.py --verify-artifacts ci-results/service-stack-local
```

This requires a working Linux Docker/Compose daemon and OpenSSL. Missing Docker
fails the gate; unit fixtures never stand in for deployed integration. The
dedicated `Service TLS and monitoring acceptance` workflow builds the actual service image,
pulls the three explicit versions, resolves immutable digests, creates a private
temporary CA/leaf certificate and starts the generated Compose deployment.

Acceptance checks verified TLS success and rejection for wrong trust/hostname,
auth and route boundaries, unbuffered early SSE, deadline/disconnect/malformed
stream recovery, an incomplete request body deadline, authenticated live metric
scrapes and query agreement, actual PromQL rule tests, Grafana authentication,
provisioned dashboard/datasource and a backend datasource query. Stopping the
gateway must make the real scrape alert fire; restarting must recover scrape
health and resolve it. Closed gateway captures are independently replayed.

Each run records its source/head/tree, immutable images, runtime checks and
measured timings. Private inputs and raw container output stay outside retained
evidence. Credential/content-canary scanning and a separate hash-manifest check
gate the upload. An acceptance failure remains a failed job even if sanitized
failure diagnostics can be retained. Artifact retention is 14 days.

This bounded run is separate from the dev11 [measured two-hour soak](SERVICE_SOAK.md),
which adds sustained work, periodic faults/restarts, per-lifetime resource checks
and finite evidence budgets. Public domain/TLS operations, certificate renewal,
notification routing, behavior beyond the measured envelope, engine/model
readiness, GPU cancellation/resource release and real workload performance
remain further gates.

## Primary references

- [Nginx proxy buffering, retries and timeouts](https://nginx.org/en/docs/http/ngx_http_proxy_module.html)
- [Nginx HTTP core timeouts](https://nginx.org/en/docs/http/ngx_http_core_module.html)
- [Prometheus scrape configuration](https://prometheus.io/docs/prometheus/latest/configuration/configuration/)
- [Prometheus rule unit tests](https://prometheus.io/docs/prometheus/latest/configuration/unit_testing_rules/)
- [Grafana provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/)
- [Grafana file configuration providers](https://grafana.com/docs/grafana/latest/setup-grafana/configure-grafana/)
- [Docker Compose host networking](https://docs.docker.com/reference/compose-file/services/#network_mode)
