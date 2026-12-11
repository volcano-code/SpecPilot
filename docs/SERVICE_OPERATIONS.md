# Service operations and deployment

Dev9 adds admin-only Prometheus exposition, bounded rotating operational logs,
single-owner persistent service state and a Linux container deployment. The
gateway remains a single-process, loopback text-stream service with one configured
backend. GPU/model execution and the separate engine environment have independent
validation gates.

## Runtime metrics

`GET /metrics` returns Prometheus text 0.0.4 with explicit content type
`text/plain; version=0.0.4; charset=utf-8`. In bearer mode, an admin key is
required: tenant keys receive 403, and missing/invalid keys receive 401. Local
mode exposes metrics within its loopback profile. Scrapes never contact the
backend, read journals, or register generation requests. Authentication failures
and successful scrapes update only aggregate access counters.

| Family | Meaning |
| --- | --- |
| `specpilot_service_ready`, `..._lifecycle` | Admission readiness and one-hot lifecycle; no model readiness inference |
| `specpilot_service_requests_*_total` | Process-local request counters |
| `specpilot_service_admission_*` | Active, queued and live tickets, limits, peaks and fixed admission counters |
| `specpilot_service_access_*_total` | Authentication, authorization, generation, status and metrics access counters |
| `specpilot_service_request_duration_seconds` | Terminal HTTP lifetime histogram by fixed outcome |
| `specpilot_service_tenant_*` | Separate tenant counter/gauge/histogram families, labelled by configured alias and fixed outcome |

Global and tenant families are separate to prevent double counting when summing
a global family. Counters reset on restart. Histogram timing runs from generation
dispatch to terminal finalization, including body processing, admission, streaming,
backpressure and cleanup. It is neither GPU decode latency nor model TTFT. Outcome
precedence matches the finalizer. An observation-recording failure is exported as
`internal_error`, consistently with the failed-request counter, even if successful
HTTP bytes were already delivered; those delivered bytes cannot be retracted.

The registry retains aggregate bins, not request samples. There are 13 fixed
outcomes and 15 finite bounds from 5 ms to 3,600 s, plus `+Inf`. At most 128 tenant
aliases produce 34,453 samples across 74 families; local mode produces 277 samples
across 40 families. Prompts, responses, request IDs, URLs, model aliases, keys and
verifiers never become metric labels. Use sensible scrape intervals, especially
with the maximum tenant count.

An existing Prometheus process in the same Linux host network namespace can use:

```yaml
scrape_configs:
  - job_name: specpilot
    scrape_interval: 15s
    metrics_path: /metrics
    authorization:
      type: Bearer
      credentials_file: /etc/prometheus/specpilot-admin-token
    static_configs:
      - targets: ['127.0.0.1:18080']
```

The credential file contains only the generated admin token, not the JSON key
file, and is readable only by the Prometheus operator/process. The dev10
[stack guide](SERVICE_STACK.md) supplies the actual Prometheus/Grafana and TLS
proxy deployment; this guide documents their underlying gateway contracts.

```promql
rate(specpilot_service_requests_completed_total[5m])
specpilot_service_admission_queued
histogram_quantile(0.95, sum by (le) (
  rate(specpilot_service_request_duration_seconds_bucket{outcome="completed"}[5m])
))
sum by (tenant_id) (rate(specpilot_service_tenant_requests_failed_total[5m]))
```

## Operational logs and audit retention

Add this optional field to the service configuration:

```json
"operational_log": {"max_bytes": 1048576, "backup_count": 3}
```

Omission preserves the legacy `service serve` profile. Explicit null, unknown
fields, noninteger values and out-of-range limits are rejected. Each file is
bounded to 1 KiB–4 MiB, with 1–8 backups: at most nine files / 36 MiB per run.
Defaults retain at most four files / 4 MiB.

Each run owns a new private `operational/` directory. `events.jsonl` is current;
`.1` through the configured backup count hold older segments. Directories use
0700 and files use 0600. Rotation occurs before the byte limit is exceeded and
touches only the writer's fixed files. Final metadata records rotations, retained
and dropped records, file sizes and SHA-256 hashes. Close verifies retained bytes
against the writer's accounting.

Records contain sequence/time, fixed lifecycle or terminal outcome, opaque local
request ID, optional configured tenant alias and elapsed seconds. No arbitrary
exceptions, headers, keys, prompts or generated text are stored. There are no
per-chunk or per-authentication-failure records. Logging failures stop admission
and prevent run acceptance; already delivered client responses remain delivered.
A `service_closed` record marks completed request/audit shutdown. It alone cannot
certify subsequent log sealing or final report persistence: acceptance also
requires the final `run.json`, verified log metadata and replayed audit capture.

The complete `observations/` audit journal is independent and is never truncated
by operational rotation. Audit event/byte/request limits remain finite and fail
closed on exhaustion. All prior run directories, including interrupted captures,
are preserved on restart. Total history across restarts is not automatically
size-capped: operators archive verified closed runs and manage free space. This
does not provide indefinite operation with finite audit storage or crash-durable
acceptance after power loss.

## Managed start and restart

```bash
python -m specpilot service managed \
  --config /path/to/private/service.json \
  --state-dir /path/to/private/state --port 18080
```

This Linux profile requires bearer authentication and operational logging. State
and `state/runs` directories must belong to the running uid with mode 0700. An
exclusive filesystem lock prevents a second owner of the same state; process
exit/crash releases the lock and its persistent inode is kept. Each launch uses
a new `state/runs/<uuid>/`. Existing captures are never reopened for append. The
policy is loaded and validated once before state acquisition.

Use a local filesystem with working `flock`, exclusive creation and hard links.
This is a single local owner, not a distributed lease or HA controller.

## Linux container procedure

The image installs the service wheel and HTTP dependencies, runs nonroot, and
executes the managed CLI directly as PID 1. It includes no model weights, engine
installation, source checkout, runtime credentials or evidence. The build context
is allowlisted. CI resolves the official Python tag to an observed registry digest
and records it with image identity and installed package versions. The entire
service/build dependency graph is not hash-locked: byte-identical rebuilds on a
later date are not claimed.

Use the authenticated configuration generated in [the tenant guide](SERVICE_TENANCY.md).
Set its model/upstream to a separately validated engine before real inference.
The following uses the requested `/data` location; it must be writable by the
intended nonroot operator.

```bash
export SPECPILOT_SERVICE_DIR=/data/SpecPilot_Development/service
install -d -m 700 "$SPECPILOT_SERVICE_DIR" "$SPECPILOT_SERVICE_DIR/config" "$SPECPILOT_SERVICE_DIR/state"

python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['SPECPILOT_SERVICE_DIR'])
config = json.loads(Path('ci-results/service-keys/gateway.json').read_text())
config['operational_log'] = {'max_bytes': 1048576, 'backup_count': 3}
fd = os.open(root / 'config/service.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, 'w') as out:
    json.dump(config, out, indent=2)
    out.write('\n')
PY

python -m specpilot service validate --config "$SPECPILOT_SERVICE_DIR/config/service.json"
docker build -t specpilot-service:0.6.0.dev10 .
docker run -d --name specpilot-service \
  --network host --user "$(id -u):$(id -g)" \
  --read-only --tmpfs /tmp:rw,noexec,nosuid,size=16m \
  --cap-drop ALL --security-opt no-new-privileges:true \
  --mount "type=bind,src=$SPECPILOT_SERVICE_DIR/config,dst=/config,readonly" \
  --mount "type=bind,src=$SPECPILOT_SERVICE_DIR/state,dst=/state" \
  specpilot-service:0.6.0.dev10

curl --fail http://127.0.0.1:18080/readyz
docker stop --time 15 specpilot-service
docker start specpilot-service
```

Run as a nonroot Linux operator; `--user` must select the private state/config
owner. Host networking preserves both loopback endpoints. The app still binds
only `127.0.0.1`. Port publishing (`-p`) does not apply in host mode. This is not
an Internet-facing deployment.

After stop, inspect the newest `run.json` and independently replay `observations/`.
Uvicorn may re-raise SIGTERM after cleanup: a subprocess reports -15, or Docker
143. Acceptance requires final capture/cleanup evidence as well as an expected
exit status. Rollback uses a previously verified local image and compatible
private policy with a new run directory, preserving previous evidence.

## Cloud acceptance and remaining gates

```bash
python scripts/validate_service_operations.py --output-dir ci-results/service-operations-local
python scripts/validate_service_deployment.py --output-dir ci-results/service-deployment-local
```

The first starts real Uvicorn and HTTP fixtures. Default 24 cycles produce 96
requests across success, malformed stream, timeout and disconnect outcomes. It
measures elapsed time, verifies capacity recovery, checks metrics against
independently expected counts, exercises rotation and replays the full audit.
This is bounded repeated-fault acceptance, not a two-hour soak or throughput test.

The second requires a Linux Docker daemon. The hosted deployment workflow builds
and starts the real image, checks nonroot execution/read-only mounts, auth and
metrics, graceful shutdown, concurrent-owner refusal and restart preservation.
Secret configuration remains outside retained artifacts, which are scanned for
credential canaries. CPU and deployment artifacts expire after 14 days; reviewed
source/docs and PR summaries remain in Git.

Dev10 extends this with actual [TLS/monitoring integration](SERVICE_STACK.md).
Pending gates: measured two-hour soak, public certificate operations and alert
notification routing, engine/model health integration, GPU cancellation and
memory release, real model workloads and performance comparisons. Production
readiness is not established by these bounded increments.

## Protocol references

- [Prometheus exposition formats](https://prometheus.io/docs/instrumenting/exposition_formats/)
- [Prometheus scrape configuration](https://prometheus.io/docs/prometheus/latest/configuration/configuration/)
- [Docker host networking](https://docs.docker.com/engine/network/drivers/host/)
- [Docker image build practices](https://docs.docker.com/build/building/best-practices/)
