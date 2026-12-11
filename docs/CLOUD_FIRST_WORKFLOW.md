# Cloud-first engineering workflow

## Source of truth
GitHub is canonical. Local `/data/SpecPilot_Development/SpecPilot` is a hardware-validation checkout. The recovered source snapshot is documented in [SOURCE_PROVENANCE.md](SOURCE_PROVENANCE.md); it does not contain the user's original Git objects. Keep that local history intact when preparing a cloud-branch checkout.

Pending GPU checks do not block independent cloud implementation. Client
observations, service admission, deadlines, cancellation, deployment and experiment
integration can be implemented and tested with CPU HTTP/process fixtures. Their
GPU-dependent integration and performance claims still require the hardware gate.

## Runner allocation
| Work | Environment |
|---|---|
| Python unit tests, lint, package build | GitHub-hosted Actions |
| Source reading, code changes, PR review | Cloud development / GitHub PR |
| CUDA compilation without device execution | suitable build runner/container |
| CUDA kernel, SM120, CUDA Graph, NVFP4, FlashInfer execution | trusted RTX 5090 D or rented GPU runner |
| Large model download and benchmark | explicitly budgeted GPU machine, never ordinary PR CI |

GitHub-hosted runners do not provide an RTX 5090 by default. Any paid GPU runner must be verified for exact hardware before relying on it.

## Branch and PR policy
- `main`: releasable baseline.
- `research/phase1-cloud`: engine compatibility and Phase 1.
- `feat/<area>`: isolated implementation.
- PRs include design, tests, compatibility scope, rollback and benchmark impact.
- Never rewrite imported v0.5.0 history.
- Pin upstream engine tag, commit, source hashes and patch hashes.
- Never apply v0.5.22 patch to newer SGLang.

## CI security
- CPU CI uses GitHub-hosted runners.
- CPU development installs the separate `service` extra for actual Uvicorn/HTTPX gateway fixtures on Python 3.11 and 3.12. Do not install it into the frozen engine environment: the two direct service dependencies intentionally use separately tested versions. The resolved CPU package list is retained with each run.
- The separate `Phase 1 environment` workflow resolves a Python 3.12/Linux wheel graph and collects pinned upstream metadata on hosted Ubuntu 24.04. Its source checkout is read for byte verification; no model weights or engine dependencies are installed. Environment evidence is retained for 30 days, including blocked attempts.
- The `Phase 1 engine installation` workflow installs the accepted frozen lock in a new bounded venv on hosted Ubuntu 24.04. It audits RECORD and packaged source, then runs CPU native probes in a separate network namespace as the runner user. It retains reports/logs, not the multi-GiB venv or caches. It never downloads model weights or requests GPU inference. See the [qualification contract](PHASE1_ENGINE_QUALIFICATION.md).
- The managed engine layout preserves both original wheels in the identified DLPack/FlashInfer file collision. uv creates the initial flat installation; the final dependency check uses pinned external pip with `--python` so the approved additional import directory is visible. Recreate environments with the managed installer; do not run a new uv sync over a completed isolated layout.
- Accepted environment results are also committed under [`environment/phase1`](../environment/phase1/README.md), including the 207-package lock and complete original source/model verification archive. Artifact expiry does not remove this reviewed baseline. Subsequent network runs produce new candidates without rewriting it automatically.
- Only the engine metadata step explicitly receives the workflow's temporary `contents: read` token for `api.github.com`. Local collection remains anonymous by default; model collection and dependency resolution do not receive that token. No token value is saved in the evidence.
- The `Service container acceptance` workflow builds the real nonroot Linux service image on a hosted Docker runner, pins the observed Python base digest for that build, and retains image/dependency identity plus actual auth/metrics/shutdown/restart and mount-hardening checks. Secret configuration is kept outside the uploaded directory. This workflow deploys only CPU HTTP fixtures and retains artifacts for 14 days.
- The dev10 `Service TLS and monitoring acceptance` workflow consumes the generated private Compose bundle on a real hosted Docker runner. It resolves explicit Nginx/Prometheus/Grafana image tags to observed immutable digests, verifies the TLS stream path, authenticated scrapes, provisioned Grafana queries and actual outage alert firing/recovery. Management ports stay loopback; temporary CA/private keys, credentials and verifier-bearing configuration remain outside artifacts. A separate completed-scan/hash-manifest step gates the 14-day sanitized upload. This bounded CPU integration does not claim a public deployment or a two-hour soak. See [the deployment contract](SERVICE_STACK.md).
- The dev11 `Service sustained operation acceptance` workflow runs the same deployment through a fixed 180-second PR rehearsal or a separately triggered 7,200-second load profile. Pushes to `acceptance/service-soak-*` select the full profile; ordinary PR edits do not spend two hours per run. The source tree, measured duration, sustained completions, stream faults, expected process restarts, per-lifetime resource growth and complete capture replay must all agree. A separate privacy/budget/hash gate controls the 14-day artifact. See [the sustained-operation contract](SERVICE_SOAK.md); a short or failed run cannot set the two-hour completion flag.
- The dev12 `Application workload acceptance` workflow executes concrete coding/RAG text requests through the actual TLS stack with two tenants. The fixed offered plan is reconciled with client/gateway journals, including overload, local queue expiry, partial failures and complete-but-SLO-missing responses. Private tasks/credentials are excluded; an independent scan/hash/budget gate controls the sanitized upload. See [the application contract](APPLICATION_WORKLOADS.md).
- The dev13 `Application configuration comparison` workflow runs five planned baseline/candidate pairs through the actual TLS stack. It predeclares the complete run inventory and SLO policy, activates immutable admission configurations, starts a fresh gateway process per slot, reconciles client/backend/gateway observations and independently replays the comparison. Per-tenant/workload guards prevent pooled improvement from hiding a regression. Complete privacy, budget and hash checks gate the 14-day upload. See [the comparison contract](APPLICATION_COMPARISONS.md).
- GPU workflow is manual and uses dedicated `specpilot-gpu` self-hosted label.
- The current GPU workflow validates the legacy v0.5.22 path only. The modern Target-only adapter and CPU failure fixtures are implemented; modern GPU execution remains pending.
- The workflow references the `specpilot-gpu` environment; required reviewers and runner isolation must be configured separately before provisioning. Referencing the name alone does not configure protection.
- Never use `pull_request_target` to execute untrusted PR code on a privileged runner.
- Self-hosted GPU runners are isolated, have no production secrets and accept trusted branches only.
- Do not mount personal home directories or model credentials into untrusted jobs.

## Artifact policy
- No model weights or credentials in Git.
- No personal prompts in telemetry by default.
- Large model snapshots use immutable revisions and hashes.
- CPU fixtures are never called GPU measurements.
- Hosted CI retains modern Target-only fixture reports for success, identity mismatch, request timeout and forced cleanup under `phase1-runtime/`; the summary records artifact hashes and explicit fixture labels.
- The client observation gate retains real loopback success, partial-stream failure and queue-expiry journals plus independently replayed reports under `observability/`. These are labelled software fixtures with no GPU/model execution claim. New observation journals contain no prompt, response body, server response ID or credential; the legacy benchmark content log retains its separately documented redacted response text.
- The service gate retains eight real Uvicorn/HTTP scenarios under `service/`, including overload, queue expiry, disconnect, upstream timeout, malformed SSE and SIGTERM. Reports check actual backend request/closure counts, bounded admission, terminal records and released capacity. Synthetic fixture output is not engine throughput or GPU cancellation evidence.
- The authenticated tenant gate retains real Uvicorn/HTTP scenarios under `tenancy/`: credential/role boundaries, scoped status, eligible queue promotion, tenant/global capacity, rate limits, body/output/deadline budgets, disconnects, rotation and shutdown. Ephemeral credentials and verifier-bearing configuration are staged outside the uploaded directory and removed; retained reports/logs are scanned for canaries. A discovered leak fails acceptance even when the copied artifact is sanitized. Public policy projections do not bind the credential values.
- The dev9 `service-operations/` gate repeats 24 fault/recovery cycles (96 actual HTTP requests), checks histogram/counter agreement, operational rotation and intact audit replay. Measured elapsed time is reported; `two_hour_soak_completed` remains false.
- The dev10 `service-stack/` gate retains public provisioning files, observed image/source identities, real Prometheus/Grafana results, body-free closed captures and measured TLS/failure/alert timings. It tests the actual PromQL expressions using the deployed Prometheus image. Certificate trust and hostname are verified with a private ephemeral CA; no public-domain certificate or renewal result is inferred.
- The dev11 `service-soak/` gate retains bounded resource samples and progress, exact request/fault/restart counts and complete replayable captures from every expected lifetime. RSS, cgroup memory/tasks, immutable audit bytes, rotating logs and monitoring state have distinct scopes. Limits are an engineering envelope for the synthetic deployment; they do not establish GPU or workload capacity. Raw downloaded archives and runtime reports remain in ignored `ci-results/`; the reviewed PR records final-source run links and findings.
- CPU workflow artifacts have 14-day retention; the environment and installed-engine workflows use their separately configured 30-day retention. Public workflow links and reviewed PR summaries survive artifact expiry but cannot reconstruct expired raw archives.
- GPU reports record GPU, driver, CUDA, engine commit, model revision, quantization, backend, graph settings, memory and workload trace hash.

## Development loop
Feature branch -> code + CPU tests -> PR -> hosted CI -> review -> trusted GPU gate if needed -> merge -> release.
