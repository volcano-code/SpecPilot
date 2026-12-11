# SpecPilot

**Reproducible inference engineering on SGLang, with cloud-first development and explicit GPU validation gates.**

SpecPilot combines reproducible serving experiments, observed-round cost models, version-bound worker integration, and a growing deployment compatibility layer. Its service layer supplies bounded text-stream admission, deadlines, cancellation and authenticated tenant controls; engine resource accounting and observable policy fallback remain planned.

## Current state

The recovered v0.5.0 source and its original 407-test suite are now included. Development continues as **0.6.0.dev16**. Phase 1 includes strict deployment profiles and a modern v0.5.23 Target-only adapter with local asset layout checks, process-owned endpoints, validated streaming responses, absolute HTTP deadlines and bounded process cleanup. CPU tests exercise real localhost servers and child processes.

The [accepted cloud baseline](environment/phase1/README.md) resolved 207 packages, verified all 4,809 inventoried engine Python files and collected 19-file model metadata. The subsequent [installed-engine CPU qualification](environment/phase1/installation/README.md) passed on a real hosted runner: all 207 frozen packages installed, 77,460 hashed RECORD entries checked, 4,718 packaged Python files matched the pinned Git source, and eight native probes passed. One narrowly identified missing-driver diagnostic remains pending. Its dev5 software baseline passed 721 tests on each of Python 3.11 and 3.12. Real SM120 model execution remains pending.

The dev6 [client runtime observability increment](docs/RUNTIME_OBSERVABILITY.md) adds body-free request/attempt journals to the existing benchmark and modern Target-only smoke. It retains partial-stream failures and queue timeouts, reconstructs client latency and usage coverage from strict event replay, and fails capture acceptance on recording errors or missing terminals. CPU CI runs actual loopback SSE success/failure cases and an interrupted process. GPU validation remains separate, while independent service and observation development continues in the cloud.

The dev7 [ASGI gateway](docs/SERVICE_GATEWAY.md) serves a defined OpenAI-compatible text-stream subset through one configured loopback backend. It adds bounded active/queued requests, FIFO admission, a shared body/queue/upstream/downstream deadline, backpressure, disconnect cancellation and finite shutdown. Gateway observation schema 2 separates admission, backend attempts and downstream completion. CPU CI starts real Uvicorn processes and HTTP fixtures to exercise overload, timeout, disconnect, malformed streams and SIGTERM. GPU-side cancellation and engine capacity remain unverified.

The dev8 [tenant access layer](docs/SERVICE_TENANCY.md) adds opt-in bearer keys, separate admin/generation roles, scoped status, atomic global/per-tenant capacity and request-credit rate limits. An eligible tenant can use free capacity while another tenant is at its own active limit. Body/output/time limits, overlapping rotation keys and schema 3 per-tenant observations are covered by real HTTP fixtures. The default local profile remains explicit; distributed quotas and engine resource isolation remain pending.

The dev9 [service operations increment](docs/SERVICE_OPERATIONS.md) adds admin-only Prometheus metrics, rotating body-free operational logs, private managed restart state and a Linux container deployment. Global/tenant telemetry is bounded; operational log rotation preserves the complete audit journal. CPU fixtures check repeated fault recovery, while a dedicated hosted Docker workflow builds and exercises the actual image, including hardening, shutdown and restart preservation.

The dev10 [TLS and monitoring stack](docs/SERVICE_STACK.md) adds a private deployment-bundle command, immutable image references, Nginx streaming TLS, authenticated Prometheus scraping, recording/alert rules and a provisioned Grafana dashboard. A dedicated Compose acceptance workflow checks the real proxy, trusted and rejected TLS connections, streaming/fault recovery, live metrics and datasource queries, and an outage alert firing and resolving after restart. Management listeners stay loopback.

The dev11 [sustained deployment acceptance](docs/SERVICE_SOAK.md) adds a fixed two-hour load profile, periodic stream faults and gateway restarts, process-lifetime resource checks and finite evidence budgets. PRs run a three-minute rehearsal; the full profile runs separately on an acceptance branch. Each report records its actual monotonic duration, request and fault counts, resource samples and closed-capture replays. The two-hour completion flag requires the full measured protocol to pass; a rehearsal or interrupted run cannot establish it. Public certificate operations, alert notification routing and actual engine/GPU integration remain separate gates.

The dev12 [application integration](docs/APPLICATION_WORKLOADS.md) adds reusable async text clients, concrete coding-assistance and local-document retrieval builders, private task preparation, fixed-arrival multi-tenant execution and replayed all-offered SLO accounting. A dedicated hosted deployment gate checks actual client requests through TLS, tenant overload, queue expiry, partial failures, recovery and a complete response that misses its SLO. Prompt/document/response content and credentials stay outside retained application evidence. Model quality and GPU performance remain separate gates.

The dev13 [application comparison gate](docs/APPLICATION_COMPARISONS.md) freezes a baseline/candidate protocol, reuses one private application plan, runs paired repetitions in a seeded balanced order, verifies observed admission policies and recomputes every result from retained evidence. All-offered SLO and completion guards cover the whole workload and each tenant/workload group. Missing evidence blocks promotion, while overlapping uncertainty remains inconclusive. The dedicated hosted workflow switches real immutable gateway configurations with a fresh process per slot; its controlled CPU responses do not establish model or GPU performance.

The dev14 [configuration release controller](docs/SERVICE_RELEASE.md) binds a replayed passing comparison to one source/image identity and two immutable private admission configurations. It verifies the baseline, attempts one candidate switch, and checks authenticated deployment identity plus actual per-tenant application probes. A failed candidate with a settled deployment operation triggers one bounded baseline restore, whose success requires new observations and completed probes; an unsettled activation remains unresolved. Public release evidence omits private configurations and payloads; independent replay reconstructs promotion, restoration or unresolved failure. A fixed hosted Compose adapter exercises the real rollout and recovery path. These observations do not attest a remote supply chain or authorize unrelated images.

The dev15 [private dataset preparation path](docs/APPLICATION_DATASET_PREPARATION.md) adapts local HumanEval+ JSONL and HotpotQA distractor JSON into existing application plans with separate evaluation labels. It verifies source hashes, groups the complete source corpus before splitting, fixes a source-balanced sample before filtering, and counts complete chat inputs with an offline, hash-bound tokenizer and generation prefix. It retains every proposed exclusion without truncation or replacement. Hotpot requests preserve every supplied paragraph and sentence; this adapter is a distractor reader, while the earlier lexical retrieval builder remains a separate component. A valid preparation with no eligible requests retains diagnostics and creates no runnable plan.

The real HumanEval+ file has been checked at its pinned SHA256: 164 records / 11,452,868 bytes. Its plans and label mappings were independently compared to the source, and a second load of the frozen Qwen tokenizer reproduced every selected chat-input count. The Hotpot adapter has separate constructed-schema fixture coverage; the official download returned HTTP 503, so no full official Hotpot dataset qualification is claimed. These are CPU data/tokenizer checks, with no model execution or content-quality result. The [download guide](docs/application_datasets.md) retains official sources, licenses and checksums; the [executable example](examples/application_dataset_humaneval.json) uses local paths under `/data/SpecPilot_Development`. LongBench v2 remains a later adapter.

The dev16 [private output and quality path](docs/APPLICATION_QUALITY.md) freezes the complete prepared dataset before HTTP, captures bounded response text separately from public transport journals, and replays every offered request against its observed bytes and terminal. Partial streams, cancellation, output limits and length finishes remain visible. New Hotpot preparations use builder v2 with a strict JSON answer/citation instruction included before chat-token counting; old v1 bundles remain readable, while old free-form Hotpot prompts require new preparation before quality collection. The independent offline scorer computes fixed answer, supporting-fact and joint metrics over all offered Hotpot requests. Generated code remains inert and unscored. A hosted localhost HTTP/SSE campaign verifies correct, incorrect, malformed, truncated, failed and over-budget responses against an independent scoring implementation; these are software fixtures, not model-accuracy measurements.

| Area | Implemented scope |
| --- | --- |
| Experiment tools | Deterministic arrival traces, actual HTTP/SSE benchmarking, reports, paired repeated-run comparison, correctness checks |
| Legacy engine integration | Hash-guarded SGLang v0.5.22 worker/scheduler patch, observed-round collection, table/ridge policy bridge |
| Data and lifecycle | Immutable datasets, group separation, environment binding, audited captures, controlled experiment stages |
| Phase 1 compatibility | Pinned model/engine identity, separate target-only/MTP profiles, strict action contracts, metadata mismatch reports, modern Target-only adapter |
| Environment preparation | Hashed wheel resolution, full lock inspection, pinned source/model inventories and read-only byte comparison; source-checkout scope is separate from installed-wheel equivalence |
| Installed engine qualification | Accepted real 207-package installation, complete locked RECORD audit and version-bound packaged-source comparison; eight native probes passed, one driver-dependent probe pending |
| Reproducible package layout | Hash-bound isolation of the DLPack/FlashInfer top-level file collision, unchanged original RECORDs, final dependency checks through the target interpreter |
| Runtime reliability | Live endpoint ownership, resolved configuration checks, complete SSE/usage validation, signal handling, orphan-worker cleanup, retained failure evidence |
| Client runtime observability | Bounded request/attempt journals, explicit no-attempt queue expiry, partial failure retention, strict replay, client latency distributions and server-reported usage coverage; no engine-phase inference |
| Service admission | Single-process loopback ASGI text gateway, FIFO capacity bounds, one request deadline, backpressure, cancellation cleanup and service observation v2; explicit API subset |
| Tenant controls | Bearer key verification, scoped tenant/admin status, atomic tenant/global admission, request-credit buckets and per-tenant limits; authenticated observation v3 |
| Service operations | Admin metrics, bounded operational logs, exclusive managed state, fresh audit directory on restart, nonroot/read-only Linux container and actual Docker acceptance |
| Deployment integration | Private immutable-image Compose bundle, verified TLS stream path, live Prometheus/Grafana provisioning, actual PromQL evaluation and outage alert recovery |
| Sustained deployment acceptance | Fixed rehearsal/two-hour profiles, sustained TLS requests, periodic faults/restarts, per-lifetime resource growth and separately sealed bounded evidence |
| Application integration | Verified text-chat client, coding/RAG preparation, fixed offered demand, planned-arrival deadlines, per-tenant/workload SLO reports and client/gateway correlation |
| Application regression review | Predeclared paired deployment runs, complete request/run coverage, observed admission identity, group SLO floors and run-level uncertainty; no automatic deployment |
| Configuration release | Comparison-bound candidate preparation, private immutable bindings, bounded switch/restore, observed per-tenant probes and independent outcome replay; fixed hosted Compose adapter |
| Application dataset preparation | Hash-checked HumanEval+/HotpotQA adapters, all-source input/document grouping, frozen sample without replacements, offline chat token counting and private plan/label/audit bundles; official Hotpot full-file validation remains pending |
| Private output and quality | Frozen dataset/transport/text bindings, bounded per-request private capture, cancellation replay, fixed all-offered Hotpot answer/support/joint scoring and private per-request reports; code correctness and real model identity remain pending |
| Cloud validation | Python 3.11/3.12 CPU contracts, persistent success/failure fixtures, CLI validation, wheel install outside the source tree |
| GPU validation | Manual legacy smoke workflow; modern adapter preflight and real RTX 5090 D model execution remain pending |

**No throughput improvement or production-readiness result is claimed.** A configuration pass, a CPU test pass, and a GPU smoke pass are distinct results. The candidate v0.5.23/NVFP4 profile does not enable the legacy v0.5.22 bridge.

## Quick start: CPU development

Use Python 3.11 or 3.12 in an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[learning,service]" "setuptools>=68" wheel

python -m specpilot --help
python -m specpilot compatibility validate \
  --manifest configs/phase1_compatibility_manifest.json
python -m specpilot compatibility validate \
  --manifest configs/phase1_mtp_manifest.json

python scripts/validate.py --output-dir ci-results/local
python scripts/validate_cli.py --output-dir ci-results/local
python scripts/validate_phase1_runtime.py --output-dir ci-results/phase1-runtime-local
python scripts/validate_observability.py --output-dir ci-results/observability-local
python scripts/validate_service.py --output-dir ci-results/service-local
python scripts/validate_tenancy.py --output-dir ci-results/tenancy-local
python scripts/validate_service_operations.py --output-dir ci-results/service-operations-local
python scripts/validate_package.py
```

Core tools and CLI help use Python's standard library; NumPy supplies optional learning tests. The service extra adds pinned HTTPX and Uvicorn for actual asynchronous HTTP serving. Use a separate service/development environment: its dependency versions are distinct from the frozen 207-package engine environment. These software-regression commands do not install SGLang, import CUDA libraries, download model weights, or allocate GPU memory. The separate engine-qualification workflow installs the real engine dependencies and checks CPU/native behavior without model inference.

For real local tokenizer preparation, install the pinned `data` extra in the
service/development environment and follow the [dataset commands](docs/APPLICATION_DATASET_PREPARATION.md).
Dataset validation and CLI help do not require Transformers; preparing a formal
plan requires verified local tokenizer assets and the exact declared dependencies.

### Check an engine environment

Run with that environment's interpreter:

```bash
python -m specpilot compatibility inspect \
  --manifest configs/phase1_compatibility_manifest.json \
  --output ci-results/runtime-metadata.json
```

Exit **0** means the requested contract check passed, **1** means runtime metadata is missing or mismatched, and **2** means invalid input or an operational error. A normal SGLang wheel may have no Git commit metadata: the source identity remains unresolved until separately attested. Even a metadata match keeps `gpu_validated=false` and `performance_claims_allowed=false`.

The two Phase 1 manifests are candidate identity contracts. The modern adapter consumes the Target-only profile; neither profile is input for the legacy launcher. They describe a bounded one-request smoke target. The production concurrency envelope and method-specific GPU memory settings still need real measurements. A successful modern smoke sets `http_smoke_verified=true`; source, model-byte, GPU-execution and performance certification flags remain false until those separate gates are met.

## Development and evidence

- [Dependency locks and source/model byte verification](docs/PHASE1_ENVIRONMENT.md)
- [Installed engine and CPU native qualification](docs/PHASE1_ENGINE_QUALIFICATION.md)
- [Accepted installed-engine results and public evidence](environment/phase1/installation/README.md)
- [Client runtime observations and independent replay](docs/RUNTIME_OBSERVABILITY.md)
- [ASGI gateway, request bounds and cancellation](docs/SERVICE_GATEWAY.md)
- [Tenant keys, scoped status and quota accounting](docs/SERVICE_TENANCY.md)
- [Metrics, operational logs and container deployment](docs/SERVICE_OPERATIONS.md)
- [TLS proxy, Prometheus and Grafana deployment](docs/SERVICE_STACK.md)
- [Measured soak, resource bounds and evidence review](docs/SERVICE_SOAK.md)
- [Coding/RAG application clients and all-offered SLO reports](docs/APPLICATION_WORKLOADS.md)
- [Repeated deployment comparisons and SLO regression gates](docs/APPLICATION_COMPARISONS.md)
- [Configuration release, observed rollout and baseline recovery](docs/SERVICE_RELEASE.md)
- [Application dataset downloads and evaluation boundaries](docs/application_datasets.md)
- [Private raw-data adaptation, chat counting and split audits](docs/APPLICATION_DATASET_PREPARATION.md)
- [Private response capture and independent quality scoring](docs/APPLICATION_QUALITY.md)
- [Phase 1 implementation and CLI contracts](docs/compatibility_contracts.md)
- [Modern Target-only launch adapter and evidence contract](docs/PHASE1_TARGET_ONLY_ADAPTER.md)
- [Pinned upstream decisions and outstanding gates](docs/PHASE1_COMPATIBILITY_DECISIONS.md)
- [Source import provenance](docs/SOURCE_PROVENANCE.md)
- [Cloud-first workflow](docs/CLOUD_FIRST_WORKFLOW.md)
- [Industrial roadmap](docs/ROADMAP_2.0.md)
- [Contributing](CONTRIBUTING_CLOUD_FIRST.md)
- [CI runs](https://github.com/volcano-code/SpecPilot/actions)
- [Current implementation PR](https://github.com/volcano-code/SpecPilot/pull/1)

Legacy guides remain available for [SGLang integration](docs/sglang_integration.md), [worker bridge](docs/worker_bridge.md), [cloud GPU execution](docs/cloud_gpu.md), [data contracts](docs/data_contracts.md), [experiment protocol](docs/experiment_protocol.md), and [statistical comparison](docs/statistical_comparison.md). They describe the v0.5.0 scope. Prepared datasets and historical release reports mentioned there remain in the original archive; they are not current-run evidence in this source repository.

## Contribution boundary

SGLang supplies model execution, scheduling, caches, CUDA Graphs and upstream speculative methods. SpecPilot supplies integration contracts, measurement attribution, reproducible experiments, policies and gateway admission controls. The project preserves upstream licenses and credits. Single-GPU results will describe the measured single-node deployment rather than imply distributed production scale.

The project uses the MIT license. Imported SGLang fixture/source portions retain their upstream license in `patches/UPSTREAM_LICENSE` and the installed package.
