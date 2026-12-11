# SpecPilot 2.0 — Industrial roadmap

**Product:** SLO-aware, cost-efficient LLM serving infrastructure for AI Coding, Agent and RAG workloads.  
**Development model:** cloud-first software engineering; real GPU validation on RTX 5090 D or a trusted GPU runner.  
**Target duration:** 8–10 weeks, gated by evidence rather than calendar dates.

Independent software development continues on hosted CPU runners while the M1
hardware gates remain pending. The current sequence is client/runtime observation,
service admission and deadlines, authenticated tenant controls, deployment and
experiment integration, and private real-dataset preparation. The next application
increment is private response capture and content-quality evaluation, alongside
explicit binding to the actual model service.
Hardware-dependent behavior receives separate validation on the intended device;
the pending GPU gate does not stop the independent cloud implementation work.

## Product outcome

A deployable OpenAI-compatible inference service that:
1. accepts interactive, coding-agent, RAG and batch requests;
2. enforces bounded admission, deadlines, cancellation and tenant quotas;
3. uses SGLang as the execution engine rather than reimplementing its scheduler;
4. measures end-to-end and per-round costs with explicit attribution;
5. selects only verified speculative actions under SLO and memory constraints;
6. exposes service, GPU, cache and policy telemetry;
7. reproduces comparisons against tuned native SGLang and a pinned vLLM baseline.

A single RTX 5090 demonstrates production engineering practices in a reproducible single-node deployment; it does not prove multi-node production scale.

## Ownership boundary

| Area | Upstream reuse | SpecPilot-owned contribution |
|---|---|---|
| Model architecture, MTP/EAGLE/DFlash | Qwen and algorithm authors | adapters, compatibility gates, action contracts, measurement |
| Continuous batching, RadixAttention, CUDA Graph | SGLang | workload-aware integration and validation |
| KV/GDN state implementation | SGLang/model runtime | resource accounting, admission budget, telemetry |
| GPU kernels | CUDA, FlashInfer, Triton, SGLang | profiler-driven measured hotspot optimization |
| Serving API | SGLang OpenAI-compatible API | gateway, tenant controls, SLO admission, experiment control |
| Benchmarking | AIPerf and serving tools | reproducible workloads, paired comparison, regression gates |

Do not describe upstream functionality as original SpecPilot work.

## Milestones

### M0 — Source of truth (1–2 days)
- Import the recovered v0.5.0 source snapshot with archive hashes. Preserve the user's local `bbc1806` / `v0.5.0-imported` history; the ZIP does not contain those Git objects.
- Confirm dedicated GitHub repository; do not rewrite imported history.
- Add branch protection, PR template and CI.
- Gate: repository URL, source provenance, clean reviewed default branch, CI green. The original Git objects can be archived separately when available.

### M1 — Model/runtime compatibility (Week 1)
- Freeze SGLang release and exact commit.
- Keep v0.5.22 as legacy reproduction profile.
- Candidate model: `nvidia/Qwen3.8-27B-NVFP4`, immutable revision recorded in manifest.
- First method: target-only, then in-checkpoint MTP via documented EAGLE/NEXTN path.
- DSpark and DFlash2 are separate profiles; their block size is not EAGLE depth.
- Resolve dependencies in an isolated environment; no weights in CPU CI.
- Implemented: immutable candidate profiles, CPU-only compatibility inspection, and a separate SGLang v0.5.23 Target-only adapter with structural asset checks, owned localhost endpoints, resolved/live identity checks, bounded streaming plus usage validation, and cleanup of the owned Linux session after early exits or signals. CPU CI retains labelled success and failure reports and logs; these do not attest model/GPU execution.
- Environment tooling: bounded wheel-only dependency resolution, complete installed-version drift checks, immutable upstream inventory collection and streamed byte verification. The [accepted cloud run](https://github.com/volcano-code/SpecPilot/actions/runs/47062454305) resolved 207 packages, verified 4,809 engine Python files and collected complete 19-file model metadata. The [lock and evidence snapshot](../environment/phase1/README.md) is committed.
- Installed-engine CPU qualification: the [accepted real hosted run](../environment/phase1/installation/README.md) installed all 207 frozen packages within disk/time bounds, checked 77,460 hashed RECORD entries and matched 4,718 packaged Python files to the pinned Git source. Eight native probes passed; one narrowly recognized missing-driver diagnostic remains pending. A version/hash-bound layout preserves both conflicting upstream wheel payloads and their original RECORDs. No model weights were downloaded.
- Pending hardware gates: verify local model bytes, qualify driver-dependent native libraries, run RTX 5090 D target-only, then validate MTP correctness and memory.
- Gate: resolver passes, snapshot and model assets verified, target-only and MTP smoke pass on SM120 with logs and memory evidence.

### M2 — Runtime observability (Week 2)

- Implemented in dev6: [client HTTP observation and replay](RUNTIME_OBSERVABILITY.md), shared by the modern smoke and existing benchmark. Opaque local request/attempt IDs, bounded body-free event journals, partial-stream failure retention, explicit no-attempt queue expiry, strict read-only replay, latency distributions and usage coverage are covered by actual CPU HTTP and process fixtures.
- This first increment does not claim engine request/round linkage, engine queue/prefill/decode/speculative timing or GPU token accounting. Those require explicit engine hooks and hardware evidence. Dev7 adds [service observations](SERVICE_GATEWAY.md) with separate gateway admission, upstream attempts and downstream completion; existing v1 observations remain supported.
- Define request/round/attempt IDs and schema version.
- Separate queue, prefill, decode, draft, verify, draft-extend and end-to-end latency.
- Attribute accepted versus committed tokens correctly, including EOS/stop.
- Record batch/context/KV/GDN/graph/action state and environment fingerprint.
- Avoid unnecessary CUDA synchronization; quantify telemetry overhead.
- Gate: schema, attribution, trace replay and overhead tests pass.

### M3 — Cost data and prediction (Weeks 3–4)
- Workloads: interactive chat, coding-agent turns, RAG, batch, long-context and bursts.
- Split by conversation/source/template group to prevent leakage.
- Collect labels only for actions actually executed.
- Baselines: lookup table, Ridge, gradient-boosted trees; MLP only if it improves policy outcomes.
- Evaluate latency error, committed-token error, calibration, uncertainty and policy regret.
- Gate: reproducible manifest, provenance and fixed train/validation/test.

### M4 — Safe adaptive policy (Week 4–5)
- Explicit action contract per algorithm; EAGLE/MTP steps, DFlash block size and DSpark gamma are not interchangeable.
- Start in shadow mode; active decisions only for validated actions.
- Add support-domain checks, uncertainty, hysteresis, dwell time, fallback and policy versioning.
- Gate: no invalid runtime transition; correctness and fallback pass; decisions traceable.

### M5 — SLO admission and resource accounting (Weeks 5–6)
- First independent cloud increment implemented in dev7: a real ASGI text-stream gateway with bounded FIFO request admission, a shared absolute request deadline, downstream backpressure, disconnect cancellation and bounded cleanup. CPU fixtures observe actual upstream connection closure and capacity reuse. This does not establish engine/GPU cancellation, workload fairness, tenant quotas or KV/GDN capacity.
- Dev8 implements [authenticated tenant controls](SERVICE_TENANCY.md): one atomic global/tenant admission gate, FIFO among eligible waiters, per-alias request-credit buckets, body/output/deadline limits and schema 3 per-tenant replay. Actual HTTP fixtures verify cross-tenant progress and cleanup. These limits do not imply weighted fairness, guaranteed latency, distributed quota state or GPU memory isolation.
- Separate gateway admission from SGLang continuous batching.
- Bounded queues, deadlines, cancellation, tenant limits and overload responses.
- Account for KV and hybrid GDN/SSM pools.
- Evaluate prefix reuse and HiCache after basic accounting.
- Gate: bounded memory, cancellation releases resources, fairness/SLO measured.

### M6 — GPU profiling and targeted kernel work (Weeks 6–7)
- Profile realistic traces with Nsight Systems/Compute and PyTorch profiler.
- Identify one material bottleneck.
- Implement CUDA/Triton optimization only when profiling justifies it.
- Gate: correctness, microbenchmark and end-to-end paired evidence.

### M7 — Deployable serving platform (Weeks 7–8)
- Dev7 supplies a single-worker loopback gateway CLI, strict config, liveness/admission-readiness endpoints and retained real-Uvicorn failure fixtures. Dev8 adds private key generation, separate admin/generation roles, scoped tenant status, bounded key rotation by restart, tenant quotas and rate limits. Dev9 adds [service operations](SERVICE_OPERATIONS.md): admin-only metrics, bounded operational log rotation, managed restart state and a hardened Linux image with actual hosted Docker acceptance. Dev10 adds the [TLS/monitoring deployment](SERVICE_STACK.md): a reusable private Compose bundle, real streaming proxy, authenticated scrapes, provisioned Grafana queries and observed alert firing/recovery. The bounded dev10 run leaves the sustained-duration gate to a separate execution.
- Dev11 adds [measured sustained-operation acceptance](SERVICE_SOAK.md): a three-minute PR rehearsal and a separately executed two-hour profile, recurring verified TLS work, stream faults, expected restarts, per-process-lifetime resource analysis and bounded replayable evidence. Only a full successful execution qualifies the duration gate; a rehearsal or the existence of the workflow does not. Public certificate operations and notification routing remain pending. Service dependencies remain isolated from the immutable engine installation.
- Dev14 adds a [comparison-bound configuration release controller](SERVICE_RELEASE.md): immutable private baseline/candidate bindings, one accepted source/image identity, observed baseline verification, one bounded candidate switch and one restore attempt after a settled candidate failure; an activation whose completion is unknown remains unresolved. Actual authenticated status and per-tenant streaming probes determine promotion or restoration; missing or failed restore evidence remains unresolved. A fixed hosted Compose adapter exercises the rollout with real containers and upstream failure injection. The reusable controller does not execute commands supplied by a manifest.
- SGLang OpenAI-compatible API plus SpecPilot gateway/control plane.
- Authentication, tenant quotas, rate limits, deadlines, cancellation, health/readiness, config versioning and rollback.
- Prometheus, Grafana, structured logs and OpenTelemetry.
- Gate: clean deployment, API integration, failure injection, recovery and 2-hour soak.

### M8 — Real workloads and evaluation (Weeks 8–9)
- Dev12 adds [application clients and SLO accounting](APPLICATION_WORKLOADS.md): actual authenticated text-chat transport, coding-assistance and bounded local retrieval builders, private task plans, fixed arrivals, client queue expiry, body-free replay and all-offered per-tenant/workload reports. Its hosted deployment protocol reconciles client and gateway observations under overload and partial failures. This establishes client integration/accounting with synthetic responses, not model answer quality or an autonomous tool-calling agent.
- Dev13 adds [paired application deployment comparisons](APPLICATION_COMPARISONS.md): frozen numeric treatment policies, one private workload snapshot, predeclared balanced run order, authenticated before/after admission observations, complete planned-pair replay and per-tenant/workload SLO regression gates. A hosted protocol switches actual immutable configurations for five matched pairs. Bootstrap uncertainty remains exploratory; application/server restart evidence does not establish reset model caches, GPU state or real-model performance.
- Dev15 implements [private dataset adaptation](APPLICATION_DATASET_PREPARATION.md): strict source-hash verification for HumanEval+ and HotpotQA, separate labels, input-derived connected components across every source before splitting, source round-robin sampling before budget exclusions without replacements, and local chat-template token counts including generation framing and output reserve. Complete contexts are preserved; Hotpot is a distractor-reader workload rather than a call to the earlier lexical retriever. Private plan/labels/audit/manifest files are published together, and an empty eligible set retains diagnostics without a runnable plan. The real pinned 164-record HumanEval+ file and frozen Qwen tokenizer have independent source-to-plan and token-count checks. Official Hotpot retrieval returned HTTP 503; constructed Hotpot fixtures do not qualify the official full dataset.
- Dev16 implements [private output capture and quality replay](APPLICATION_QUALITY.md): a frozen dataset snapshot before HTTP, per-request output allowances reserved before arrival, strict private file/transport/text bindings, partial/cancelled outcome retention and versioned Hotpot answer/support/joint scoring over every offered QA request. Builder v2 requests strict JSON before token counting; legacy v1 validation remains supported. Real localhost fault/quality fixtures are independently checked. HumanEval responses are captured but not executed or called correct.
- Next application work: a separately isolated, resource-bounded code evaluator with deterministic preparation of generated Python; actual model/engine/template identity binding and small real-model smoke before fixed-load quality/SLO comparisons. Keep code-evaluator process outcomes distinct from test failures and infrastructure failures. Official Hotpot full-file qualification and a bounded LongBench adapter remain pending.
- Integrate one AI Coding/Agent app and one RAG workload.
- Compare tuned native SGLang, target-only, fixed speculative action and native adaptive.
- Optional vLLM comparison on matched hardware/workload; label cross-engine differences.
- Report p50/p95/p99, TTFT, TPOT/ITL, goodput, committed tokens/s, memory, failures and cost per committed token.
- Gate: planned requests accounted for; five independent core runs; raw traces/configs retained.

### M9 — Release and portfolio (Weeks 9–10)
- Architecture, algorithm, deployment, benchmark protocol, limitations and reproduction docs.
- Docker deployment and scripts.
- Publish positive and negative findings.
- Demo and resume bullets contain measured results only.
- Gate: fresh-clone reproduction, CI green, verified release and accurate contribution attribution.

## Release acceptance

Correctness/lifecycle gates; bounded queues; reproducible deployment and rollback; raw traces and environment manifest; tuned baselines; repeated comparisons; measured SLO goodput and cost per committed token; limitations documented.

Targets such as +10% goodput or <=2% telemetry overhead are hypotheses, not achieved results. Do not hide negative outcomes.

The cloud application path now includes repeated deployment comparisons,
SLO regression decisions and a comparison-bound configuration rollout/restore
controller. The comparison remains a recommendation until a caller explicitly
executes the release controller with an owned deployment adapter. Dev15 now adds
private source-pinned chat plans, separate evaluation labels, offline tokenizer
counting, complete-source grouping and retained preparation manifests. Its
`application dataset prepare` command consumes an explicit local recipe; raw
downloads and the reference catalog are not direct `--tasks` inputs. The next
application path now includes Dev16 private output collection and independently
recomputed Hotpot reference metrics. All offered QA requests remain in the score
denominator, including failures and truncation. The next increment is isolated
code correctness evaluation and actual model-service identity binding. Real-model
quality, engine/GPU execution, public certificate
operations and external notification-delivery gates remain separate. The accepted
dev11 two-hour result remains bound to its tested source revision; ordinary PRs
run the bounded rehearsal and application/comparison/release gates.
