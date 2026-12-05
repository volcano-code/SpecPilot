# Repeated-run comparison and statistical limits

`specpilot.comparison` consumes the experiment's **planned** run inventory and
the existing HTTP benchmark logs. It keeps jobs that failed, were blocked,
were interrupted, or were never run. It does not infer GPU execution from an
HTTP response or turn a synthetic example into performance evidence.

## Units and estimands

The replication unit is one independently restarted experiment run. Requests
within a run share queueing, scheduling, arrival timing, and GPU state, so they
are not independent statistical samples. The implementation never bootstraps
requests. An explicit `pair_id` binds a baseline and candidate within the same
stage, condition and replicate block. The experiment runner must rotate arm
order and actually execute separate runs; a matching ID alone does not prove
independence or erase order effects.

For each run, the existing report computes finite-trace goodput, request
throughput, trusted output-token throughput, completion/SLO fractions and
latency quantiles. Comparative estimates are means of those run aggregates.
For example, `ttft_p95_s` is the **mean of run-level P95 TTFTs**, not the P95 of
every pooled request, and its interval is uncertainty across repeated runs.
Throughput is averaged with equal run weight; it is not a duration-weighted
pool of heterogeneous runs.

The effect is the ratio of means, rather than the mean of per-run ratios:

```
higher-is-better: 100 * (mean(candidate) - mean(baseline)) / mean(baseline)
lower-is-better:  100 * (mean(baseline) - mean(candidate)) / mean(baseline)
```

Positive relative improvement always means better. Natural mean differences
are also recorded as `candidate - baseline`; `favorable_change` reverses their
sign for latency metrics. The bootstrap draws paired run indices with
replacement and recomputes both means from each draw. A fixed seed, plus stable
condition/arm/metric keys, makes the intervals reproducible.

Intervals are percentile bootstrap intervals with configurable confidence
(default 95%) and draws (default 2,000). The output includes the seed and actual
number of resamples. These are **unadjusted exploratory intervals**, without a
multiple-comparison correction or p-value. At least three complete independent
run pairs are required. Fewer than ten pairs carries an explicit small-sample
warning; a narrow or degenerate interval at three runs is not evidence of
reliable population coverage.

## Manifest contract

The API is:

```python
from specpilot.comparison import compare_runs, write_comparison

result = compare_runs("comparison_manifest.json", bootstrap_samples=2000,
                      confidence=0.95, seed=2026)
write_comparison("comparison_manifest.json", "comparison.json", seed=2026)
write_comparison("comparison_manifest.json", "comparison.html", seed=2026)
```

The manifest is versioned. `runs` must include every planned arm/condition/
replicate, including entries whose `run_dir` is null. This abbreviated example
has one pair and therefore produces descriptive estimates without an interval:

```json
{
  "schema_version": 1,
  "baseline": "target",
  "runs": [
    {
      "label": "target",
      "condition_id": "steady-short-workers4",
      "replicate_id": "r0",
      "stage": "test",
      "pair_id": "test/steady-short-workers4/r0",
      "status": "passed",
      "run_dir": "runs/target-r0/benchmark",
      "environment": {
        "gpu_name": "recorded actual device name",
        "model_revision": "recorded immutable model revision",
        "controlled_profile_sha256": "recorded common profile identity"
      },
      "expected": {
        "trace_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "model": "experiment-model-alias",
        "slo": {"ttft_s": 1.0, "gap_s": 0.2},
        "offered": 300,
        "max_workers": 4,
        "timeout_s": 120.0
      }
    },
    {
      "label": "static3",
      "condition_id": "steady-short-workers4",
      "replicate_id": "r0",
      "stage": "test",
      "pair_id": "test/steady-short-workers4/r0",
      "status": "missing",
      "run_dir": null,
      "environment": {
        "gpu_name": "recorded actual device name",
        "model_revision": "recorded immutable model revision",
        "controlled_profile_sha256": "recorded common profile identity"
      },
      "expected": {
        "trace_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "model": "experiment-model-alias",
        "slo": {"ttft_s": 1.0, "gap_s": 0.2},
        "offered": 300,
        "max_workers": 4,
        "timeout_s": 120.0
      }
    }
  ]
}
```

These placeholder identities are documentation, not frozen experimental
evidence. The experiment runner writes the actual values. A file manifest's
relative `run_dir` paths resolve relative to that file. In a Python dictionary,
relative paths resolve from the current working directory.

`stage` accepts `validation` (or `val`) and `test`. Stages and conditions are
never pooled. `status` accepts `passed`, `failed`, `blocked`, `missing`,
`interrupted`, `skipped` and `pending`; `pending` is displayed as missing.
`expected` has exactly the six keys shown. Every existing benchmark is checked
against all six, and its raw split must match the declared stage.

`environment` is the common controlled configuration plus observed software/
device identity supplied by the experiment runner. It must be nonempty. Model
and draft revisions, device, software versions, precision, input budgets and
non-treatment backend settings belong here. The treatment itself (such as
speculative step or deliberate pristine-versus-patched code) belongs to the
arm, rather than making all arms unequal. If raw benchmark metadata contains
`comparison_environment`, it must equal the supplied identity. This checks
consistency of records; it is not independent hardware attestation.

The comparison records SHA256 hashes of `metadata.json` and `requests.jsonl`,
checking that neither changed while being read. It rebuilds the report from
these sources instead of trusting a potentially stale `summary.json`.
Duplicate source directories, copied `run_id`s, duplicate planned entries,
and multiple replicates reusing one arm's `pair_id` are rejected.

## Missing, failed and mismatched evidence

Each candidate is matched to the baseline by stage, condition, replicate and
explicit pair ID. Both sides must use identical trace bytes, model alias,
offered request count, SLOs, worker limit, request timeout and controlled
environment. Traces may deliberately differ **between** replicate blocks, but
the complete pair must share the same trace. Other controlled factors must
remain fixed across a condition.

An interval requires **complete planned pair coverage for that metric**. For
example, three usable pairs out of four planned pairs produce descriptive
means of those three pairs and no CI. The missing fourth pair remains visible.
An absent job is never converted to zero throughput; doing so would invent an
observation. Conversely, an executed run that completed all outcome logging
and had request errors keeps those errors in its goodput/completion statistics.
A zero-goodput run is a real zero when supported by its complete log.

Latency metrics additionally require a complete, timestamped successful
response for every offered request in both runs. If one arm loses its slowest
requests, it cannot win a latency comparison by selective survival. Raw
successful-request distributions remain in each run's descriptive summary.
Token throughput requires trusted token counts for every completed response;
missing token counts stay unavailable. Character counts are never substituted.

A zero baseline makes relative improvement undefined. If even one bootstrap
draw has a zero denominator or overflows relative arithmetic, the relative
interval is null and the number of undefined draws is retained. Such draws
are not silently discarded. The absolute-difference interval can still be
available.

## Result and selection boundary

`groups` contains one entry per stage/condition, with `arms` and `comparisons`.
Each arm exposes `planned_runs`, `usable_runs`, status counts and metric
`count`, `mean`, minimum, maximum and planned coverage. Comparison metrics
include paired means, direction-aware effects, eligible/expected pair counts,
CI status, exclusions and explicit pairing inventory. The `runs` array keeps
all planned entries with their summaries, errors and evidence hashes.

The self-contained HTML escapes all labels, paths and issues and requires no
external script or stylesheet. JSON also retains absolute intervals and all
source hashes. Neither embeds prompt text or credentials.

The formal runner selects configurations using **validation only**, requires
complete comparable validation coverage, then freezes that decision before
opening the test stage. The comparison module itself makes no configuration
selection, and it never changes parameters in response to test outcomes.
`performance_claims_allowed` remains false: a report is evidence to review
alongside execution provenance, correctness, thermal/order controls and the
actual experimental design. Fixture reports validate this software path only.
