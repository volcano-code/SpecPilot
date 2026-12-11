# Private responses and application quality

Dev16 connects a [prepared application dataset](APPLICATION_DATASET_PREPARATION.md)
to the existing HTTP/SSE application runner and retains bounded private response
text. A separate deterministic scorer reads the verified input, label and output
snapshot. Normal command output contains aggregate counts and scores; individual
answers, reference labels and private fingerprints remain outside public logs.

The supported QA protocol is `hotpot_json_v1`. HumanEval+ output can be collected,
but this increment does not execute generated code or dataset tests and does not
report code correctness or pass@1.

## Prepare the output protocol before measuring the input

New dataset preparation uses prompt builder version 2. The Hotpot system message
requires exactly one JSON object:

```json
{"answer":"the answer","citations":[["d001",0],["d003",2]]}
```

Citation document IDs and zero-based sentence indices refer to the original
candidate paragraphs supplied in that request. Markdown fences, extra text,
unknown fields, duplicate keys, duplicate citations, nonexistent documents and
out-of-range sentence indices are rejected. The output instruction is included
before chat-token counting and request-byte measurement.

Existing version-1 dataset bundles remain valid for their original preparation
protocol. Their free-form Hotpot prompt cannot silently become a structured
quality request after its input budget was fixed. Collection rejects that old QA
prompt; prepare a new version-2 dataset instead. No reference answer or supporting
fact is used to rewrite the input or select a preferred paragraph.

## Bounded private response collection

`collect_application_outputs` copies the entire verified prepared dataset into a
new private output directory before starting HTTP requests. It reuses the
existing fixed-arrival application runner, including absolute deadlines,
concurrency limits, optional verified TLS CA, no automatic retries and one
offered-request identity per planned row.

The byte policy has two explicit fields:

| Field | Default | Accepted range |
| --- | ---: | ---: |
| `max_response_bytes` | 65,536 | 1–262,144 |
| `max_total_response_bytes` | 8,388,608 | 1–8,388,608 |

Before traffic, the total budget must reserve the complete per-response allowance
for every offered request: `requests * max_response_bytes <= max_total_response_bytes`.
Faster completions therefore cannot consume a slower request's allowance. There
are at most 128 requests from a prepared dataset. These are UTF-8 response-byte
limits; the prepared plan separately fixes token/output and input-context budgets.

If a fragment would exceed the per-response limit, that request is terminated.
Previously accepted complete fragments remain as a diagnostic prefix, with
`limit_exceeded=true` and `capture_complete=false`. The entire rejected fragment
is omitted; the collector does not split a UTF-8 codepoint or imply that the prefix
is the final answer. Its observed transport content count can be larger than the
retained byte count. The callback failure has the existing public transport
outcome `internal_error`; the private limit flag distinguishes its cause for
quality accounting.

Transport completion and output eligibility have separate meanings. A stream
ending correctly with `finish_reason=length` can be fully captured, but its
content is treated as truncated and receives no QA credit. A correct-looking
answer followed by a missing DONE marker or a deadline failure also receives no
credit. Cancelled and not-started requests remain represented in the frozen
offered plan and in any successfully sealed partial capture.

The collector preserves observed partial evidence on caller cancellation when
the underlying journal can be closed and sealed, then propagates cancellation.
A storage/recording failure or process termination can leave an unsealed private
directory. Such a directory is invalid replay evidence. Collection does not
resume it or overwrite an existing destination.

## Private bundle and replay

| Entry | Contents |
| --- | --- |
| `dataset/` | Exact copies of the prepared plan, separate labels, complete record audit and dataset manifest |
| `transport/` | Existing body-free application schedule, delivery mapping, observation journal, manifest and replay report |
| `responses.json` | One ordered record for every offered request, including retained text, observed/retained bytes, attempt/DONE/finish facts and capture-limit flags |
| `capture.json` | Fixed file inventory, byte digests, dataset-manifest binding, capture limits and observed run-completion state |

Directories use mode 0700 and files use mode 0600 on POSIX systems. The full
bundle is private, including its input/output hashes and per-request identities.
Do not commit it or upload it as a public Actions artifact. Credentials and the
server URL are not saved in the bundle.

Replay checks the exact namespace, regular files, private permissions and bounded
byte inventory, copies verified bytes into an owned snapshot and revalidates
there. It replays actual transport events and checks that response terminal facts,
finish reason, byte accounting and request coverage agree. Saved report summaries
are not authoritative scoring inputs. The serialized bundle is bounded at
320 MiB; the retained response-text total remains governed by the smaller explicit
response policy.

These checks establish consistency of the retained local evidence. They are not
a cryptographic signature, proof of a remote server's identity or independent
reconstruction of a model's computation. A person able to rewrite an entire
private bundle and reseal all inputs can create different evidence.

## Quality computation

Answer, supporting-fact and joint formulas follow the
[official HotpotQA v1 evaluator at a fixed source revision](https://github.com/hotpotqa/hotpot/blob/fa3a36370899e1d85822de61e58c85ea19993154/hotpot_evaluate_v1.py).
The structured response envelope, complete-stop eligibility rule and reference
validation are SpecPilot additions. This protocol is not an official Hotpot
submission or a claim of full-corpus benchmark qualification.

Answer normalization lowercases English text, removes ASCII punctuation and
English articles, and normalizes whitespace. Exact match compares the normalized
strings. Precision/recall/F1 use token-multiset overlap, including the official
`yes`/`no`/`noanswer` handling. Supporting facts are sets of original document
titles and sentence indices, mapped from the supplied paragraph IDs. Joint
precision/recall multiply the answer and supporting-fact values, with joint F1
derived from those products. These rules check references against labels; they
do not establish semantic entailment of an answer by a cited sentence.

All twelve metrics use **every offered Hotpot request** as their denominator:

| Outcome | QA scoring behavior |
| --- | --- |
| Complete, captured, nonempty `stop` response with valid JSON/references | Compute answer, supporting-fact and joint metrics |
| HTTP/transport/deadline failure, cancellation or not started | Zero contribution, retain request in denominator |
| `finish_reason=length` | Zero contribution, `truncated` status |
| Output-byte limit reached | Zero contribution, `output_limit` status |
| Invalid response JSON or reference | Zero contribution, `invalid_prediction` status |
| Missing/extra/duplicated request record or inconsistent evidence | Reject the evidence rather than silently repairing coverage |
| HumanEval+ request | Retain offered/completed counts, `quality_evaluated=false`, `pass_at_1=null` |

If no Hotpot requests were offered, the corresponding mean metrics are null.
There is no default quality threshold or promotion decision. An exit-successful
quality report means the requested descriptive computation completed; it does
not mean that a model passed an accuracy target.

## CLI use

Install the HTTP client extra in the chosen application environment:

```bash
python -m pip install -e '.[service]'
```

Use a newly prepared dataset, an explicit gateway URL and the existing private
tenant-to-bearer credential file. Never put the bearer value into a command line.

```bash
python -m specpilot application outputs collect \
  --dataset /data/SpecPilot_Development/datasets/prepared/dev16-evaluation \
  --base-url https://your-gateway.example \
  --credentials-file /data/SpecPilot_Development/private/application-credentials.json \
  --output-dir /data/SpecPilot_Development/private/dev16-capture

python -m specpilot application outputs report \
  --run-dir /data/SpecPilot_Development/private/dev16-capture

python -m specpilot application quality report \
  --run-dir /data/SpecPilot_Development/private/dev16-capture \
  --private-output /data/SpecPilot_Development/private/dev16-quality.json
```

`--ca-file` optionally supplies the certificate authority for verified HTTPS.
Collection accepts `--max-response-bytes` and `--max-total-response-bytes` to
declare smaller explicit budgets. Software fixture datasets require the explicit
`--allow-fixture` flag on collection, replay and quality reporting.

The optional per-request score file must be new and outside the sealed capture
directory. It retains the private capture binding and protocol identity, so it
is private even though individual score records contain no response text.
Leaving out `--private-output` prints only the aggregate report. Rerunning quality
reporting recomputes from the verified capture; it does not trust a saved score.

Output collection/replay exit 0 requires complete accounting and fully captured
text for every request; an otherwise valid partial/failure diagnostic returns 1.
Quality reporting returns 0 for a valid completed run, even if the computed
accuracy is low; an incomplete run returns 1. Invalid input/evidence or an
operational error returns 2. Consult the structured report for the actual scope
and per-status counts.

## Actual HTTP acceptance and public evidence

[The hosted workflow](../.github/workflows/application-quality.yml) installs only
the HTTP client dependencies and executes
[the independent validator](../scripts/validate_application_quality.py). Its fixed
software workload has eleven offered requests: ten QA cases and one coding case.
The server supplies constructed complete, partial-answer, incorrect-citation,
unknown-citation, malformed-JSON, truncated, missing-DONE, HTTP-error, byte-limit
and timeout responses over actual loopback HTTP/SSE. Model weights and real model
generation are not involved.

The validator directly reads original private inputs/labels and captured output
bytes, reconciles every request, and calculates all twelve metrics using separate
reference functions. It checks that failures remain in the ten-request QA
denominator, that only three fixture predictions are scored, and that coding
remains unscored. The resulting fixture metrics test software behavior and must
not be presented as a model's benchmark accuracy.

The upload directory contains exactly `application_quality_validation.json` and
`upload_manifest.json`. The verifier rejects unknown fields, private strings,
changed source bindings, missing case coverage, survivor-only denominators,
nonfinite numbers and unsupported scope claims. The fixed public source allowlist
is rehashed from the current checkout. Failed sanitized diagnostics remain failed
executions even when they can safely be uploaded. Actions retains these public
artifacts for 14 days; private input and capture directories are temporary and
are cleaned up.

This gate complements Dev15's real HumanEval/tokenizer preparation gate. It does
not replace official Hotpot full-file validation, private real-model collection,
isolated code execution, real serving tokenizer/template verification, GPU
correctness or repeated performance comparisons. Those remain subsequent gates.
