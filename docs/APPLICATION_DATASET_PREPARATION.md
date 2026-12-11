# Private application dataset preparation

Dev15 turns verified local HumanEval+ or HotpotQA files into a bounded application
plan, with evaluation labels kept in a separate private file. The preparation
path does not download data, execute dataset tests, generate model responses or
contact a serving endpoint. It connects the [raw-download guide](application_datasets.md)
to the existing [application runner](APPLICATION_WORKLOADS.md).

## Supported source projections

| Adapter | Published local format | Request input | Private evaluation labels |
| --- | --- | --- | --- |
| `humanevalplus` | UTF-8 JSONL with `task_id`, `prompt`, `canonical_solution`, `entry_point`, `test` | Original `prompt`, plus a fixed system instruction | `canonical_solution`, `entry_point`, `test` |
| `hotpotqa` | Top-level JSON array with `_id`, `question`, `context`, `answer`, `supporting_facts` | Original question and every candidate paragraph, preserving titles, text and sentence order | `answer`, `supporting_facts` |

The fixed [EvalPlus Hugging Face publication](https://huggingface.co/datasets/evalplus/humanevalplus)
contains the five columns above. Native EvalPlus records with the complete
`contract`, `base_input`, `plus_input`, `atol` set are also accepted; all those
fields remain labels. Partial native label sets and unknown fields are rejected.
No Python from a prompt, canonical solution, contract or test is executed.

Hotpot paragraphs retain generated paragraph IDs and zero-based sentence indices
in the model input. Its optional `type` and `level` are source metadata, never
model input or selection criteria. Supporting facts must reference an existing
context title and a valid sentence index. They do not select or order documents.
The [official Hotpot format](https://github.com/hotpotqa/hotpot#json-format) defines
the paragraph/sentence representation used here.

This Hotpot adapter is a **distractor reader**: it supplies every provided
candidate paragraph. The earlier application lexical retriever remains available
separately. This increment does not establish retrieval recall, answer accuracy
or supporting-fact correctness, and it does not load all of Wikipedia.

## Versioned answer format

Dev16 preparations use **prompt builder v2**. Hotpot system instructions now
require exactly `{"answer":"...","citations":[["d001",0]]}` with valid paragraph
IDs and zero-based sentence references. That instruction is present before the
complete chat input is tokenized and its budget is checked. It does not change
which documents are supplied or expose gold labels.

Existing builder v1 bundles remain valid for dataset inspection. Private output
collection rejects the old free-form Hotpot prompt for the new fixed quality
protocol; prepare a new bundle to update the prompt and remeasure its tokens.
It never rewrites a prepared request at send time. HumanEval's prompt is unchanged.
See [private output capture and quality scoring](APPLICATION_QUALITY.md).

## Source verification and limits

Each source declaration has exactly these fields:

| Field | Meaning |
| --- | --- |
| `id` | Stable short source alias; part of the private record identity |
| `adapter` | `humanevalplus` or `hotpotqa` |
| `path` | Local path, absolute or relative to the recipe file |
| `sha256` | Expected lowercase SHA256 of the complete file |
| `source_url` | HTTPS provenance URL without embedded username/password |
| `revision` | Forty-character hexadecimal revision, or `null` when unavailable |
| `license` | Retained source license label |
| `sha256_origin` | `upstream`, `local`, or explicitly permitted `fixture` |

The reader rejects nonregular files and final-component symlinks, verifies the
digest of the bytes actually parsed, and checks that the observed file did not
change during reading/adaptation. A declaration of `upstream` retains the stated
provenance; it does not itself authenticate an arbitrary URL or revision. In
particular, a local Hotpot digest is consistency evidence, not an upstream
published authenticity claim.

There are at most eight sources, 64 MiB per file, 128 MiB in total, and 20,000
records across all sources. Duplicate source aliases and duplicate original IDs
within a source are rejected. Record IDs retain the source alias and original ID.
Strict JSON rejects duplicate keys, nonfinite numbers and invalid Unicode.
HumanEval+ uses literal LF boundaries, not Unicode `splitlines`; one trailing LF
and normal CRLF framing are accepted, while blank records are rejected. Input
text is preserved without truncation.

The 465 MB LongBench v2 download is outside this reader's size/format contract.
It requires a later bounded adapter; raising a file limit alone would not supply
its prompt, label or context-budget protocol.

## Split the whole source corpus before selection

Preparation first reads all declared records. It builds conservative lexical
group keys using NFKC normalization, case folding and whitespace normalization
of the prompt/question. Every Hotpot context title and complete paragraph body
also contributes a key, including distractors. Thus a reused title with edited
text, or a reused body under another title, connects the affected records.
Original request text is unchanged by this normalization.

A union-find groups all connected records across sources before any budget or
sampling decision. A group's hash binds sorted record IDs and input-derived keys;
labels never affect it. An integer comparison of `SHA256(seed:group_id)` assigns
the entire group to `tune` or `evaluation`. Input order cannot alter the result.
Source aliases, the complete source set, the seed and the rule are part of the
frozen experiment recipe; changing them defines a different preparation.

This is not semantic deduplication. It can conservatively overgroup records, and
shared Hotpot documents can form very large connected components. The report
retains the largest component and actual split sizes. It does not break groups,
change the seed or promise an exact requested record percentage to obtain a
more convenient result.

Within the selected split, record order is frozen by a seeded hash and sources
take turns contributing candidates. The proposal list contains at most 128
requests. **The proposal list is fixed before token/byte filtering.** An excluded
candidate is never replaced by a shorter or otherwise easier one. Records in
the other split and those not sampled remain visible in the complete audit.

## Count complete chat inputs offline

The formal tokenizer profile fixes its model ID/revision, individual local file
hashes, chat-template hash, template arguments, and exact Transformers/tokenizers
versions. The `data` extra pins Transformers 5.19.0, tokenizers 0.23.2 and Jinja2
3.1.6. Keep this environment separate from the frozen engine installation.

Only verified isolated asset copies are loaded, with `local_files_only=True`,
`trust_remote_code=False`, and a fast tokenizer. Counting uses
`apply_chat_template(tokenize=True, add_generation_prompt=True,
truncation=False, return_dict=False)`. It includes the fixed system message,
complete user input, chat framing and assistant generation prefix. No second
encoding step adds special tokens again.

For each proposed request, preparation checks document/corpus byte limits, the
actual serialized request body, complete input tokens and the reserved output
tokens. Accepted input plus `max_tokens` must fit the declared context budget.
Exclusions retain a reason such as `document_bytes_limit`,
`request_bytes_limit`, `input_tokens_limit` or `context_tokens_limit`.
The final application plan must also satisfy the existing 16 MiB plan limit and
the runner's model, tenant, deadline, SLO and request contracts.

Offline counting establishes local tokenizer behavior. The actual serving model
may use different chat settings, extra prompts or another tokenizer. Service
identity/template equivalence, model execution and GPU performance remain
separate gates; no local count silently certifies those facts.

Software tests can opt in to `fixture_utf8`, which counts bytes with explicit
role framing. Its receipt says that these are **not model tokens**. A fixture
source or fixture tokenizer requires `--allow-fixture`; normal preparation and
validation reject them by default.

## Private output bundle

Preparation publishes a new directory without replacing an existing path. The
directory is mode 0700 and its files mode 0600 on POSIX systems. All four kinds
of content below are private, including source aliases and hashes:

| File | Contents |
| --- | --- |
| `plan.json` | Existing runnable application plan: complete messages and bounded request policies; no evaluation-label fields |
| `labels.json` | Selected request-to-source mapping and separate evaluation labels |
| `records.jsonl` | Every source record's group/split, proposal outcome, measured lengths when available, private bindings and selected request ID |
| `manifest.json` | Frozen recipe, source receipts, tokenizer evidence, builder identity, grouping/sampling rules, counts and file digests |

If no proposed request is eligible, `plan.json` is absent. The other files remain
as a valid diagnostic bundle with an empty selected-label list. The system does
not fabricate a request, change splits, truncate input or refill the proposal
list merely to produce a runnable plan.

Do not commit or upload these private bundles. Normal command output contains
counts, fixed scope labels and explicit qualification flags, not prompts,
solutions, document titles, paths or source-record fingerprints. The existing
application runner consumes only `plan.json`; its public latency journals still
do not contain model response text.

## Commands and exit status

From a source checkout, install the data extra in a dedicated environment:

```bash
python3.12 -m venv /data/SpecPilot_Development/environments/specpilot-data-dev15
/data/SpecPilot_Development/environments/specpilot-data-dev15/bin/python \
  -m pip install -e '.[data]'
```

Review [the HumanEval+ recipe](../examples/application_dataset_humaneval.json)
and stage its individually verified tokenizer files at its declared local path.
Raw downloads follow [the source guide](application_datasets.md). Paths in that
example are under `/data/SpecPilot_Development`; change local locations only in
your private recipe and preserve the required provenance and file hashes.

```bash
/data/SpecPilot_Development/environments/specpilot-data-dev15/bin/python \
  -m specpilot application dataset prepare \
  --config examples/application_dataset_humaneval.json \
  --output /data/SpecPilot_Development/datasets/prepared/dev15-human-evaluation

/data/SpecPilot_Development/environments/specpilot-data-dev15/bin/python \
  -m specpilot application dataset validate \
  --dataset /data/SpecPilot_Development/datasets/prepared/dev15-human-evaluation
```

Use a new output directory for another preparation. `validate` reads the existing
bundle; it does not load a tokenizer, reread the original dataset or make network
requests. It verifies file integrity, recipe/receipt consistency, group/split
assignment, fixed proposal accounting, declared budget outcomes and the
plan-to-label mapping. It reports `token_counts_recomputed=false` and
`raw_sources_reverified=false`; `prepare` reports those true after performing
the corresponding local operations. Integrity is byte consistency, not signed
provenance or independent reconstruction of omitted raw source contents.

Both commands use these exit codes:

| Exit | Meaning |
| --- | --- |
| `0` | Valid private bundle with at least one selected request and a runnable plan |
| `1` | Valid diagnostic bundle with zero eligible requests and no plan |
| `2` | Invalid input, unsupported/missing dependencies, changed evidence, or another operational failure |

After exit 0, pass the generated `plan.json` to the existing application
validation/run/experiment commands. Dataset preparation itself performs no HTTP
model request and supplies no credentials.

## Observed acceptance and its limits

The [independent preparation validator](../scripts/validate_application_dataset.py)
and [application-data workflow](../.github/workflows/application-data.yml) keep
raw inputs/private bundles separate from their sanitized public summary. The
CPU validation performed during Dev15 development observed:

| Material | Observed result |
| --- | --- |
| Real HumanEval+ | 164 rows / 11,452,868 bytes; SHA256 `908377f1daf28dcb36846db73a5662b2e05a9907407c2696c89ad9d3b0b04492` |
| Frozen Qwen tokenizer | Three assets / 12,819,393 bytes, matched to the retained inventory for `nvidia/Qwen3.8-27B-NVFP4`, revision `482ca0f3832238542f8f5295dde86b5f22711d80` |
| Independent HumanEval+ preparation check | Under the validator's fixed source IDs, seed 15 and tune percentage 20: 38 tune / 126 evaluation; all 164 prompt/label mappings verified against the original file and all chat counts reproduced by a separate tokenizer load |
| Measured chat input lengths | 88–452 tokens, including complete chat framing and generation prefix, for that fixed builder/template configuration |
| Hotpot software cases | Four independently constructed rows, two document families, with original contexts/labels checked separately; explicitly `official_source=false` |
| Official Hotpot full-file qualification | Not performed: the official CMU endpoint returned HTTP 503 on both attempts |

The token range belongs to this exact preparation, not to arbitrary system
prompts or serving configurations. No model weights were loaded and no model
outputs were produced. This result does not establish pass@1, answer accuracy,
citation quality, inference latency, capacity or speedup. New source-code
revisions retain their own validator results rather than inheriting a previous
source snapshot's qualification.

## Next application gate

Dev16 implements bounded **private model-output collection** tied to each
planned request and a versioned offline Hotpot answer/support/joint scorer. The
public service/SLO journals remain body-free; separate private captures supply
text to the scorer. All offered QA requests stay in the denominator, including
transport failures, truncation and invalid predictions. These rules are verified
with software fixtures, not real model-generated answers.

Code correctness is the next evaluation gate: it needs a separately isolated
executor, resource policy and deterministic handling of generated Python. The
current pipeline captures HumanEval outputs but never executes them or reports
pass@1. Reference-citation matching does not establish semantic entailment.

In parallel, bind the actual model, engine, tokenizer/template and host identity
to the prepared workload, verify a small real-model run, and then execute
predeclared repeated serving comparisons. Official Hotpot full-file validation
remains an explicit pending data gate; the implemented raw-format adapter does
not need to be redesigned merely because its source download was unavailable.
