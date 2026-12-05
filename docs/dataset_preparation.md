# Reproducible formal prompt preparation

SpecPilot now has an executable dataset preparation path. It pins source bytes,
target and draft revisions, tokenizer bytes and tokenizer software. It groups
related prompts before assigning train/validation/test, measures actual target
token counts, applies the engine token budget and writes a portable checked
bundle. The output is an input artifact; it provides no GPU performance evidence.

**v0.5 public option:** the separate `dataset_gsm8k_qwen3.json` recipe has now
produced and verified all 7,473 real questions with the pinned public Qwen3
tokenizer. The release includes the prepared input bundle and its source license.
See [the public Qwen3 profile](public_qwen3_profile.md). The Llama-specific access
status below still applies to the original recipe.

## Status of the delivered default

`configs/dataset_gsm8k.json` is a concrete, pinned **math workload** recipe. It
uses only questions from the official GSM8K training file, splitting those
questions into separate SpecPilot cost-model train/validation/test groups. These
are infrastructure experiment splits, not a replacement GSM8K accuracy benchmark.
No answer labels are sent to the server. No claim about general chat, code or
long-context performance follows from this narrow workload.

On 2026-10-21 the official source was downloaded and its bytes verified:

| Item | Frozen identity |
| --- | --- |
| Source | `openai/grade-school-math`, `grade_school_math/data/train.jsonl` |
| Source commit | `3101c7d5072418e28b9008a6636bde82a006892c` |
| Source SHA256 | `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465` |
| Source size | 4,166,206 bytes, 7,473 records |
| Source license | MIT; retain upstream attribution when redistributing source data |
| Target | `meta-llama/Llama-3.1-8B-Instruct` |
| Target revision | `0e9e39f249a16976918f6564b8830bc894c89659` |
| Draft | `lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge` |
| Draft revision | `4a8e38f7dbee5d6dc82369f59a58540855fe09af` |
| Tokenizer implementation | `transformers==5.19.0`, `tokenizers==0.23.2`, matching the pinned SGLang 0.5.22 dependency recipe |

The target repository is gated. The exact tokenizer download returned HTTP 401
without authorized credentials. The access probe is retained in
`reports/dataset_preparation/access_probe.json`. Therefore **a Llama-tokenized
formal GSM8K bundle has not been produced in this cloud session**. Llama token counts and
length-bucket populations have not been invented. The source grouping audit
does not require a tokenizer and is retained separately.

Public metadata is sufficient to freeze the target/draft commits and the target
tokenizer Git blob identities. It is not evidence that model weights are locally
available or that they execute on the RTX 5090. The pipeline never accepts a
license, downloads model weights, or substitutes an unverified tokenizer mirror.

## Run the preparation

From the project root, fetch the pinned public source into a new directory:

```bash
python -m specpilot dataset fetch \
  --config configs/dataset_gsm8k.json \
  --output data/gsm8k-source
```

The downloader only fetches source JSONL. It requires an HTTPS URL containing the
immutable source revision, rejects credentials in the URL, checks the SHA256,
and writes `prepare.json` with the resolved source path. Existing destinations
are refused. A partial failed download never creates a successful preparation
manifest.

Place the following four **authorized files from the exact target revision** in
`assets/llama-3.1-8b-tokenizer/` (or change `tokenizer.path` in `prepare.json`):

- `config.json`
- `special_tokens_map.json`
- `tokenizer.json`
- `tokenizer_config.json`

The recipe checks each file against the immutable Git blob hash returned by the
official model repository. The prepared output additionally records each actual
SHA256. A tokenizer from another model/revision is rejected. Only the pinned files
are copied to a temporary loader directory; unpinned local metadata and Python
files cannot influence loading. `trust_remote_code=False` and
`local_files_only=True` are mandatory.

Install the pinned CPU tokenizer dependencies in the experiment environment:

```bash
python -m pip install transformers==5.19.0 tokenizers==0.23.2
python -m specpilot dataset prepare \
  --config data/gsm8k-source/prepare.json \
  --output data/gsm8k-prepared
python -m specpilot dataset check --dataset data/gsm8k-prepared
```

These packages do not require loading target model weights for tokenization. The
preparer refuses a different installed tokenizer package version; an intentional
dependency change requires a new recipe and a new prepared artifact. The same
tokenizer implementation and `add_special_tokens` behavior must be used by the
inference server. Compare the server's reported prompt-token count against the
prepared `input_tokens` during GPU acceptance; a server mismatch invalidates the
length assumptions and must be fixed before experiments.

## Tokenization and budgets

The supported protocol is raw `prompt` text sent to `/v1/completions`.
`AutoTokenizer.encode(..., add_special_tokens=True, truncation=False)` measures
exact input IDs using the pinned target tokenizer. This does not apply a chat
template, pad prompts, truncate text, or estimate tokens from characters. Prompt
text and a hash of the actual token-ID sequence are retained. Chat-completion
workloads require a separately implemented, pinned rendering protocol before
they can be considered formal inputs.

The default reserves 512 output tokens and allows at most 3,072 input tokens
inside a 4,096-token context. Oversized prompts are excluded and logged with
their actual token count; they are never silently truncated. The possible
buckets are `1-128`, `129-256`, `257-512`, `513-1024`, and `1025-3072`. Only buckets
with enough actual records in every required split should be selected for a
formal experiment. The recipe cannot make GSM8K into a long-context benchmark by
declaring larger bucket boundaries.

## Split and leakage rules

Grouping happens on the complete source before length filtering. The connected
components include all of the following relationships:

1. Equal text after Unicode NFKC, case and whitespace normalization.
2. Equal lexical templates after replacing numeric values with a common marker.
3. Explicit shared trajectory or family IDs when `group_field` is configured.
4. Token-shingle Jaccard similarity at least 0.8, using three-token shingles by
   default. The inverted index considers every pair that can have positive
   similarity; transitive matches remain in one component.

The component identifier hashes its sorted source record IDs. A seeded SHA256
assignment places the entire component in train, val or test with the configured
0.6/0.2/0.2 probabilities. This is deterministic grouping and assignment, not an
exact row-count quota. A large family stays together even if that creates uneven
splits. Insufficient populated splits fail preparation rather than breaking a
family to fill a quota.

These rules are lexical safeguards. They cannot establish semantic independence
of every paraphrase or unknown template family. If a source provides trajectory
IDs or generation-template IDs, configure `group_field`; every record must then
contain a value. Dataset changes, family-rule changes and split-seed changes
require a new artifact before tuning. Do not change them after looking at test
performance.

## Bundle contract

The bundle contains `train.jsonl`, `val.jsonl`, `test.jsonl`, `excluded.jsonl`, and
`manifest.json`. Every retained prompt carries:

| Field | Meaning |
| --- | --- |
| `record_id`, `source`, `original_id`, `source_line` | Traceable source location |
| `prompt`, `prompt_id`, `normalized_prompt_sha256` | Original and normalized text identity |
| `group_id`, `declared_group`, `split` | Frozen family/component split |
| `input_tokens`, `token_ids_sha256` | Actual token length and encoded sequence identity |
| `length_bucket`, `max_tokens` | Context condition and reserved generation budget |

The manifest records source versions/licenses/hashes, target/draft versions,
tokenizer asset hashes and implementation versions, budgets, grouping rules,
counts, per-split length distributions and all output file hashes. `formal_ready`
only indicates that the artifact used actual pinned inputs and tokenization;
`performance_claims_allowed` remains false.

`check_dataset` verifies file hashes, source/model/tokenizer identities, budgets,
counts, deterministic assignments and cross-split groups, then recomputes lexical
grouping across retained prompts to detect a mislabeled family. The files are
portable and need no tokenizer or GPU to perform this structural check. This is
an integrity and reproducibility check, not a signed statement of authenticity.

Fixture sources and the isolated `fixture_lexical` tokenizer are available for
CPU software tests only. They require `--allow-fixture`, set
`contains_fixture_data=true` and `formal_ready=false`, and cannot be relabeled as
real target token measurements by omitting the permission flag.

## Primary sources

- [Official GSM8K repository](https://github.com/openai/grade-school-math)
- [Frozen source file](https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl)
- [Official target metadata](https://huggingface.co/api/models/meta-llama/Llama-3.1-8B-Instruct)
- [Frozen target tokenizer tree](https://huggingface.co/api/models/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659)
- [Frozen draft repository](https://huggingface.co/lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge/tree/4a8e38f7dbee5d6dc82369f59a58540855fe09af)
- [SGLang 0.5.22 dependency pins](https://github.com/sgl-project/sglang/blob/v0.5.22/python/pyproject.toml)
- [Transformers tokenizer API](https://huggingface.co/docs/transformers/main_classes/tokenizer)
