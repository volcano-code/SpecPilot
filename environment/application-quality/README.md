# Private-output and quality acceptance evidence

`dev16/` retains the sanitized result of the independent validator executed in
the development executor on 2026-12-11. It is separate from GitHub Actions runs;
the [hosted workflow](../../.github/workflows/application-quality.yml) exercises
the current PR source and publishes its own execution artifact.

The retained campaign made eleven actual loopback HTTP/SSE requests: ten QA
software cases and one coding case. Seven transports completed; one each ended
with HTTP rejection, missing DONE, a private output limit and a deadline expiry.
All ten offered QA requests stayed in the score denominator. Three responses
were scored, two had invalid predictions, one was truncated, one exceeded its
byte limit, and three failed transport. The coding response was not executed or
called correct. Observed/retained response bytes were 1,309/541.

The two files contain aggregate counts, fixed scopes, twelve reference metrics
and twelve public code/configuration hashes. No raw prompts, source paragraphs,
reference labels, answers, credentials, endpoint/model aliases or private request
fingerprints are included. The fixture scores are deliberately constructed
software expectations, not measurements of a model's quality or performance.

Verify from the same source checkout:

```bash
python scripts/validate_application_quality.py \
  --verify-artifacts environment/application-quality/dev16
```

Verification rehashes the declared source allowlist and rejects changed bytes.
It checks a consistent retained result, not the complete original environment
or the omitted private inputs. A new source revision requires its own result.

The companion [Dev16 data-preparation result](../application-data/dev16/)
rechecked all 164 official HumanEval+ records and the frozen tokenizer, and
recounted four separate Hotpot software fixtures with the new builder-v2 prompt.
Those Hotpot inputs measured 223 tokens under the fixed template. Official
Hotpot full-file validation and real model/GPU execution remain pending.
