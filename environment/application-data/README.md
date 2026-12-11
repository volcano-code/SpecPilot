# Dev15 application-data preparation evidence

The retained [numeric report](dev15/application_dataset_validation.json) and
[integrity seal](dev15/upload_manifest.json) come from an actual development
executor run on 2026-12-11. They are not a GitHub Actions result. The separate
`Application dataset preparation` workflow executes the same protocol against
each PR revision and retains its own source-bound report.

This execution verified the official fixed HumanEval+ bytes (164 records), three
frozen Qwen tokenizer/template assets, and both predeclared data splits. A second
real tokenizer load independently reproduced all 164 selected chat-input counts
and checked each prompt/label mapping against the original input. The HotpotQA
campaign contains four explicitly constructed software records; the official
CMU download was unavailable and full-corpus qualification remains pending.

The report includes only numeric counts, fixed scope/status labels, dependency
versions, and hashes of ten listed public source/configuration files. Raw data,
tokenizer assets, private plans, labels, local paths and private request hashes
are excluded. No model weights, model execution, model quality or GPU speedup
are established by this preparation result.

Verify the report against its corresponding source checkout:

```bash
python scripts/validate_application_dataset.py \
  --verify-artifacts environment/application-data/dev15
```

A changed listed source file produces `source_mismatch`; inspect historical
evidence using the revision that produced it. Hashes establish byte consistency,
not signed provenance or a trusted execution environment.
