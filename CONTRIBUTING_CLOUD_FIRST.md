# Contributing to SpecPilot (cloud-first)

1. Work on feature branches; keep `main` releasable.
2. Add CPU tests for policy, schema, configuration and adapter changes.
3. Never commit model weights, cache files, credentials or raw personal prompts.
4. Pin upstream engine tag/commit and record patch hashes.
5. The v0.5.22 SGLang patch is legacy-only.
6. CPU CI is required for all PRs.
7. GPU CI is manual and restricted to a trusted self-hosted runner.
8. Never run untrusted PR code on a privileged GPU runner.
9. Performance claims require raw traces, fixed configuration, tuned baselines, repeated runs and correctness checks.
10. Attribute upstream and SpecPilot contributions accurately.
