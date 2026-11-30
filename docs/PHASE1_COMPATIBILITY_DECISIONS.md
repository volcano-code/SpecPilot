# Phase 1 — model and engine compatibility

**Evidence snapshot:** 2026-11-28. **Status:** candidate profile documented; repository integration, dependency install and local GPU smoke pending.

## Engine
- Candidate: SGLang `v0.5.23`.
- Official release page marks v0.5.23 Latest; released 2026-11-02.
- NVIDIA CUDA 13 image: `lmsysorg/sglang:v0.5.23`.
- v0.5.23 declares Python >=3.11 and pins PyTorch 2.14.1, Transformers 5.19.0, Tokenizers 0.23.2, CUDA Python >=13.0, FlashInfer 0.7.2 cu13, SGLang Kernel 0.4.10.
- Candidate commit: `297e54fd105e974cdf401e5b4d20253a22c16f90`.
- Preserve v0.5.22 as legacy baseline. Its SpecPilot patch is version-specific and must remain untouched.

## Primary model
- Repo: `nvidia/Qwen3.8-27B-NVFP4`
- Revision: `482ca0f3832238542f8f5295dde86b5f22711d80`
- License shown by Hugging Face: Apache-2.0.
- Repository display size: 21.9 GB.
- Mixed NVFP4/FP8: model card says MLP and lm_head NVFP4; self-attention and linear-attention layers FP8.
- Official SGLang cookbook documents RTX 5090 single-GPU recipes and hybrid GDN/full-attention state/KV sizing.
- The cookbook's 202-configuration validation sweep is on v0.5.19. It is prior evidence, not proof for v0.5.23 on this user's configuration.

## First serving path
1. Target-only.
2. In-checkpoint MTP through SGLang EAGLE/NEXTN path:
   `--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`
3. DSpark: `RadixArk/Qwen3.8-27B-DSpark`; action parameter is block/gamma, not EAGLE steps.
4. DFlash2: `incoai/Qwen3.8-27B-DFlash2`; documented block size 8.
5. Do not assume all methods share a common depth or adapter.

## Hardware
RTX 5090 D is 32GB, SM120. Cookbook states `trtllm_mha` is SM100-only and uses FlashInfer for SM120 recipes; Triton is documented fallback for specific MTP/FlashInfer compatibility cases. GDN state pool and Attention KV pool compete for memory. Pin memory ratio, KV dtype, SSM dtype, prefill chunk, graph and speculative intermediate-state settings per recipe. Never copy a generic `mem_fraction_static` across target-only/MTP/DSpark/DFlash2.

## Gates
- [ ] GitHub repository URL and cloud branch established.
- [ ] SGLang release and commit pinned.
- [ ] Dependency dry-run passes in isolated environment.
- [ ] CPU contract tests pass.
- [ ] No v0.5.22 patch applied to v0.5.23.
- [ ] Model revision/license reverified before download.
- [ ] Disk headroom confirmed before downloading 21.9GB checkpoint plus cache.
- [ ] Target-only smoke passes on RTX 5090 D.
- [ ] MTP smoke passes with correctness, memory and startup logs.

## Official sources
- https://github.com/sgl-project/sglang/releases
- https://github.com/sgl-project/sglang/blob/v0.5.23/python/pyproject.toml
- https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
- https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/tree/482ca0f3832238542f8f5295dde86b5f22711d80
