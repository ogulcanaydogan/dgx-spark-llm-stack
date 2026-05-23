# Smoke Tests

This document maps each smoke script to the hardware profiles it runs against and what it validates.

## Selecting a Profile

Source the hardware profile before running any smoke script:

```bash
# DGX Spark (default)
source configs/env.sh

# H100 / Hopper
HW_PROFILE=h100 source configs/env.sh
```

Each smoke script reads `HW_PROFILE` from the environment (set by `configs/env.sh`) and either runs, branches, or exits early depending on whether the test is applicable to the hardware.

## Per-Profile Mapping

| Script | dgx-spark (default) | h100 |
|---|---|---|
| `smoke_vllm_container.sh` | Full run — builds vLLM image with `TORCH_CUDA_ARCH_LIST=12.1`, `XFORMERS_DISABLE_FLASH_ATTN=1` | Full run — builds with `TORCH_CUDA_ARCH_LIST=9.0`, `XFORMERS_DISABLE_FLASH_ATTN=0` (upstream sm_90 kernels) |
| `smoke_vllm_continuous_batching.sh` | Full run — serial + concurrent OpenAI API load test | Full run — same test with Hopper build args |
| `smoke_tensorrt_llm_attention_sinks.sh` | Full run — validates TRT-LLM 1.1.0rc1 SM90-only assertion fail + 1.2.0 pass | Skip — fail-case assertion is sm_121-specific; H100 pass-case validation deferred |
| `smoke_fp8_workaround.sh` | Full run — validates MXFP8 fail + BF16 workaround on Blackwell | Skip — FP8 is natively supported on Hopper (sm_90) |
| `smoke_notebooks.sh` | Full run — profile-agnostic | Full run — profile-agnostic |
| `smoke_multi_gpu_preflight.sh` | Full run — DGX Spark NVLink distributed preflight | Full run (multi-GPU H100 topology TBD in follow-up) |

## Running All Applicable Smokes

```bash
# DGX Spark
source configs/env.sh
for s in scripts/smoke_*.sh; do bash "$s"; done

# H100
HW_PROFILE=h100 source configs/env.sh
for s in scripts/smoke_*.sh; do bash "$s"; done
```

Scripts that are not applicable to the active profile exit `0` immediately and print a `[skip]` line — they do not count as failures.

## Notes

- `smoke_notebooks.sh` and `smoke_multi_gpu_preflight.sh` are profile-agnostic at the script level; hardware behaviour may differ but the scripts do not branch on `HW_PROFILE`.
- H100-specific TRT-LLM pass-case validation will be added in a follow-up smoke PR once access to an H100 runner is available.
