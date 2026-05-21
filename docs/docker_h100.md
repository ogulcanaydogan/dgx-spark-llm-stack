# Docker Compose Stack: vLLM + OpenAI API (H100)

This guide runs the vLLM image on NVIDIA H100 (Hopper sm_90) via the H100 compose overlay. It mirrors the DGX Spark flow in `compose_vllm.md` with H100-specific build args (`TORCH_CUDA_ARCH_LIST=9.0`, `XFORMERS_DISABLE_FLASH_ATTN=0`).

## Scope and Defaults

- Compose file: `docker/compose/vllm.h100.yml`
- Default vLLM ref: `v0.18.0`
- Default API port: `8000`
- Default model: `Qwen/Qwen2.5-0.5B-Instruct`
- Base image: `nvcr.io/nvidia/pytorch:25.11-py3` (multi-arch — same as DGX Spark)
- `TORCH_CUDA_ARCH_LIST=9.0` (Hopper sm_90)
- `XFORMERS_DISABLE_FLASH_ATTN=0` — flash-attention ships upstream sm_90 kernels and does not need the GB10 workaround
- `XFORMERS_BUILD_JOBS=4` — H100 hosts typically have more memory headroom than DGX Spark; raise further if your build machine allows

## Prerequisites

- x86_64 host with Hopper-class GPU (`nvidia-smi -q | grep -i hopper`)
- CUDA 12.4 or later on host (matches `configs/profiles/h100.env`)
- Docker + Compose plugin (`docker compose version`)
- NVIDIA container runtime healthy (`docker info | grep -i nvidia`)

## Bring Up the Stack

From repo root:

```bash
mkdir -p "$HOME/.cache/huggingface"

docker compose -f docker/compose/vllm.h100.yml config
docker compose -f docker/compose/vllm.h100.yml up -d --build
```

Status and logs:

```bash
docker compose -f docker/compose/vllm.h100.yml ps
docker compose -f docker/compose/vllm.h100.yml logs -f vllm
```

## Smoke Validation

### Health endpoint

```bash
curl -sf http://127.0.0.1:8000/health
```

### OpenAI models endpoint

```bash
curl -sf http://127.0.0.1:8000/v1/models | jq '.data | length'
```

### Chat completion

```bash
curl -sf http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "ping"}],
    "max_tokens": 8
  }'
```

## Notes vs DGX Spark

| Aspect | DGX Spark (`vllm.yml`) | H100 (`vllm.h100.yml`) |
|---|---|---|
| GPU arch | sm_121 (GB10/Blackwell) | sm_90 (Hopper) |
| `TORCH_CUDA_ARCH_LIST` | `12.1` | `9.0` |
| `XFORMERS_DISABLE_FLASH_ATTN` | `1` (GB10 workaround) | `0` (upstream kernels) |
| Default container name | `dgx-spark-vllm-compose` | `h100-vllm-compose` |
| Default image tag | `dgx-spark-vllm-compose:v0.18.0` | `h100-vllm-compose:v0.18.0` |

## Tear Down

```bash
docker compose -f docker/compose/vllm.h100.yml down
```
