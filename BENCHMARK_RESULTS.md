# MoE Training Benchmark Results

## Model Configuration
- **Architecture**: DeepSeek-V2-Lite-style Mixture-of-Experts
- **Parameters**: ~3.6B total, ~400M active per token
- **Experts**: 256 routed + 2 shared, top-8 routing
- **Vocab**: 262,144 (DeepSeek V3 tokenizer)
- **Hidden dim**: 1024, MoE intermediate: 512
- **Attention**: 8 heads, 4 KV heads (GQA), RoPE
- **Layers**: 16 transformer blocks
- **Sequence length**: 512

## Optimization Progression

### V1 — Baseline (`bench_training_speed_v1.py`)
- Naive implementation, no optimizations
- **Result**: 2,979 tok/s @ batch=4 on A6000

### V2 — Core Optimizations (`bench_training_speed_v2.py`)
- Flash Attention 2
- BF16 autocast
- Fused AdamW (8-bit via bitsandbytes)
- Gradient accumulation (effective batch 64)
- Activation checkpointing
- Chunked cross-entropy (vocab 262K split into 8 chunks)
- Expandable CUDA memory segments
- **Result**: 4,810 tok/s @ batch=8 on A6000 (+61%)

### V3 — Grouped MM (`bench_training_speed_v3.py`)
- `torch.nn.functional.grouped_mm` (PyTorch 2.6+)
- Single batched matmul for all experts instead of expert-parallel loop
- **Result**: 10,175 tok/s @ batch=32 on A6000 (+242%)

### V4 — Full Stack (`bench_training_speed_v4.py`)
- Apple cut-cross-entropy (Triton kernel, never materializes 262K logits)
- Selective activation checkpointing (MoE layers only, not attention)
- `torch.set_float32_matmul_precision('high')` (TF32)
- `torch.compile(mode='max-autotune-no-cudagraphs')`
- `torch._dynamo.config.cache_size_limit = 64`
- **Result**: 18,512 tok/s @ batch=96 on A6000 (+521%)

## Results Summary (A6000 48GB)

| Version | tok/s | Batch | vs Baseline | VRAM Used |
|---------|-------|-------|-------------|-----------|
| V1 baseline | 2,979 | 4 | — | ~40 GB |
| V2 optimized | 4,810 | 8 | +61% | ~38 GB |
| V3 grouped_mm | 10,175 | 32 | +242% | ~42 GB |
| V4 full stack (batch=96) | 18,512 | 96 | +521% | ~40.3 GB |
| V4 full stack (batch=128) | 19,014 | 128 | +538% | ~47.3 GB |

## Results Summary (H200 NVL 141GB)

| Batch | tok/s (avg) | tok/s (med) | VRAM Used | % VRAM |
|-------|-------------|-------------|-----------|--------|
| 128 | 43,850 | 42,944 | 48.3 GB | 32% |
| **256** | **59,364** | **61,417** | **76.1 GB** | **51%** |
| 384 | 59,449 | 58,312 | 103.9 GB | 69% |
| 512 | 59,609 | 59,253 | 131.7 GB | 88% |

**Best config**: batch=256 (sweet spot — peak median throughput at 51% VRAM)

## Cost Estimates for 5B Tokens (measured throughput)

| GPU | Measured tok/s | Hours | Cost |
|-----|---------------|-------|------|
| 1x RTX A6000 (48GB) | 19,014 | 73h (3 days) | $33 @ $0.45/hr |
| 1x H200 NVL (141GB) | 61,417 | 22.6h (< 1 day) | $64 @ $2.83/hr |

## GPU Pricing Reference (Massed Compute, April 2026)

| GPU | 1x $/hr | VRAM |
|-----|---------|------|
| RTX A5000 (24GB) | $0.44 | 24 GB |
| A30 (24GB) | $0.35 | 24 GB |
| RTX A6000 (48GB) | $0.45-0.57 | 48 GB |
| L40S (48GB) | $0.88 | 48 GB |
| RTX 6000 ADA (48GB) | $0.79 | 48 GB |
| A100 (80GB) | $1.25-1.28 | 80 GB |
| RTX PRO 6000 Blackwell (96GB) | $1.74 | 96 GB |
| H100 (80GB) | $2.40 | 80 GB |
| H200 NVL (141GB) | $2.83 | 141 GB |
