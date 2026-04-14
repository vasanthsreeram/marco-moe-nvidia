# MoE Pre-training on NVIDIA GPUs

End-to-end Mixture-of-Experts pre-training using PyTorch + CUDA. We drop-upcycle a dense Gemma 3 270M into a 4.73B sparse MoE (256 experts, 4 active per token) and pre-train it on FineWeb-EDU.

Ported from the [Apple Silicon MLX version](https://github.com/vasanth-s/marco-moe-apple-silicon) to take advantage of NVIDIA GPU hardware.

## Key Differences from Apple Silicon Version

| | Apple Silicon (MLX) | NVIDIA (PyTorch+CUDA) |
|---|---|---|
| Framework | MLX | PyTorch |
| Expert dispatch | `mx.gather_mm` + `SwitchGLU` | Padded-batched bmm |
| Compilation | `mx.compile` | `torch.compile` |
| Mixed precision | Native bf16 | `torch.amp` with bf16 |
| Attention | MLX SDPA | Flash Attention (via `F.scaled_dot_product_attention`) |
| Memory optimization | `mx.checkpoint` | `torch.utils.checkpoint` |
| Multi-GPU | N/A | Ready for DDP/FSDP |

## Model Architecture

| Config | Value |
|--------|-------|
| Base model | Gemma 3 270M |
| Total parameters | 4.73B |
| Active parameters/token | ~270M |
| Experts | 256 total, 4 active |
| Expert dimension | 512 |
| Hidden size | 640 |
| Layers | 18 |
| Attention | GQA (4 heads, 1 KV head) |
| Activation | SwiGLU |
| Router | Learned, top-4 softmax |

## Quick Start

### Requirements

```bash
pip install torch transformers safetensors
```

### 1. Download the base model

```bash
huggingface-cli download google/gemma-3-270m --local-dir models/gemma-3-270m-bf16
```

### 2. Drop-upcycle to MoE

```bash
python scripts/drop_upcycle_gemma_moe.py
```

This converts the 270M dense model into a 4.73B sparse MoE (~9.2 GB).

### 3. Download training data

```bash
python download_test_data.py
```

Downloads 52M tokens from FineWeb-EDU (~234 MB).

### 4. Pre-train

```bash
python train.py
```

Automatically resumes from the latest checkpoint if interrupted.

## Training Optimizations

| Optimization | Notes |
|---|---|
| `torch.compile` | Fuses forward+backward operators via Triton |
| `torch.amp` (bf16) | Halves memory, doubles throughput on Ampere+ |
| Flash Attention | Via `F.scaled_dot_product_attention` — fused CUDA kernel |
| Gradient checkpointing | Recomputes activations during backward to save VRAM |
| Padded-batched dispatch | Sort tokens by expert, pad, single bmm — max GPU utilization |
| Batch size tuning | BS=16 default, increase for GPUs with more VRAM |

## Benchmarking

```bash
# Padded-batched dispatch (recommended)
python benchmarks/bench_padded_batched.py

# With torch.compile comparison
python benchmarks/bench_compiled.py

# Dense baseline (Gemma 270M, no MoE)
python benchmarks/bench_dense_baseline.py

# Naive per-token dispatch (slow baseline)
python benchmarks/bench_naive_pytorch.py
```

## Drop-Upcycling

We implement the method from [Marco-MoE](https://github.com/AIDC-AI/Marco-LLM/tree/main/Marco-MoE) (Alibaba AIDC-AI):

1. **Split** each FFN layer's gate/up/down projections into 4 slices along the intermediate dimension
2. **Replicate** each slice 64x -> 256 experts total
3. **Scale** all expert weights by lambda = 64^(1/3) ~ 4.0 to correct the magnitude mismatch from splitting
4. **Drop 10%** of weights in each replica and reinitialize with Gaussian(mean, std) of dropped values — this breaks symmetry and promotes expert specialization
5. **Initialize routers** with N(0, 0.01)

## Project Structure

```
marco-moe-nvidia/
├── gemma3_moe.py                    # Gemma 3 MoE model (PyTorch + CUDA)
├── train.py                          # Pre-training with torch.compile + padded dispatch
├── download_test_data.py            # FineWeb-EDU data downloader
├── scripts/
│   └── drop_upcycle_gemma_moe.py    # Dense -> MoE conversion
├── benchmarks/
│   ├── bench_padded_batched.py      # Padded-batched dispatch benchmark
│   ├── bench_compiled.py            # torch.compile comparison benchmark
│   ├── bench_dense_baseline.py      # Dense 270M baseline
│   └── bench_naive_pytorch.py       # Naive per-token dispatch (slow)
└── docs/
    └── kernel-panic.md              # GPU watchdog crash analysis (Apple Silicon)
```

## References

- [Marco-MoE: Mixture of Experts with Efficient Upcycling](https://github.com/AIDC-AI/Marco-LLM) — Alibaba AIDC-AI
- [FineWeb-EDU](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) — HuggingFace
- [Gemma 3](https://huggingface.co/google/gemma-3-270m) — Google

## License

MIT
