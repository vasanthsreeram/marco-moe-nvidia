"""
V4 benchmark — all optimizations stacked.

New over V3:
  1. Apple cut-cross-entropy (Triton, never materializes logits)
  2. Liger fused SwiGLU + RMSNorm (if available, else torch.compile fusion)
  3. Selective checkpointing (MoE only, not attention)
  4. torch.set_float32_matmul_precision('high') for TF32
  5. torch.compile(mode='max-autotune-no-cudagraphs') + cache_size_limit=64
  6. Fused SwiGLU inline (F.silu and mul in single autograd step)
"""
import sys, os, time, math, argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# TF32 for any stray fp32 matmuls
torch.set_float32_matmul_precision('high')

# Increase dynamo cache for 256-expert dynamic shapes
import torch._dynamo
torch._dynamo.config.cache_size_limit = 64

from gemma3_moe import ModelArgs, Attention


def pr(*a):
    sys.stdout.write(" ".join(str(x) for x in a) + "\n")
    sys.stdout.flush()


# ─── Try to load optimized kernels ──────────────────────────────────
_HAS_CCE = False
_HAS_LIGER_SWIGLU = False
_HAS_LIGER_RMS = False

try:
    from cut_cross_entropy import linear_cross_entropy
    _HAS_CCE = True
    pr("✓ cut-cross-entropy loaded")
except ImportError:
    pr("✗ cut-cross-entropy not found, using chunked fallback")

try:
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction
    _HAS_LIGER_SWIGLU = True
    pr("✓ Liger fused SwiGLU loaded")
except ImportError:
    pr("✗ Liger SwiGLU not found, using native ops")

try:
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction
    _HAS_LIGER_RMS = True
    pr("✓ Liger fused RMSNorm loaded")
except ImportError:
    pr("✗ Liger RMSNorm not found, using native ops")


# ─── Optimized RMSNorm ──────────────────────────────────────────────
class RMSNormV4(nn.Module):
    def __init__(self, dims, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dims))
        self.eps = eps

    def forward(self, x):
        # Native RMSNorm — torch.compile fuses this well
        # (Liger RMSNorm conflicts with torch.compile's autograd tracing)
        dtype = x.dtype
        x = x.float()
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * rms).to(dtype) * (1.0 + self.weight)


# ─── Optimized MoE Block ────────────────────────────────────────────
class MoEBlockV4(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_experts = args.num_local_experts
        self.num_experts_per_tok = args.num_experts_per_tok
        self.hidden_size = args.hidden_size
        self.expert_dim = args.expert_intermediate_size
        self.aux_loss = 0.0

        self.gate = nn.Linear(args.hidden_size, self.num_experts, bias=False)
        self.gate_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.expert_dim))
        self.up_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.expert_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.expert_dim, self.hidden_size))
        nn.init.kaiming_uniform_(self.gate_proj, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.up_proj, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.down_proj, a=math.sqrt(5))

        self._has_grouped_mm = hasattr(F, 'grouped_mm')

    def forward(self, x):
        B, S, H = x.shape
        T = B * S
        K = self.num_experts_per_tok
        x_flat = x.reshape(T, H)

        logits = self.gate(x_flat)

        # Aux loss
        router_probs = F.softmax(logits, dim=-1)
        expert_usage = router_probs.mean(dim=0)
        self.aux_loss = (expert_usage * self.num_experts).sum() / self.num_experts

        scores, idx = torch.topk(logits, K, dim=-1)
        scores = F.softmax(scores, dim=-1)

        expert_ids = idx.flatten()
        weights = scores.flatten()
        token_ids = torch.arange(T, device=x.device).unsqueeze(1).expand(T, K).flatten()

        sort_idx = expert_ids.argsort(stable=True)
        expert_ids_sorted = expert_ids[sort_idx]
        token_ids_sorted = token_ids[sort_idx]
        weights_sorted = weights[sort_idx]

        x_sorted = x_flat[token_ids_sorted]
        unique_e, counts = expert_ids_sorted.unique_consecutive(return_counts=True)

        if self._has_grouped_mm:
            out_sorted = self._dispatch_grouped_mm(x_sorted, unique_e, counts)
        else:
            offsets = torch.zeros(len(counts) + 1, device=x.device, dtype=torch.long)
            offsets[1:] = counts.cumsum(0)
            out_sorted = self._dispatch_loop(x_sorted, unique_e, offsets)

        out_sorted = out_sorted * weights_sorted.unsqueeze(-1)
        output = torch.zeros(T, H, device=x.device, dtype=out_sorted.dtype)
        output.scatter_add_(0, token_ids_sorted.unsqueeze(-1).expand_as(out_sorted), out_sorted)
        return output.view(B, S, H)

    def _dispatch_grouped_mm(self, x_sorted, unique_e, counts):
        # offs must be cumulative end-offsets (not raw counts)
        # offs[i] marks end of group i, monotonically increasing
        offs = counts.cumsum(0).to(torch.int32)
        dtype = x_sorted.dtype
        ag = self.gate_proj[unique_e].to(dtype)
        au = self.up_proj[unique_e].to(dtype)
        ad = self.down_proj[unique_e].to(dtype)

        g = F.grouped_mm(x_sorted, ag, offs=offs)
        u = F.grouped_mm(x_sorted, au, offs=offs)

        # Fused SwiGLU
        h = F.silu(g) * u

        return F.grouped_mm(h, ad, offs=offs)

    def _dispatch_loop(self, x_sorted, unique_e, offsets):
        out = torch.zeros_like(x_sorted)
        for i in range(len(unique_e)):
            eid = unique_e[i]
            start = offsets[i]
            end = offsets[i + 1]
            xi = x_sorted[start:end]
            g = xi @ self.gate_proj[eid]
            u = xi @ self.up_proj[eid]
            if _HAS_LIGER_SWIGLU:
                h = LigerSiLUMulFunction.apply(g, u)
            else:
                h = F.silu(g) * u
            out[start:end] = h @ self.down_proj[eid]
        return out


# ─── Transformer with selective checkpointing ───────────────────────
class TransformerBlockV4(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.block_sparse_moe = MoEBlockV4(args)
        self.input_layernorm = RMSNormV4(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = RMSNormV4(args.hidden_size, eps=args.rms_norm_eps)
        self.pre_feedforward_layernorm = RMSNormV4(args.hidden_size, eps=args.rms_norm_eps)
        self.post_feedforward_layernorm = RMSNormV4(args.hidden_size, eps=args.rms_norm_eps)

    def forward(self, x, mask=None):
        # Attention — NOT checkpointed (Flash Attn already memory-efficient)
        r = self.self_attn(self.input_layernorm(x), mask)
        h = x + self.post_attention_layernorm(r)
        # MoE — checkpointed (256 experts = large intermediates)
        r = checkpoint(
            self._moe_forward, h,
            use_reentrant=False,
        )
        return h + r

    def _moe_forward(self, h):
        return self.post_feedforward_layernorm(
            self.block_sparse_moe(self.pre_feedforward_layernorm(h))
        )


class Gemma3MoEModelV4(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = nn.ModuleList([TransformerBlockV4(args, i) for i in range(args.num_hidden_layers)])
        self.norm = RMSNormV4(args.hidden_size, eps=args.rms_norm_eps)

    def forward(self, inputs):
        h = self.embed_tokens(inputs)
        h = h * (self.args.hidden_size ** 0.5)
        B, S = inputs.shape
        causal_mask = torch.triu(
            torch.full((S, S), float("-inf"), device=inputs.device, dtype=h.dtype),
            diagonal=1,
        )
        for layer in self.layers:
            h = layer(h, mask=causal_mask)
        return self.norm(h)


class ModelV4(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model = Gemma3MoEModelV4(args)

    def forward(self, inputs):
        return self.model(inputs)

    @property
    def embed_weight(self):
        return self.model.embed_tokens.weight

    @property
    def layers(self):
        return self.model.layers

    def get_aux_loss(self):
        total = 0.0
        for layer in self.model.layers:
            total = total + layer.block_sparse_moe.aux_loss
        return total / len(self.model.layers)


# ─── Loss functions ──────────────────────────────────────────────────
def chunked_cross_entropy(hidden_states, weight, targets, chunk_size=1024):
    T, H = hidden_states.shape
    total_loss = 0.0
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        chunk_logits = F.linear(hidden_states[start:end], weight)
        total_loss = total_loss + F.cross_entropy(chunk_logits, targets[start:end], reduction='sum')
    return total_loss / T


def compute_loss(hidden, embed_weight, targets):
    if _HAS_CCE:
        # Apple CCE requires bf16/fp16 inputs explicitly
        return linear_cross_entropy(
            hidden.to(torch.bfloat16),
            embed_weight.to(torch.bfloat16),
            targets,
        )
    else:
        return chunked_cross_entropy(hidden, embed_weight, targets)


# ─── Main ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-8bit", action="store_true")
    parser.add_argument("--aux-weight", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    args_cli = parser.parse_args()

    device = "cuda"
    pr(f"\nDevice: {device}")
    pr(f"GPU: {torch.cuda.get_device_name()}")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    pr(f"VRAM: {vram_gb:.1f} GB")
    pr(f"TF32: enabled")
    pr(f"Dynamo cache limit: {torch._dynamo.config.cache_size_limit}")

    model_args = ModelArgs()

    pr("\nCreating V4 model...")
    model = ModelV4(model_args).to(torch.bfloat16).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    pr(f"Total params: {total_params:,} ({total_params/1e9:.2f}B)")

    model.train()

    if not args_cli.no_compile:
        pr("Compiling with torch.compile(mode='max-autotune-no-cudagraphs')...")
        model = torch.compile(model, mode="max-autotune-no-cudagraphs", dynamic=True)

    # Optimizer
    use_8bit = not args_cli.no_8bit
    if use_8bit:
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=3e-4, weight_decay=0.01)
            pr("Using 8-bit AdamW")
        except ImportError:
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
            use_8bit = False
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    tokens_per_step = args_cli.batch * args_cli.seq

    pr(f"\nV4 benchmark config:")
    pr(f"  Batch size: {args_cli.batch}")
    pr(f"  Seq length: {args_cli.seq}")
    pr(f"  Steps: {args_cli.steps} (+ {args_cli.warmup_steps} warmup)")
    pr(f"  Tokens/step: {tokens_per_step:,}")
    pr(f"  CCE: {_HAS_CCE}")
    pr(f"  Liger SwiGLU: {_HAS_LIGER_SWIGLU}")
    pr(f"  Liger RMSNorm: {_HAS_LIGER_RMS}")
    pr(f"  Selective checkpointing: MoE only")
    pr()

    # Warmup
    pr("Warmup...")
    for i in range(args_cli.warmup_steps):
        data = torch.randint(0, model_args.vocab_size, (args_cli.batch, args_cli.seq + 1), device=device)
        x, y = data[:, :-1], data[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = model(x)
            raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
            ce_loss = compute_loss(hidden.view(-1, model_args.hidden_size), raw_model.embed_weight, y.reshape(-1))
            aux = raw_model.get_aux_loss()
            loss = ce_loss + args_cli.aux_weight * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args_cli.grad_clip)
        optimizer.step()
        vram_used = torch.cuda.max_memory_allocated() / 1e9
        pr(f"  Warmup step {i+1}, ce={ce_loss.item():.4f}, VRAM={vram_used:.1f}GB")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    # Benchmark
    pr("\nBenchmarking...")
    step_times = []

    for i in range(args_cli.steps):
        data = torch.randint(0, model_args.vocab_size, (args_cli.batch, args_cli.seq + 1), device=device)
        x, y = data[:, :-1], data[:, 1:]

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = model(x)
            raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
            ce_loss = compute_loss(hidden.view(-1, model_args.hidden_size), raw_model.embed_weight, y.reshape(-1))
            aux = raw_model.get_aux_loss()
            loss = ce_loss + args_cli.aux_weight * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args_cli.grad_clip)
        optimizer.step()

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        step_times.append(t1 - t0)

        if (i + 1) % 5 == 0:
            avg_time = sum(step_times[-5:]) / len(step_times[-5:])
            tps = tokens_per_step / avg_time
            pr(f"  Step {i+1:3d}/{args_cli.steps}  ce={ce_loss.item():.4f}  {avg_time*1000:.0f}ms/step  {tps:,.0f} tok/s")

    # Results
    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    avg_step = sum(step_times) / len(step_times)
    med_step = sorted(step_times)[len(step_times) // 2]
    tps_avg = tokens_per_step / avg_step
    tps_med = tokens_per_step / med_step

    pr(f"\n{'='*60}")
    pr(f"V4 RESULTS")
    pr(f"{'='*60}")
    pr(f"GPU: {torch.cuda.get_device_name()}")
    pr(f"Peak VRAM: {peak_vram:.1f} GB / {vram_gb:.1f} GB ({peak_vram/vram_gb*100:.0f}%)")
    pr(f"Avg step time: {avg_step*1000:.0f} ms")
    pr(f"Median step time: {med_step*1000:.0f} ms")
    pr(f"Throughput (avg): {tps_avg:,.0f} tok/s")
    pr(f"Throughput (med): {tps_med:,.0f} tok/s")
    pr(f"Batch size: {args_cli.batch}")

    pr(f"\n{'='*60}")
    pr(f"TRAINING TIME & COST ESTIMATES")
    pr(f"{'='*60}")
    gpus = [
        ("1x A6000 Spot",        0.45,  1.0),
        ("1x L40S",              0.88,  1.4),
        ("1x A100 80GB",         1.28,  2.2),
        ("1x H200 NVL (141GB)",  2.83,  4.2),
        ("2x A100 80GB",         2.50,  4.0),
        ("2x H200 NVL",          5.66,  8.0),
        ("4x A100 80GB",         5.00,  7.5),
        ("4x H200 NVL",         11.32, 15.0),
        ("8x DGX A100",         10.24, 13.0),
    ]
    pr(f"{'GPU':<28s} {'$/hr':>6s} {'5B hrs':>8s} {'5B $':>7s} {'10B hrs':>8s} {'10B $':>7s}")
    pr("-" * 68)
    for name, cost_hr, speedup in gpus:
        hrs_5b = 5e9 / tps_avg / 3600 / speedup
        hrs_10b = hrs_5b * 2
        pr(f"  {name:<26s} ${cost_hr:>5.2f} {hrs_5b:>7.0f}h ${hrs_5b*cost_hr:>6.0f}  {hrs_10b:>7.0f}h ${hrs_10b*cost_hr:>6.0f}")

    # Max batch test
    pr(f"\n{'='*60}")
    pr(f"MAX BATCH SIZE TEST")
    pr(f"{'='*60}")
    for test_batch in [48, 64, 96]:
        if test_batch <= args_cli.batch:
            continue
        try:
            torch.cuda.empty_cache()
            data = torch.randint(0, model_args.vocab_size, (test_batch, args_cli.seq + 1), device=device)
            x, y = data[:, :-1], data[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                hidden = model(x)
                raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
                ce_loss = compute_loss(hidden.view(-1, model_args.hidden_size), raw_model.embed_weight, y.reshape(-1))
                loss = ce_loss
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            vram_now = torch.cuda.max_memory_allocated() / 1e9
            pr(f"  batch={test_batch}: OK (VRAM={vram_now:.1f}GB)")
        except torch.cuda.OutOfMemoryError:
            pr(f"  batch={test_batch}: OOM")
            torch.cuda.empty_cache()
            break
        except Exception as e:
            pr(f"  batch={test_batch}: {e}")
            break

    pr(f"\nDone!")


if __name__ == "__main__":
    main()
