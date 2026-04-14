"""
Optimized training speed benchmark for the Gemma3 MoE model.
Applies research-backed optimizations:
  1. Pre-transposed expert weights (no runtime transpose)
  2. max-autotune compile with dynamic shapes
  3. Larger batch size (16)
  4. Load-balancing aux loss
  5. Gradient clipping
  6. No GradScaler for bf16
"""
import sys, os, time, math, argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from gemma3_moe import ModelArgs


def pr(*a):
    sys.stdout.write(" ".join(str(x) for x in a) + "\n")
    sys.stdout.flush()


# ─── Optimized MoE Block with pre-transposed weights ─────────────────
class MoEBlockV2(nn.Module):
    """Optimized MoE with pre-transposed weights and aux loss."""
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_experts = args.num_local_experts
        self.num_experts_per_tok = args.num_experts_per_tok
        self.hidden_size = args.hidden_size
        self.expert_dim = args.expert_intermediate_size

        self.gate = nn.Linear(args.hidden_size, self.num_experts, bias=False)
        # Pre-transposed: [E, H, ED] and [E, ED, H] for direct bmm
        self.gate_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.expert_dim))
        self.up_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.expert_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.expert_dim, self.hidden_size))
        nn.init.kaiming_uniform_(self.gate_proj, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.up_proj, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.down_proj, a=math.sqrt(5))

        self.aux_loss = 0.0

    def forward(self, x):
        B, S, H = x.shape
        T = B * S
        K = self.num_experts_per_tok
        x_flat = x.reshape(T, H)

        # Route
        logits = self.gate(x_flat)
        router_probs = F.softmax(logits, dim=-1)

        # Aux loss for load balancing
        expert_usage = router_probs.mean(dim=0)
        uniform = torch.ones_like(expert_usage) / self.num_experts
        self.aux_loss = self.num_experts * (expert_usage * uniform).sum()

        scores, idx = torch.topk(logits, K, dim=-1)
        scores = F.softmax(scores, dim=-1)

        x_rep = x_flat.unsqueeze(1).expand(T, K, H).reshape(T * K, H)
        expert_ids = idx.flatten()
        weights = scores.flatten().unsqueeze(-1)

        sort_idx = expert_ids.argsort(stable=True)
        x_sorted = x_rep[sort_idx]
        eid_sorted = expert_ids[sort_idx]
        unique_e, counts = eid_sorted.unique_consecutive(return_counts=True)
        n_act = unique_e.shape[0]
        max_c = counts.max().item()

        group_idx = torch.repeat_interleave(torch.arange(n_act, device=x.device), counts)
        cum = counts.cumsum(0)
        starts = torch.cat([torch.zeros(1, device=x.device, dtype=torch.long), cum[:-1]])
        pos = torch.arange(T * K, device=x.device) - starts[group_idx]
        flat_idx = group_idx * max_c + pos

        padded = torch.zeros(n_act * max_c, H, device=x.device, dtype=x.dtype)
        padded[flat_idx] = x_sorted
        padded = padded.view(n_act, max_c, H)

        # No transpose needed — weights are pre-transposed
        ag = self.gate_proj[unique_e]  # [n_act, H, ED]
        au = self.up_proj[unique_e]    # [n_act, H, ED]
        ad = self.down_proj[unique_e]  # [n_act, ED, H]

        g = torch.bmm(padded, ag)      # [n_act, max_c, ED]
        u = torch.bmm(padded, au)
        h = F.silu(g) * u
        out_p = torch.bmm(h, ad)       # [n_act, max_c, H]

        out_sorted = out_p.reshape(n_act * max_c, H)[flat_idx]
        out_unsorted = torch.empty_like(out_sorted)
        out_unsorted[sort_idx] = out_sorted
        output = (out_unsorted * weights).reshape(T, K, H).sum(dim=1)
        return output.view(B, S, H)


# ─── Reuse non-MoE components from gemma3_moe ────────────────────────
from gemma3_moe import RMSNorm, Attention


class TransformerBlockV2(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.block_sparse_moe = MoEBlockV2(args)
        self.input_layernorm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.pre_feedforward_layernorm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_feedforward_layernorm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def forward(self, x, mask=None):
        r = self.self_attn(self.input_layernorm(x), mask)
        h = x + self.post_attention_layernorm(r)
        r = self.block_sparse_moe(self.pre_feedforward_layernorm(h))
        return h + self.post_feedforward_layernorm(r)


class Gemma3MoEModelV2(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = nn.ModuleList([TransformerBlockV2(args, i) for i in range(args.num_hidden_layers)])
        self.norm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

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


class ModelV2(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model = Gemma3MoEModelV2(args)

    def forward(self, inputs):
        out = self.model(inputs)
        return F.linear(out, self.model.embed_tokens.weight)

    @property
    def layers(self):
        return self.model.layers

    def get_aux_loss(self):
        total = 0.0
        for layer in self.model.layers:
            total = total + layer.block_sparse_moe.aux_loss
        return total / len(self.model.layers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-8bit", action="store_true")
    parser.add_argument("--aux-weight", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    args_cli = parser.parse_args()

    device = "cuda"
    pr(f"Device: {device}")
    pr(f"GPU: {torch.cuda.get_device_name()}")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    pr(f"VRAM: {vram_gb:.1f} GB")

    model_args = ModelArgs(
        hidden_size=640, num_hidden_layers=18, intermediate_size=2048,
        num_attention_heads=4, head_dim=256, rms_norm_eps=1e-6,
        vocab_size=262144, num_key_value_heads=1,
        rope_theta=1_000_000.0, rope_local_base_freq=10_000.0,
        query_pre_attn_scalar=256, sliding_window=512,
        sliding_window_pattern=6, num_local_experts=256,
        num_experts_per_tok=4, expert_intermediate_size=512,
    )

    pr("\nCreating optimized model (pre-transposed weights, aux loss)...")
    model = ModelV2(model_args).to(torch.bfloat16).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    pr(f"Total params: {total_params:,} ({total_params/1e9:.2f}B)")

    # Gradient checkpointing
    for layer in model.model.layers:
        orig_fn = layer.forward
        def make_ckpt_forward(fn):
            def ckpt_forward(x, mask=None):
                return checkpoint(fn, x, mask, use_reentrant=False)
            return ckpt_forward
        layer.forward = make_ckpt_forward(orig_fn)

    model.train()

    if not args_cli.no_compile:
        pr("Compiling with torch.compile(mode='max-autotune', dynamic=True)...")
        model = torch.compile(model, mode="max-autotune", dynamic=True)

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

    pr(f"\nOptimized benchmark config:")
    pr(f"  Batch size: {args_cli.batch}")
    pr(f"  Seq length: {args_cli.seq}")
    pr(f"  Steps: {args_cli.steps} (+ {args_cli.warmup_steps} warmup)")
    pr(f"  Tokens/step: {tokens_per_step:,}")
    pr(f"  8-bit optimizer: {use_8bit}")
    pr(f"  Aux loss weight: {args_cli.aux_weight}")
    pr(f"  Gradient clip: {args_cli.grad_clip}")
    pr(f"  torch.compile: max-autotune, dynamic=True")
    pr()

    # Warmup
    pr("Warmup...")
    for i in range(args_cli.warmup_steps):
        data = torch.randint(0, model_args.vocab_size, (args_cli.batch, args_cli.seq + 1), device=device)
        x, y = data[:, :-1], data[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
            ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1))
            # Get aux loss from the underlying model
            raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
            aux = raw_model.get_aux_loss()
            loss = ce_loss + args_cli.aux_weight * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args_cli.grad_clip)
        optimizer.step()
        vram_used = torch.cuda.max_memory_allocated() / 1e9
        pr(f"  Warmup step {i+1}, ce={ce_loss.item():.4f}, aux={aux.item() if torch.is_tensor(aux) else aux:.4f}, VRAM={vram_used:.1f}GB")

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
            logits = model(x)
            ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1))
            raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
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
            pr(f"  Step {i+1:3d}/{args_cli.steps}  "
               f"ce={ce_loss.item():.4f}  aux={aux.item() if torch.is_tensor(aux) else aux:.4f}  "
               f"{avg_time*1000:.0f}ms/step  "
               f"{tps:,.0f} tok/s")

    # Results
    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    avg_step = sum(step_times) / len(step_times)
    med_step = sorted(step_times)[len(step_times) // 2]
    tps_avg = tokens_per_step / avg_step
    tps_med = tokens_per_step / med_step

    pr(f"\n{'='*60}")
    pr(f"OPTIMIZED RESULTS")
    pr(f"{'='*60}")
    pr(f"GPU: {torch.cuda.get_device_name()}")
    pr(f"Peak VRAM: {peak_vram:.1f} GB / {vram_gb:.1f} GB ({peak_vram/vram_gb*100:.0f}%)")
    pr(f"Avg step time: {avg_step*1000:.0f} ms")
    pr(f"Median step time: {med_step*1000:.0f} ms")
    pr(f"Throughput (avg): {tps_avg:,.0f} tok/s")
    pr(f"Throughput (med): {tps_med:,.0f} tok/s")
    pr(f"Batch size: {args_cli.batch}")
    pr(f"Seq length: {args_cli.seq}")

    pr(f"\n{'='*60}")
    pr(f"TRAINING TIME ESTIMATES")
    pr(f"{'='*60}")

    for total_tokens_b in [1, 5, 10, 20, 50]:
        total_tokens = total_tokens_b * 1e9
        hours = total_tokens / tps_avg / 3600
        pr(f"  {total_tokens_b:3d}B tokens: {hours:8.1f} hours ({hours/24:.1f} days)")

    # Cost estimates for different GPUs
    pr(f"\n{'='*60}")
    pr(f"COST ESTIMATES (5B tokens)")
    pr(f"{'='*60}")
    hours_5b = 5e9 / tps_avg / 3600
    gpus = [
        ("1x A6000 Spot", 0.45, 1.0),
        ("1x A6000", 0.57, 1.0),
        ("1x L40S", 0.88, 1.3),
        ("2x A6000", 1.14, 1.8),
        ("1x A100 80GB", 1.25, 2.5),
        ("4x A6000", 2.28, 3.5),
        ("2x A100 80GB", 2.50, 4.5),
        ("4x A100 80GB", 5.00, 8.0),
        ("8x DGX A100", 10.24, 14.0),
    ]
    for name, cost_hr, speedup in gpus:
        est_hours = hours_5b / speedup
        est_cost = est_hours * cost_hr
        pr(f"  {name:20s}: ~{est_hours:6.0f}hrs = ${est_cost:8.0f}")

    pr(f"\nDone!")


if __name__ == "__main__":
    main()
