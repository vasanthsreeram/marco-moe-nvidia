"""
V3 optimized benchmark — scatter-gather MoE dispatch + chunked cross-entropy.

Key changes from v2:
  1. Scatter-gather dispatch: no padding, processes each expert's tokens with
     index_select -> mm -> scatter_add. Zero wasted compute.
  2. Chunked cross-entropy: computes loss in chunks over sequence to avoid
     materializing full [B*S, vocab] logits. Unlocks batch=16.
  3. All v2 optimizations retained (pre-transposed weights, aux loss, grad clip,
     8-bit AdamW, max-autotune compile)
"""
import sys, os, time, math, argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from gemma3_moe import ModelArgs, RMSNorm, Attention


def pr(*a):
    sys.stdout.write(" ".join(str(x) for x in a) + "\n")
    sys.stdout.flush()


class MoEBlockV3(nn.Module):
    """Scatter-gather MoE with grouped_mm (PyTorch 2.6+) or loop fallback."""
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_experts = args.num_local_experts
        self.num_experts_per_tok = args.num_experts_per_tok
        self.hidden_size = args.hidden_size
        self.expert_dim = args.expert_intermediate_size
        self.aux_loss = 0.0

        self.gate = nn.Linear(args.hidden_size, self.num_experts, bias=False)
        # Pre-transposed: gate/up [E, H, ED], down [E, ED, H]
        self.gate_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.expert_dim))
        self.up_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.expert_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.expert_dim, self.hidden_size))
        nn.init.kaiming_uniform_(self.gate_proj, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.up_proj, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.down_proj, a=math.sqrt(5))

        # Check if grouped_mm is available (PyTorch >= 2.6)
        self._has_grouped_mm = hasattr(F, 'grouped_mm')

    def _dispatch_grouped_mm(self, x_sorted, unique_e, counts):
        """Use torch.nn.functional.grouped_mm — native Triton grouped GEMM."""
        offs = counts.to(torch.int32)
        dtype = x_sorted.dtype

        # Select only the active expert weights, ensure same dtype
        ag = self.gate_proj[unique_e].to(dtype)  # [n_act, H, ED]
        au = self.up_proj[unique_e].to(dtype)    # [n_act, H, ED]
        ad = self.down_proj[unique_e].to(dtype)  # [n_act, ED, H]

        g = F.grouped_mm(x_sorted, ag, offs=offs)   # [T*K, ED]
        u = F.grouped_mm(x_sorted, au, offs=offs)   # [T*K, ED]
        h = F.silu(g) * u
        return F.grouped_mm(h, ad, offs=offs)        # [T*K, H]

    def _dispatch_loop(self, x_sorted, unique_e, offsets):
        """Fallback: per-expert matmul loop (no padding waste)."""
        out = torch.zeros_like(x_sorted)
        for i in range(len(unique_e)):
            eid = unique_e[i]
            start = offsets[i]
            end = offsets[i + 1]
            xi = x_sorted[start:end]
            g = xi @ self.gate_proj[eid]
            u = xi @ self.up_proj[eid]
            h = F.silu(g) * u
            out[start:end] = h @ self.down_proj[eid]
        return out

    def forward(self, x):
        B, S, H = x.shape
        T = B * S
        K = self.num_experts_per_tok
        x_flat = x.reshape(T, H)

        # Route
        logits = self.gate(x_flat)  # [T, E]

        # Aux loss
        router_probs = F.softmax(logits, dim=-1)
        expert_usage = router_probs.mean(dim=0)
        self.aux_loss = (expert_usage * self.num_experts).sum() / self.num_experts

        scores, idx = torch.topk(logits, K, dim=-1)
        scores = F.softmax(scores, dim=-1)

        expert_ids = idx.flatten()
        weights = scores.flatten()
        token_ids = torch.arange(T, device=x.device).unsqueeze(1).expand(T, K).flatten()

        # Sort by expert
        sort_idx = expert_ids.argsort(stable=True)
        expert_ids_sorted = expert_ids[sort_idx]
        token_ids_sorted = token_ids[sort_idx]
        weights_sorted = weights[sort_idx]

        # Gather sorted tokens
        x_sorted = x_flat[token_ids_sorted]

        # Find expert boundaries
        unique_e, counts = expert_ids_sorted.unique_consecutive(return_counts=True)

        # Dispatch
        if self._has_grouped_mm:
            out_sorted = self._dispatch_grouped_mm(x_sorted, unique_e, counts)
        else:
            offsets = torch.zeros(len(counts) + 1, device=x.device, dtype=torch.long)
            offsets[1:] = counts.cumsum(0)
            out_sorted = self._dispatch_loop(x_sorted, unique_e, offsets)

        # Weighted scatter-add back
        out_sorted = out_sorted * weights_sorted.unsqueeze(-1)
        output = torch.zeros(T, H, device=x.device, dtype=out_sorted.dtype)
        output.scatter_add_(0, token_ids_sorted.unsqueeze(-1).expand_as(out_sorted), out_sorted)

        return output.view(B, S, H)


def chunked_cross_entropy(hidden_states, weight, targets, chunk_size=1024):
    """Memory-efficient cross-entropy for large vocab.

    Computes logits and loss in chunks along the token dimension,
    never materializing the full [T, vocab] logits tensor.
    """
    T, H = hidden_states.shape
    total_loss = 0.0

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        chunk_h = hidden_states[start:end]          # [chunk, H]
        chunk_t = targets[start:end]                 # [chunk]
        chunk_logits = F.linear(chunk_h, weight)     # [chunk, vocab]
        chunk_loss = F.cross_entropy(chunk_logits, chunk_t, reduction='sum')
        total_loss = total_loss + chunk_loss

    return total_loss / T


class TransformerBlockV3(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.block_sparse_moe = MoEBlockV3(args)
        self.input_layernorm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.pre_feedforward_layernorm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_feedforward_layernorm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def forward(self, x, mask=None):
        r = self.self_attn(self.input_layernorm(x), mask)
        h = x + self.post_attention_layernorm(r)
        r = self.block_sparse_moe(self.pre_feedforward_layernorm(h))
        return h + self.post_feedforward_layernorm(r)


class Gemma3MoEModelV3(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = nn.ModuleList([TransformerBlockV3(args, i) for i in range(args.num_hidden_layers)])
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


class ModelV3(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model = Gemma3MoEModelV3(args)

    def forward(self, inputs):
        return self.model(inputs)

    def get_logits(self, hidden):
        return F.linear(hidden, self.model.embed_tokens.weight)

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
    parser.add_argument("--ce-chunk", type=int, default=1024)
    args_cli = parser.parse_args()

    device = "cuda"
    pr(f"Device: {device}")
    pr(f"GPU: {torch.cuda.get_device_name()}")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    pr(f"VRAM: {vram_gb:.1f} GB")

    model_args = ModelArgs()

    pr("\nCreating V3 model (scatter-gather dispatch, chunked CE)...")
    model = ModelV3(model_args).to(torch.bfloat16).to(device)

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

    # Don't compile — the per-expert loop has dynamic control flow
    # torch.compile with dynamic=True may still graph-break on the loop
    if not args_cli.no_compile:
        pr("Compiling model with torch.compile(dynamic=True)...")
        model = torch.compile(model, dynamic=True)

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

    pr(f"\nV3 benchmark config:")
    pr(f"  Batch size: {args_cli.batch}")
    pr(f"  Seq length: {args_cli.seq}")
    pr(f"  Steps: {args_cli.steps} (+ {args_cli.warmup_steps} warmup)")
    pr(f"  Tokens/step: {tokens_per_step:,}")
    pr(f"  CE chunk size: {args_cli.ce_chunk}")
    pr(f"  8-bit optimizer: {use_8bit}")
    pr(f"  Dispatch: scatter-gather (zero padding)")
    pr()

    # Warmup
    pr("Warmup...")
    for i in range(args_cli.warmup_steps):
        data = torch.randint(0, model_args.vocab_size, (args_cli.batch, args_cli.seq + 1), device=device)
        x, y = data[:, :-1], data[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = model(x)  # [B, S, H]
            raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
            ce_loss = chunked_cross_entropy(
                hidden.view(-1, model_args.hidden_size),
                raw_model.embed_weight,
                y.reshape(-1),
                chunk_size=args_cli.ce_chunk,
            )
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
            ce_loss = chunked_cross_entropy(
                hidden.view(-1, model_args.hidden_size),
                raw_model.embed_weight,
                y.reshape(-1),
                chunk_size=args_cli.ce_chunk,
            )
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
               f"ce={ce_loss.item():.4f}  "
               f"{avg_time*1000:.0f}ms/step  "
               f"{tps:,.0f} tok/s")

    # Results
    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    avg_step = sum(step_times) / len(step_times)
    med_step = sorted(step_times)[len(step_times) // 2]
    tps_avg = tokens_per_step / avg_step
    tps_med = tokens_per_step / med_step

    pr(f"\n{'='*60}")
    pr(f"V3 RESULTS (scatter-gather + chunked CE)")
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
    for total_tokens_b in [1, 5, 10, 20]:
        total_tokens = total_tokens_b * 1e9
        hours = total_tokens / tps_avg / 3600
        pr(f"  {total_tokens_b:3d}B tokens: {hours:8.1f} hours ({hours/24:.1f} days)")

    # H100 projections (H100 has ~3.3x bf16 FLOPS vs A6000)
    # A6000: 38.7 TFLOPS bf16, H100 SXM: 989 TFLOPS bf16 (with sparsity)
    # Realistic multiplier ~3-4x for memory-bound MoE workloads
    pr(f"\n{'='*60}")
    pr(f"GPU COMPARISON (projected from A6000 baseline)")
    pr(f"{'='*60}")
    gpus = [
        ("1x A6000 Spot",        0.45,  1.0),
        ("1x L40S",              0.88,  1.4),
        ("1x A100 80GB SXM",     1.28,  2.2),
        ("1x DGX A100 80GB",     1.28,  2.2),
        ("2x A100 80GB",         2.50,  4.0),
        ("1x H100 NVL",          3.11,  3.5),
        ("1x H200 NVL (141GB)",  2.83,  4.0),
        ("2x H200 NVL",          5.66,  7.5),
        ("2x H100 NVL NVLink",   5.16,  6.5),
        ("4x A100 80GB",         5.00,  7.5),
        ("4x H200 NVL",         11.32, 14.0),
        ("4x H100 NVL NVLink",  10.32, 12.0),
        ("8x DGX A100",         10.24, 13.0),
        ("8x H100 NVL",         24.88, 22.0),
    ]
    pr(f"{'GPU':<28s} {'$/hr':>6s} {'5B hrs':>8s} {'5B cost':>8s} {'10B cost':>9s}")
    pr("-" * 63)
    for name, cost_hr, speedup in gpus:
        hrs_5b = 5e9 / tps_avg / 3600 / speedup
        cost_5b = hrs_5b * cost_hr
        cost_10b = hrs_5b * 2 * cost_hr
        pr(f"  {name:<26s} ${cost_hr:>5.2f} {hrs_5b:>7.0f}h  ${cost_5b:>7.0f}  ${cost_10b:>8.0f}")

    # Max batch test
    pr(f"\n{'='*60}")
    pr(f"MAX BATCH SIZE TEST")
    pr(f"{'='*60}")
    for test_batch in [32, 48, 64]:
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
                ce_loss = chunked_cross_entropy(
                    hidden.view(-1, model_args.hidden_size),
                    raw_model.embed_weight,
                    y.reshape(-1),
                    chunk_size=args_cli.ce_chunk,
                )
                loss = ce_loss
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            vram_now = torch.cuda.max_memory_allocated() / 1e9
            pr(f"  batch={test_batch}: OK (peak VRAM={vram_now:.1f}GB)")
        except torch.cuda.OutOfMemoryError:
            pr(f"  batch={test_batch}: OOM")
            torch.cuda.empty_cache()
            break
        except Exception as e:
            pr(f"  batch={test_batch}: Error: {e}")
            break

    pr(f"\nDone!")


if __name__ == "__main__":
    main()
