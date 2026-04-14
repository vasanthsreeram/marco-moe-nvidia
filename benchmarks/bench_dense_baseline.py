"""
Benchmark training throughput on NVIDIA GPU.

Test 1: Dense Gemma 270M (actual model, real training steps)
Test 2: Raw matmul at MoE scale (simulates expert compute + memory bandwidth)

Gives real tokens/sec numbers to extrapolate training time.
"""

import torch
import time

DEVICE = "cuda"

def bench_dense():
    from transformers import AutoModelForCausalLM

    print("=" * 60)
    print("TEST 1: Dense Gemma 270M — real training steps")
    print("=" * 60)

    model_path = "models/gemma-3-270m-bf16"

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16
    ).to(DEVICE)
    model.train()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {num_params:,} ({num_params/1e6:.1f}M)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

    batch_size = 4
    seq_len = 512
    num_steps = 15

    times = []
    for step in range(num_steps):
        input_ids = torch.randint(0, 1000, (batch_size, seq_len), device=DEVICE)

        start = time.time()
        outputs = model(input_ids=input_ids, labels=input_ids)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        elapsed = time.time() - start

        tokens = batch_size * seq_len
        tps = tokens / elapsed
        print(f"  Step {step+1:2d}: loss={loss.item():.4f}  {elapsed:.3f}s  {tps:,.0f} tok/s")
        times.append((elapsed, tokens))

    warm = times[3:]
    total_time = sum(t for t, _ in warm)
    total_tok = sum(n for _, n in warm)
    avg_tps = total_tok / total_time

    print(f"\n  Avg throughput (post-warmup): {avg_tps:,.0f} tokens/sec")
    print(f"  Dense model params: {num_params/1e6:.0f}M")

    del model, optimizer
    torch.cuda.empty_cache()

    return avg_tps, num_params


def bench_moe_matmul():
    print("\n" + "=" * 60)
    print("TEST 2: MoE-scale matmul (simulates expert forward+backward)")
    print("=" * 60)

    HIDDEN = 640
    EXPERT_DIM = 512
    NUM_EXPERTS = 256
    N_ACTIVE = 4
    NUM_LAYERS = 18
    BATCH = 4
    SEQ = 512

    print(f"  Allocating {NUM_EXPERTS} experts x 3 projections x {NUM_LAYERS} layers...")
    expert_params = []
    for layer in range(NUM_LAYERS):
        gate_w = torch.randn(NUM_EXPERTS, EXPERT_DIM, HIDDEN, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
        up_w = torch.randn(NUM_EXPERTS, EXPERT_DIM, HIDDEN, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
        down_w = torch.randn(NUM_EXPERTS, HIDDEN, EXPERT_DIM, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
        router_w = torch.randn(NUM_EXPERTS, HIDDEN, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
        expert_params.extend([gate_w, up_w, down_w, router_w])

    total_expert_params = sum(p.numel() for p in expert_params)
    mem_gb = sum(p.numel() * 2 for p in expert_params) / 1e9  # bf16
    print(f"  Expert params: {total_expert_params:,} ({total_expert_params/1e9:.2f}B)")
    print(f"  Expert memory: {mem_gb:.1f} GB (weights only, bf16)")

    num_steps = 8
    times = []

    for step in range(num_steps):
        x = torch.randn(BATCH, SEQ, HIDDEN, device=DEVICE, dtype=torch.bfloat16)

        start = time.time()

        for layer in range(NUM_LAYERS):
            gate_w = expert_params[layer * 4]
            up_w = expert_params[layer * 4 + 1]
            down_w = expert_params[layer * 4 + 2]
            router_w = expert_params[layer * 4 + 3]

            x_flat = x.view(-1, HIDDEN)
            logits = x_flat @ router_w.t()
            weights, indices = torch.topk(logits, N_ACTIVE, dim=-1)
            weights = torch.softmax(weights, dim=-1)

            output = torch.zeros_like(x_flat)
            for k in range(N_ACTIVE):
                eidx = indices[:, k]
                w = weights[:, k:k+1]
                g = gate_w[eidx]
                u = up_w[eidx]
                d = down_w[eidx]
                hg = torch.bmm(g, x_flat.unsqueeze(-1)).squeeze(-1)
                hu = torch.bmm(u, x_flat.unsqueeze(-1)).squeeze(-1)
                h = torch.nn.functional.silu(hg) * hu
                o = torch.bmm(d, h.unsqueeze(-1)).squeeze(-1)
                output = output + w * o

            x = output.view(BATCH, SEQ, HIDDEN)

        loss = x.sum()
        loss.backward()

        for p in expert_params:
            if p.grad is not None:
                p.grad.zero_()

        torch.cuda.synchronize()
        elapsed = time.time() - start

        tokens = BATCH * SEQ
        tps = tokens / elapsed
        print(f"  Step {step+1}: {elapsed:.3f}s  {tps:,.0f} tok/s")
        times.append((elapsed, tokens))

    warm = times[2:]
    total_time = sum(t for t, _ in warm)
    total_tok = sum(n for _, n in warm)
    avg_tps = total_tok / total_time

    print(f"\n  Avg MoE throughput (post-warmup): {avg_tps:,.0f} tokens/sec")

    del expert_params
    torch.cuda.empty_cache()

    return avg_tps


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"PyTorch: {torch.__version__}")
    print()

    dense_tps, dense_params = bench_dense()

    try:
        moe_tps = bench_moe_matmul()
    except Exception as e:
        print(f"\n  MoE test failed: {e}")
        moe_tps = None

    print("\n" + "=" * 60)
    print("SUMMARY & EXTRAPOLATIONS")
    print("=" * 60)

    for label, tps in [("Dense 270M", dense_tps), ("MoE ~4.9B", moe_tps)]:
        if tps is None:
            continue
        print(f"\n  {label}: {tps:,.0f} tokens/sec")
        for tok_label, tok_count in [
            ("1M tokens", 1e6),
            ("10M tokens", 10e6),
            ("100M tokens", 100e6),
            ("1B tokens", 1e9),
            ("10B tokens", 10e9),
            ("100B tokens", 100e9),
        ]:
            secs = tok_count / tps
            if secs < 60: t_str = f"{secs:.0f} seconds"
            elif secs < 3600: t_str = f"{secs/60:.1f} minutes"
            elif secs < 86400: t_str = f"{secs/3600:.1f} hours"
            elif secs < 86400 * 365: t_str = f"{secs/86400:.1f} days"
            else: t_str = f"{secs/86400/365:.1f} years"
            print(f"    {tok_label:>15s}: {t_str}")
