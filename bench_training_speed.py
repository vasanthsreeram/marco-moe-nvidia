"""
Quick training speed benchmark for the Gemma3 MoE model.
Creates model with random weights + random data to measure throughput.
No downloads needed — pure speed test.

Usage: python bench_training_speed.py [--steps 20] [--batch 4] [--seq 512]
"""
import sys, os, time, math, argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from gemma3_moe import Model, ModelArgs


def pr(*a):
    sys.stdout.write(" ".join(str(x) for x in a) + "\n")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-8bit", action="store_true",
                        help="Use regular AdamW instead of 8-bit")
    args_cli = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pr(f"Device: {device}")
    if device == "cuda":
        pr(f"GPU: {torch.cuda.get_device_name()}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        pr(f"VRAM: {vram_gb:.1f} GB")

    # Model config — same as the upcycled model
    model_args = ModelArgs(
        hidden_size=640,
        num_hidden_layers=18,
        intermediate_size=2048,
        num_attention_heads=4,
        head_dim=256,
        rms_norm_eps=1e-6,
        vocab_size=262144,
        num_key_value_heads=1,
        rope_theta=1_000_000.0,
        rope_local_base_freq=10_000.0,
        query_pre_attn_scalar=256,
        sliding_window=512,
        sliding_window_pattern=6,
        num_local_experts=256,
        num_experts_per_tok=4,
        expert_intermediate_size=512,
    )

    pr("\nCreating model with random weights...")
    model = Model(model_args).to(torch.bfloat16).to(device)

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

    # Compile
    if not args_cli.no_compile and device == "cuda":
        pr("Compiling model with torch.compile...")
        model = torch.compile(model)

    # Optimizer — try 8-bit first to save VRAM
    use_8bit = not args_cli.no_8bit
    if use_8bit:
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=3e-4, weight_decay=0.01)
            pr("Using 8-bit AdamW (bitsandbytes)")
        except ImportError:
            pr("bitsandbytes not available, falling back to regular AdamW")
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
            use_8bit = False
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        pr("Using regular AdamW")

    # bf16 doesn't need GradScaler (same exponent range as fp32)
    # Just use autocast + direct backward

    # Random data
    pr(f"\nBenchmark config:")
    pr(f"  Batch size: {args_cli.batch}")
    pr(f"  Seq length: {args_cli.seq}")
    pr(f"  Steps: {args_cli.steps} (+ {args_cli.warmup_steps} warmup)")
    pr(f"  Tokens/step: {args_cli.batch * args_cli.seq:,}")
    pr(f"  8-bit optimizer: {use_8bit}")
    pr(f"  torch.compile: {not args_cli.no_compile}")
    pr()

    tokens_per_step = args_cli.batch * args_cli.seq

    # Warmup
    pr("Warmup...")
    for i in range(args_cli.warmup_steps):
        data = torch.randint(0, model_args.vocab_size, (args_cli.batch, args_cli.seq + 1), device=device)
        x, y = data[:, :-1], data[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        optimizer.step()
        if device == "cuda":
            vram_used = torch.cuda.max_memory_allocated() / 1e9
            pr(f"  Warmup step {i+1}, loss={loss.item():.4f}, peak VRAM={vram_used:.1f}GB")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    # Benchmark
    pr("\nBenchmarking...")
    step_times = []
    losses = []

    for i in range(args_cli.steps):
        data = torch.randint(0, model_args.vocab_size, (args_cli.batch, args_cli.seq + 1), device=device)
        x, y = data[:, :-1], data[:, 1:]

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        optimizer.step()

        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        step_times.append(t1 - t0)
        losses.append(loss.item())

        if (i + 1) % 5 == 0:
            avg_time = sum(step_times[-5:]) / len(step_times[-5:])
            tps = tokens_per_step / avg_time
            pr(f"  Step {i+1:3d}/{args_cli.steps}  "
               f"loss={loss.item():.4f}  "
               f"{avg_time*1000:.0f}ms/step  "
               f"{tps:,.0f} tok/s")

    # Results
    if device == "cuda":
        peak_vram = torch.cuda.max_memory_allocated() / 1e9

    avg_step = sum(step_times) / len(step_times)
    med_step = sorted(step_times)[len(step_times) // 2]
    tps_avg = tokens_per_step / avg_step
    tps_med = tokens_per_step / med_step

    pr(f"\n{'='*60}")
    pr(f"RESULTS")
    pr(f"{'='*60}")
    pr(f"GPU: {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'}")
    if device == "cuda":
        pr(f"Peak VRAM: {peak_vram:.1f} GB / {vram_gb:.1f} GB ({peak_vram/vram_gb*100:.0f}%)")
    pr(f"Avg step time: {avg_step*1000:.0f} ms")
    pr(f"Median step time: {med_step*1000:.0f} ms")
    pr(f"Throughput (avg): {tps_avg:,.0f} tok/s")
    pr(f"Throughput (med): {tps_med:,.0f} tok/s")
    pr(f"Batch size: {args_cli.batch}")
    pr(f"Seq length: {args_cli.seq}")

    # Extrapolate training time
    pr(f"\n{'='*60}")
    pr(f"TRAINING TIME ESTIMATES")
    pr(f"{'='*60}")

    # Common training token counts
    for total_tokens_b in [1, 5, 10, 20, 50]:
        total_tokens = total_tokens_b * 1e9
        hours = total_tokens / tps_avg / 3600
        pr(f"  {total_tokens_b:3d}B tokens: {hours:8.1f} hours ({hours/24:.1f} days)")

    # Try different batch sizes for recommendations
    pr(f"\n{'='*60}")
    pr(f"MAX BATCH SIZE TEST")
    pr(f"{'='*60}")

    # Test if we can go bigger
    if device == "cuda":
        for test_batch in [8, 16, 32]:
            if test_batch <= args_cli.batch:
                continue
            try:
                torch.cuda.empty_cache()
                data = torch.randint(0, model_args.vocab_size, (test_batch, args_cli.seq + 1), device=device)
                x, y = data[:, :-1], data[:, 1:]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1))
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
