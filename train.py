"""
Pre-train the upcycled Gemma3 MoE model on FineWeb-EDU.

V4 optimizations:
  - grouped_mm for MoE dispatch (PyTorch 2.6+)
  - Apple cut-cross-entropy (never materializes 262K logits)
  - TF32 + torch.compile(max-autotune-no-cudagraphs)
  - Selective checkpointing (MoE only)
  - 8-bit AdamW
"""
import sys, os, json, time, math, glob, argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

# V4: TF32 for stray fp32 ops
torch.set_float32_matmul_precision('high')
# V4: avoid recompilation with 256 experts
import torch._dynamo
torch._dynamo.config.cache_size_limit = 64

from gemma3_moe import load_model

# CCE: never materializes logits for 262K vocab
try:
    from cut_cross_entropy import linear_cross_entropy
    _HAS_CCE = True
except ImportError:
    _HAS_CCE = False

def pr(*a):
    sys.stdout.write(" ".join(str(x) for x in a) + "\n")
    sys.stdout.flush()

def chunked_cross_entropy(hidden, embed_weight, targets, n_chunks=8):
    """Fallback: compute CE in chunks to avoid materializing full logit tensor."""
    B_S, H = hidden.shape
    V = embed_weight.shape[0]
    chunk_size = (V + n_chunks - 1) // n_chunks
    loss = torch.zeros(1, device=hidden.device)
    for i in range(n_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, V)
        logits_chunk = hidden @ embed_weight[start:end].t()
        loss += F.cross_entropy(logits_chunk, targets - start, reduction='sum', ignore_index=-100 - start)
    return loss / B_S

# ─── Config ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--model-dir', default='models/gemma-3-moe-4b')
parser.add_argument('--data-path', default='data/fineweb-edu-sample/train.jsonl')
parser.add_argument('--tokenizer-dir', default='models/gemma-3-270m-bf16')
parser.add_argument('--save-dir', default='checkpoints')
parser.add_argument('--batch', type=int, default=16)
parser.add_argument('--grad-accum', type=int, default=2)
parser.add_argument('--seq', type=int, default=512)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--warmup-steps', type=int, default=100)
parser.add_argument('--max-steps', type=int, default=None)
parser.add_argument('--log-every', type=int, default=10)
parser.add_argument('--save-every', type=int, default=500)
parser.add_argument('--grad-clip', type=float, default=1.0)
parser.add_argument('--aux-weight', type=float, default=0.01)
parser.add_argument('--z-loss-weight', type=float, default=0.001)
parser.add_argument('--no-compile', action='store_true')
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(args.save_dir, exist_ok=True)

pr(f"Device: {DEVICE}")
if DEVICE == "cuda":
    pr(f"GPU: {torch.cuda.get_device_name()}")
    pr(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
pr(f"TF32: enabled")
pr(f"CCE: {_HAS_CCE}")
pr(f"Dynamo cache limit: {torch._dynamo.config.cache_size_limit}")

# ─── Load tokenizer ─────────────────────────────────────────────────
pr("Loading tokenizer...")
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)

# ─── Load model ──────────────────────────────────────────────────────
pr("Loading model...")
model, model_args = load_model(args.model_dir, device=DEVICE)

# Enable selective checkpointing (MoE layers only, not attention)
model.enable_selective_checkpointing()

model.train()

# Compile with max-autotune-no-cudagraphs (CUDA graphs conflict with dynamic MoE)
if not args.no_compile and DEVICE == "cuda":
    pr("Compiling model with torch.compile(max-autotune-no-cudagraphs)...")
    model = torch.compile(model, mode="max-autotune-no-cudagraphs")

total_p = sum(p.numel() for p in model.parameters())
pr(f"Model params: {total_p:,} ({total_p/1e9:.2f}B)")

# Resume from checkpoint if available
resume_step = 0
_resume_optimizer_path = None
ckpts = sorted(glob.glob(os.path.join(args.save_dir, "step_*")),
               key=lambda p: int(p.split("step_")[-1]))
if ckpts:
    resume_step = int(ckpts[-1].split("step_")[-1])
    ckpt_path = os.path.join(args.save_dir, f"step_{resume_step}", "model.pt")
    if os.path.exists(ckpt_path):
        raw = model._orig_mod if hasattr(model, '_orig_mod') else model
        raw.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
        pr(f"Loaded checkpoint from step {resume_step}")
        opt_path = os.path.join(args.save_dir, f"step_{resume_step}", "optimizer.pt")
        if os.path.exists(opt_path):
            _resume_optimizer_path = opt_path
        else:
            pr(f"WARNING: no optimizer state found, LR/momentum will reset")
    else:
        pr(f"WARNING: checkpoint {ckpt_path} not found, training from scratch")
        resume_step = 0

# ─── Prepare data ───────────────────────────────────────────────────
pr("Tokenizing data...")

def load_and_tokenize(path, seq_len):
    import numpy as np
    # Cache tokenized data to avoid re-tokenizing on restart
    cache_path = path + f".seq{seq_len}.pt"
    if os.path.exists(cache_path):
        pr(f"  Loading cached tokens from {cache_path}")
        data = torch.load(cache_path, weights_only=True)
        pr(f"  Loaded {data.shape[0]:,} sequences of {data.shape[1]} tokens")
        return data

    # Write tokens to binary file incrementally (avoids Python list OOM on large datasets)
    bin_path = path + ".tokens.bin"
    total_tokens = 0
    with open(path) as f, open(bin_path, "wb") as out:
        for i, line in enumerate(f):
            text = json.loads(line)["text"]
            tokens = tokenizer.encode(text, add_special_tokens=False)
            arr = np.array(tokens, dtype=np.int32)
            out.write(arr.tobytes())
            total_tokens += len(tokens)
            if (i + 1) % 100000 == 0:
                pr(f"  Tokenized {i+1} docs, {total_tokens:,} tokens")
    pr(f"  Total tokens: {total_tokens:,}")

    # Memory-map and convert to tensor in chunks to avoid RAM spike
    n_seqs = total_tokens // seq_len
    usable = n_seqs * seq_len
    data = torch.empty(n_seqs, seq_len, dtype=torch.int32)
    mm = np.memmap(bin_path, dtype=np.int32, mode='r', shape=(usable,))
    chunk = 100000  # sequences per chunk
    for s in range(0, n_seqs, chunk):
        e = min(s + chunk, n_seqs)
        data[s:e] = torch.from_numpy(mm[s*seq_len:e*seq_len].reshape(e-s, seq_len).copy())
    del mm
    os.remove(bin_path)
    pr(f"  Packed into {n_seqs:,} sequences of {seq_len} tokens")
    torch.save(data, cache_path)
    pr(f"  Saved token cache to {cache_path}")
    return data

data = load_and_tokenize(args.data_path, args.seq + 1)
n_seqs = data.shape[0]

# ─── Optimizer ───────────────────────────────────────────────────────
eff_batch = args.batch * args.grad_accum
max_steps = args.max_steps or (n_seqs // eff_batch)

def make_schedule(warmup, max_lr, total):
    def schedule(step):
        if step < warmup:
            return max_lr * step / warmup
        return max_lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))
    return schedule

lr_fn = make_schedule(args.warmup_steps, args.lr, max_steps)

try:
    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.01)
    pr("Using 8-bit AdamW (bitsandbytes)")
except ImportError:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    pr("Using regular AdamW")

# Restore optimizer state if resuming
if _resume_optimizer_path:
    optimizer.load_state_dict(torch.load(_resume_optimizer_path, map_location=DEVICE, weights_only=False))
    pr(f"Restored optimizer state from {_resume_optimizer_path}")

# ─── Training loop ───────────────────────────────────────────────────
tps_tok = eff_batch * args.seq
pr(f"\nStarting training:")
pr(f"  Sequences: {n_seqs:,}")
pr(f"  Micro batch: {args.batch}")
pr(f"  Grad accum: {args.grad_accum}")
pr(f"  Effective batch: {eff_batch}")
pr(f"  Seq length: {args.seq}")
pr(f"  Max steps: {max_steps}")
pr(f"  LR: {args.lr}")
pr(f"  Tokens/step: {tps_tok:,}")
pr(f"  Aux loss weight: {args.aux_weight}")
pr(f"  Grad clip: {args.grad_clip}")
pr(f"  Save every: {args.save_every} steps")
pr()

total_tokens = resume_step * tps_tok
start_time = time.time()
running_loss = 0
indices = torch.randperm(n_seqs)

if resume_step > 0:
    pr(f"  Resuming from step {resume_step}, skipping {total_tokens/1e6:.1f}M tokens")

for step in range(resume_step, max_steps):
    lr = lr_fn(step)
    for pg in optimizer.param_groups:
        pg["lr"] = lr

    optimizer.zero_grad(set_to_none=True)
    step_loss = 0.0
    step_aux = 0.0

    for micro in range(args.grad_accum):
        global_idx = step * args.grad_accum + micro
        batch_idx = (global_idx * args.batch) % n_seqs
        if batch_idx + args.batch > n_seqs:
            indices = torch.randperm(n_seqs)
            batch_idx = 0

        batch = data[indices[batch_idx:batch_idx + args.batch]].to(device=DEVICE, dtype=torch.long)
        x = batch[:, :-1]
        y = batch[:, 1:]

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = model(x)
            raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model

            # CCE: compute loss without materializing [B*S, 262K] logits
            if _HAS_CCE:
                ce_loss = linear_cross_entropy(
                    hidden.view(-1, hidden.size(-1)).to(torch.bfloat16),
                    raw_model.embed_weight.to(torch.bfloat16),
                    y.reshape(-1),
                )
            else:
                logits = F.linear(hidden, raw_model.embed_weight)
                ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1))

            aux, z_aux = raw_model.get_aux_loss()
            loss = (ce_loss + args.aux_weight * aux + args.z_loss_weight * z_aux) / args.grad_accum

        loss.backward()
        step_loss += ce_loss.item() / args.grad_accum
        if torch.is_tensor(aux):
            step_aux += aux.item() / args.grad_accum

    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    optimizer.step()

    total_tokens += tps_tok
    running_loss += step_loss

    if (step + 1) % args.log_every == 0:
        avg_loss = running_loss / args.log_every
        elapsed = time.time() - start_time
        tps = total_tokens / elapsed
        vram = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else 0
        pr(f"  Step {step+1:5d}/{max_steps}  loss={avg_loss:.4f}  aux={step_aux:.4f}  lr={lr:.2e}  "
           f"{tps:,.0f} tok/s  {total_tokens/1e6:.1f}M tokens  "
           f"VRAM={vram:.1f}GB  {elapsed/60:.1f} min")
        running_loss = 0

    if (step + 1) % args.save_every == 0:
        save_path = os.path.join(args.save_dir, f"step_{step+1}")
        os.makedirs(save_path, exist_ok=True)
        save_model = model._orig_mod if hasattr(model, '_orig_mod') else model
        torch.save(save_model.state_dict(), os.path.join(save_path, "model.pt"))
        torch.save(optimizer.state_dict(), os.path.join(save_path, "optimizer.pt"))
        pr(f"  -> Saved checkpoint to {save_path}")
        # Keep last 3 checkpoints
        all_ckpts = sorted(glob.glob(os.path.join(args.save_dir, "step_*")),
                           key=lambda p: int(p.split("step_")[-1]))
        for old in all_ckpts[:-3]:
            import shutil; shutil.rmtree(old, ignore_errors=True)

# Final save
elapsed = time.time() - start_time
pr(f"\nTraining complete!")
pr(f"  Total tokens: {total_tokens:,}")
pr(f"  Total time: {elapsed/60:.1f} min ({elapsed/3600:.1f} hrs)")
pr(f"  Avg throughput: {total_tokens/elapsed:,.0f} tok/s")

save_path = os.path.join(args.save_dir, "final")
os.makedirs(save_path, exist_ok=True)
save_model = model._orig_mod if hasattr(model, '_orig_mod') else model
torch.save(save_model.state_dict(), os.path.join(save_path, "model.pt"))
torch.save(optimizer.state_dict(), os.path.join(save_path, "optimizer.pt"))
pr(f"  Saved final model to {save_path}")
