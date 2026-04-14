"""
SFT (Supervised Fine-Tuning) for the Gemma3 MoE model on distillation data.

Trains on chat-formatted JSONL from generate_distill_data.py.
Supports: CCE, torch.compile, selective checkpointing, 8-bit AdamW.

Usage:
  python sft.py --model-dir checkpoints/final \
                --data-path data/distill/all.jsonl \
                --save-dir checkpoints-sft \
                --batch 4 --grad-accum 8 --lr 2e-5 --epochs 3
"""
import sys, os, json, time, math, glob, argparse, random

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_float32_matmul_precision('high')
import torch._dynamo
torch._dynamo.config.cache_size_limit = 64

from gemma3_moe import load_model

try:
    from cut_cross_entropy import linear_cross_entropy
    _HAS_CCE = True
except ImportError:
    _HAS_CCE = False

def pr(*a):
    sys.stdout.write(" ".join(str(x) for x in a) + "\n")
    sys.stdout.flush()

# ─── Chat template ──────────────────────────────────────────────────
# Gemma chat format: <start_of_turn>role\ncontent<end_of_turn>
TURN_START = "<start_of_turn>"
TURN_END = "<end_of_turn>"

def format_chat(messages, tokenizer):
    """Convert messages list to token IDs with loss masking.

    Returns (input_ids, label_ids) where label_ids = -100 for system/user tokens
    (we only compute loss on assistant responses).
    """
    all_ids = []
    all_labels = []

    # BOS token
    bos_id = tokenizer.bos_token_id
    if bos_id is not None:
        all_ids.append(bos_id)
        all_labels.append(-100)

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        # Format: <start_of_turn>role\ncontent<end_of_turn>\n
        turn_text = f"{TURN_START}{role}\n{content}{TURN_END}\n"
        turn_ids = tokenizer.encode(turn_text, add_special_tokens=False)

        if role == "assistant":
            # Compute loss on assistant tokens (but mask the turn prefix)
            prefix_text = f"{TURN_START}{role}\n"
            prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
            n_prefix = len(prefix_ids)

            labels = [-100] * n_prefix + turn_ids[n_prefix:]
        else:
            # Mask system/user tokens
            labels = [-100] * len(turn_ids)

        all_ids.extend(turn_ids)
        all_labels.extend(labels)

    return all_ids, all_labels


def load_sft_data(path, tokenizer, max_seq_len):
    """Load and tokenize SFT data from JSONL."""
    samples = []
    skipped = 0

    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            messages = rec["messages"]

            input_ids, labels = format_chat(messages, tokenizer)

            # Truncate to max_seq_len
            if len(input_ids) > max_seq_len:
                input_ids = input_ids[:max_seq_len]
                labels = labels[:max_seq_len]

            # Skip samples with no assistant tokens to learn from
            n_target = sum(1 for l in labels if l != -100)
            if n_target < 10:
                skipped += 1
                continue

            samples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "category": rec.get("category", "unknown"),
            })

    if skipped:
        pr(f"  Skipped {skipped} samples with <10 target tokens")
    return samples


def collate_sft(batch, pad_id=0):
    """Pad a batch of variable-length samples."""
    max_len = max(s["input_ids"].size(0) for s in batch)

    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)

    for i, s in enumerate(batch):
        L = s["input_ids"].size(0)
        input_ids[i, :L] = s["input_ids"]
        labels[i, :L] = s["labels"]

    return input_ids, labels


# ─── Config ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--model-dir', required=True, help='Original model directory with config.json')
parser.add_argument('--checkpoint', default=None, help='Path to pretrained checkpoint model.pt (overrides model-dir weights)')
parser.add_argument('--data-path', required=True, help='Distillation data JSONL')
parser.add_argument('--tokenizer-dir', default='models/gemma-3-270m-bf16')
parser.add_argument('--save-dir', default='checkpoints-sft')
parser.add_argument('--batch', type=int, default=4)
parser.add_argument('--grad-accum', type=int, default=8)
parser.add_argument('--seq', type=int, default=2048, help='Max sequence length for SFT')
parser.add_argument('--lr', type=float, default=2e-5)
parser.add_argument('--warmup-steps', type=int, default=50)
parser.add_argument('--epochs', type=int, default=3)
parser.add_argument('--log-every', type=int, default=5)
parser.add_argument('--save-every', type=int, default=200)
parser.add_argument('--grad-clip', type=float, default=1.0)
parser.add_argument('--aux-weight', type=float, default=0.01)
parser.add_argument('--no-compile', action='store_true')
parser.add_argument('--eval-split', type=float, default=0.05, help='Fraction of data for eval')
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(args.save_dir, exist_ok=True)

pr(f"Device: {DEVICE}")
if DEVICE == "cuda":
    pr(f"GPU: {torch.cuda.get_device_name()}")
    pr(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
pr(f"CCE: {_HAS_CCE}")

# ─── Load tokenizer ─────────────────────────────────────────────────
pr("Loading tokenizer...")
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
pad_id = tokenizer.pad_token_id or 0

# ─── Load model ──────────────────────────────────────────────────────
pr("Loading model...")

# Load model architecture from model-dir (needs config.json)
model, model_args = load_model(args.model_dir, device="cpu")

# Optionally load pretrained checkpoint weights
if args.checkpoint:
    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    pr(f"  Loaded pretrained weights from {args.checkpoint}")

model = model.to(device=DEVICE, dtype=torch.bfloat16)

model.enable_selective_checkpointing()
model.train()

if not args.no_compile and DEVICE == "cuda":
    pr("Compiling model...")
    model = torch.compile(model, mode="max-autotune-no-cudagraphs")

total_p = sum(p.numel() for p in model.parameters())
pr(f"Model params: {total_p:,} ({total_p/1e9:.2f}B)")

# ─── Load data ───────────────────────────────────────────────────────
pr("Loading SFT data...")
all_samples = load_sft_data(args.data_path, tokenizer, args.seq)
pr(f"  Total samples: {len(all_samples)}")

# Show category distribution
cats = {}
for s in all_samples:
    cats[s["category"]] = cats.get(s["category"], 0) + 1
for cat, count in sorted(cats.items()):
    pr(f"    {cat}: {count}")

# Train/eval split
random.shuffle(all_samples)
n_eval = max(1, int(len(all_samples) * args.eval_split))
eval_samples = all_samples[:n_eval]
train_samples = all_samples[n_eval:]
pr(f"  Train: {len(train_samples)}, Eval: {len(eval_samples)}")

# Avg target tokens per sample
avg_targets = sum(
    sum(1 for l in s["labels"].tolist() if l != -100) for s in train_samples
) / len(train_samples)
pr(f"  Avg target tokens/sample: {avg_targets:.0f}")

# ─── Optimizer ───────────────────────────────────────────────────────
eff_batch = args.batch * args.grad_accum
steps_per_epoch = len(train_samples) // eff_batch
max_steps = steps_per_epoch * args.epochs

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
    pr("Using 8-bit AdamW")
except ImportError:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    pr("Using regular AdamW")

# ─── Eval function ──────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, eval_samples, max_eval=200):
    model.eval()
    raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
    total_loss = 0
    n_batches = 0

    indices = list(range(min(len(eval_samples), max_eval)))
    for i in range(0, len(indices), args.batch):
        batch_idx = indices[i:i + args.batch]
        batch = [eval_samples[j] for j in batch_idx]
        input_ids, labels = collate_sft(batch, pad_id)
        input_ids = input_ids.to(DEVICE)
        labels = labels.to(DEVICE)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = model(input_ids)
            if _HAS_CCE:
                loss = linear_cross_entropy(
                    hidden.view(-1, hidden.size(-1)).to(torch.bfloat16),
                    raw_model.embed_weight.to(torch.bfloat16),
                    labels.reshape(-1),
                )
            else:
                logits = F.linear(hidden, raw_model.embed_weight)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)

        total_loss += loss.item()
        n_batches += 1

    model.train()
    return total_loss / max(n_batches, 1)


# ─── Training loop ──────────────────────────────────────────────────
pr(f"\nStarting SFT:")
pr(f"  Train samples: {len(train_samples)}")
pr(f"  Micro batch: {args.batch}")
pr(f"  Grad accum: {args.grad_accum}")
pr(f"  Effective batch: {eff_batch}")
pr(f"  Max seq len: {args.seq}")
pr(f"  Steps/epoch: {steps_per_epoch}")
pr(f"  Total steps: {max_steps}")
pr(f"  Epochs: {args.epochs}")
pr(f"  LR: {args.lr}")
pr(f"  Warmup: {args.warmup_steps}")
pr(f"  Aux weight: {args.aux_weight}")
pr()

# Initial eval
eval_loss = evaluate(model, eval_samples)
pr(f"  Initial eval loss: {eval_loss:.4f}")
pr()

start_time = time.time()
running_loss = 0
global_step = 0

for epoch in range(args.epochs):
    pr(f"=== Epoch {epoch+1}/{args.epochs} ===")
    random.shuffle(train_samples)

    for step_in_epoch in range(steps_per_epoch):
        lr = lr_fn(global_step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_aux = 0.0

        for micro in range(args.grad_accum):
            idx = (step_in_epoch * args.grad_accum + micro) * args.batch
            batch = train_samples[idx:idx + args.batch]
            if len(batch) < args.batch:
                break

            input_ids, labels = collate_sft(batch, pad_id)
            input_ids = input_ids.to(DEVICE)
            labels = labels.to(DEVICE)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                hidden = model(input_ids)
                raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model

                if _HAS_CCE:
                    ce_loss = linear_cross_entropy(
                        hidden.view(-1, hidden.size(-1)).to(torch.bfloat16),
                        raw_model.embed_weight.to(torch.bfloat16),
                        labels.reshape(-1),
                    )
                else:
                    logits = F.linear(hidden, raw_model.embed_weight)
                    ce_loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
                    )

                aux, z_aux = raw_model.get_aux_loss()
                loss = (ce_loss + args.aux_weight * aux + 0.001 * z_aux) / args.grad_accum

            loss.backward()
            step_loss += ce_loss.item() / args.grad_accum
            if torch.is_tensor(aux):
                step_aux += aux.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        global_step += 1
        running_loss += step_loss

        if global_step % args.log_every == 0:
            avg_loss = running_loss / args.log_every
            elapsed = time.time() - start_time
            vram = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else 0
            pr(f"  Step {global_step:4d}/{max_steps}  epoch={epoch+1}  "
               f"loss={avg_loss:.4f}  aux={step_aux:.4f}  lr={lr:.2e}  "
               f"VRAM={vram:.1f}GB  {elapsed/60:.1f}min")
            running_loss = 0

        if global_step % args.save_every == 0:
            # Eval
            eval_loss = evaluate(model, eval_samples)
            pr(f"  >> Eval loss: {eval_loss:.4f}")

            # Save
            save_path = os.path.join(args.save_dir, f"step_{global_step}")
            os.makedirs(save_path, exist_ok=True)
            save_model = model._orig_mod if hasattr(model, '_orig_mod') else model
            torch.save(save_model.state_dict(), os.path.join(save_path, "model.pt"))
            pr(f"  >> Saved to {save_path}")

            # Keep only last 2 checkpoints
            all_ckpts = sorted(glob.glob(os.path.join(args.save_dir, "step_*")))
            for old in all_ckpts[:-2]:
                import shutil; shutil.rmtree(old, ignore_errors=True)

# Final eval + save
eval_loss = evaluate(model, eval_samples)
pr(f"\nFinal eval loss: {eval_loss:.4f}")

elapsed = time.time() - start_time
pr(f"SFT complete!")
pr(f"  Total time: {elapsed/60:.1f} min")
pr(f"  Steps: {global_step}")

save_path = os.path.join(args.save_dir, "final")
os.makedirs(save_path, exist_ok=True)
save_model = model._orig_mod if hasattr(model, '_orig_mod') else model
torch.save(save_model.state_dict(), os.path.join(save_path, "model.pt"))
pr(f"  Saved final model to {save_path}")
