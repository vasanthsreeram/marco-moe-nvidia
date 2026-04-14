#!/usr/bin/env python3
"""Compare base Gemma 270M vs our MoE model on loss/perplexity."""

import torch
import torch.nn.functional as F
import math
from transformers import AutoTokenizer, AutoModelForCausalLM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOKENIZER_DIR = "models/gemma-3-270m-bf16"

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)

# ─── Load some eval data ────────────────────────────────────────
# Use a slice of the cached tokenized FineWeb data
print("Loading eval data...")
data = torch.load("data/fineweb-edu-3.5B.jsonl.seq1025.pt", map_location="cpu")
# Take first 50 sequences as eval
eval_seqs = data[:50]  # [50, 1025]
print(f"  Eval: {eval_seqs.shape[0]} sequences, seq_len={eval_seqs.shape[1]}")

def eval_loss(model_fn, name):
    """Compute avg cross-entropy loss over eval sequences."""
    total_loss = 0
    total_tokens = 0

    with torch.no_grad():
        for i in range(eval_seqs.shape[0]):
            input_ids = eval_seqs[i:i+1, :].to(DEVICE)  # [1, seq_len]
            tokens_in = input_ids[:, :-1]   # [1, seq_len-1]
            targets = input_ids[:, 1:].long()  # [1, seq_len-1]

            logits = model_fn(tokens_in)     # [1, seq_len-1, vocab]
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction='sum'
            )
            total_loss += loss.item()
            total_tokens += targets.numel()

    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)
    print(f"  {name}: loss={avg_loss:.4f}  perplexity={ppl:.1f}")
    return avg_loss

# ─── 1. Base Gemma 270M ─────────────────────────────────────────
print("\n1. Loading base Gemma 270M...")
base_model = AutoModelForCausalLM.from_pretrained(
    TOKENIZER_DIR, torch_dtype=torch.bfloat16
).to(DEVICE)
base_model.eval()
params = sum(p.numel() for p in base_model.parameters())
print(f"  Params: {params:,} ({params/1e6:.0f}M)")

def base_forward(input_ids):
    out = base_model(input_ids)
    return out.logits

eval_loss(base_forward, "Gemma-270M (base)")
del base_model
torch.cuda.empty_cache()

# ─── 2. Our MoE model ───────────────────────────────────────────
print("\n2. Loading MoE 4.73B (step 14500)...")
from gemma3_moe import load_model
moe_model, _ = load_model("models/gemma-3-moe-4b", device="cpu")
sd = torch.load("checkpoints/step_14500/model.pt", map_location="cpu", weights_only=True)
moe_model.load_state_dict(sd, strict=True)
moe_model = moe_model.to(device=DEVICE, dtype=torch.bfloat16)
moe_model.eval()

def moe_forward(input_ids):
    hidden = moe_model(input_ids)
    return F.linear(hidden, moe_model.embed_weight)

eval_loss(moe_forward, "MoE-4.73B (step 14500)")

# ─── 3. Quick generation comparison ─────────────────────────────
print("\n3. Quick generation test...")
prompt = "The capital of France is"
ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)

with torch.no_grad():
    gen_ids = ids.clone()
    for _ in range(30):
        logits = moe_forward(gen_ids)
        next_t = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        gen_ids = torch.cat([gen_ids, next_t], dim=-1)
    moe_text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)

print(f"  MoE: {moe_text[:200]}")
