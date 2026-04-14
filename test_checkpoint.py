"""
Fast inference test for a Gemma3 MoE checkpoint with KV cache.

Usage:
  python test_checkpoint.py --checkpoint checkpoints/step_6500/model.pt
  python test_checkpoint.py --checkpoint checkpoints/step_6500/model.pt --prompt "The meaning of life is"
"""
import sys, os, argparse, time, math

import torch
import torch.nn as nn
import torch.nn.functional as F


def pr(*a):
    sys.stdout.write(" ".join(str(x) for x in a) + "\n")
    sys.stdout.flush()


# ─── KV-cached inference wrappers ───────────────────────────────────

class CachedAttention:
    """Wraps an Attention module to use KV cache during generation."""
    def __init__(self, attn):
        self.attn = attn
        self.k_cache = None  # [B, n_kv_heads, cached_len, head_dim]
        self.v_cache = None

    def reset(self):
        self.k_cache = None
        self.v_cache = None

    def __call__(self, x, offset=0):
        """x: [B, L, H] where L=seq_len for prefill or L=1 for decode."""
        B, L, _ = x.shape
        attn = self.attn

        q = attn.q_proj(x).view(B, L, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(x).view(B, L, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(x).view(B, L, attn.n_kv_heads, attn.head_dim).transpose(1, 2)

        q, k = attn.q_norm(q), attn.k_norm(k)
        q = attn.rope(q, offset=offset)
        k = attn.rope(k, offset=offset)

        # Append to cache
        if self.k_cache is not None:
            k = torch.cat([self.k_cache, k], dim=2)
            v = torch.cat([self.v_cache, v], dim=2)
        self.k_cache = k
        self.v_cache = v

        # GQA expand
        if attn.n_kv_heads < attn.n_heads:
            rep = attn.n_heads // attn.n_kv_heads
            k_exp = k.repeat_interleave(rep, dim=1)
            v_exp = v.repeat_interleave(rep, dim=1)
        else:
            k_exp, v_exp = k, v

        # For decode (L=1), no mask needed — query attends to all cached keys causally
        # For prefill (L>1), need causal mask
        if L > 1:
            mask = torch.triu(
                torch.full((L, L), float("-inf"), device=x.device, dtype=x.dtype),
                diagonal=1,
            )
        else:
            mask = None

        out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, scale=attn.scale)
        out = out.transpose(1, 2).reshape(B, L, -1)
        return attn.o_proj(out)


def moe_forward_single_token(moe, x):
    """Fast MoE dispatch for a single token — no sorting, no bincount."""
    # x: [1, 1, H]
    H = moe.hidden_size
    x_flat = x.reshape(1, H)  # [1, H]

    logits = moe.gate(x_flat)  # [1, E]
    scores, idx = torch.topk(logits, moe.num_experts_per_tok, dim=-1)  # [1, K]
    scores = F.softmax(scores, dim=-1)  # [1, K]

    # Direct index — for 1 token with K=4 experts, just do 4 matmuls
    expert_ids = idx[0]  # [K]
    weights = scores[0]  # [K]

    out = torch.zeros(1, H, device=x.device, dtype=x.dtype)
    for j in range(moe.num_experts_per_tok):
        eid = expert_ids[j]
        g = x_flat @ moe.gate_proj[eid]  # [1, expert_dim]
        u = x_flat @ moe.up_proj[eid]    # [1, expert_dim]
        h = F.silu(g) * u
        out += weights[j] * (h @ moe.down_proj[eid])

    return out.view(1, 1, H)


def forward_cached(model, input_ids, cached_attns, offset=0):
    """Run model forward with KV cache. input_ids: [B, L] (L=full for prefill, L=1 for decode)."""
    m = model.model if hasattr(model, 'model') else model
    h = m.embed_tokens(input_ids)
    h = h * (m.args.hidden_size ** 0.5)
    single_token = (input_ids.shape[1] == 1)

    for i, layer in enumerate(m.layers):
        # Attention with cache
        r = cached_attns[i](layer.input_layernorm(h), offset=offset)
        h = h + layer.post_attention_layernorm(r)
        # MoE — use fast path for single token decode
        normed = layer.pre_feedforward_layernorm(h)
        if single_token:
            r = moe_forward_single_token(layer.block_sparse_moe, normed)
        else:
            r = layer.block_sparse_moe(normed)
        h = h + layer.post_feedforward_layernorm(r)

    return m.norm(h)


@torch.no_grad()
def generate(model, tokenizer, prompt_text, cached_attns, max_new_tokens=200,
             temperature=0.8, top_k=50, top_p=0.9, device="cpu"):
    input_ids = tokenizer.encode(prompt_text, add_special_tokens=True, return_tensors="pt")
    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.tensor([input_ids], dtype=torch.long)
    input_ids = input_ids.to(device)

    # Reset KV caches
    for ca in cached_attns:
        ca.reset()

    raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
    embed_w = raw_model.embed_weight

    # Prefill: process all input tokens at once
    start = time.time()
    hidden = forward_cached(model, input_ids, cached_attns, offset=0)
    prefill_time = time.time() - start
    prefill_len = input_ids.shape[1]

    # Get first token
    last_hidden = hidden[:, -1:, :]
    logits = F.linear(last_hidden.squeeze(1), embed_w)
    next_token = _sample(logits, temperature, top_k, top_p)
    generated_tokens = [next_token.item()]

    # Decode: one token at a time with KV cache
    decode_start = time.time()
    for i in range(max_new_tokens - 1):
        token_input = next_token.unsqueeze(0)  # [1, 1]
        offset = prefill_len + i
        hidden = forward_cached(model, token_input, cached_attns, offset=offset)
        logits = F.linear(hidden.squeeze(1), embed_w)
        next_token = _sample(logits, temperature, top_k, top_p)
        generated_tokens.append(next_token.item())
        if next_token.item() == tokenizer.eos_token_id:
            break

    decode_time = time.time() - decode_start
    n_decoded = len(generated_tokens)
    tok_per_sec = n_decoded / decode_time if decode_time > 0 else 0
    prefill_tps = prefill_len / prefill_time if prefill_time > 0 else 0

    all_ids = torch.cat([input_ids[0], torch.tensor(generated_tokens, device=input_ids.device)])
    output_text = tokenizer.decode(all_ids, skip_special_tokens=True)
    return output_text, n_decoded, tok_per_sec, prefill_tps


def _sample(logits, temperature, top_k, top_p):
    if temperature > 0:
        logits = logits / temperature
    if top_k > 0:
        topk_vals, _ = torch.topk(logits, top_k, dim=-1)
        logits[logits < topk_vals[:, -1:]] = float('-inf')
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits[sorted_mask] = float('-inf')
        logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).squeeze(-1)


# ─── Main ───────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required=True, help='Path to model.pt checkpoint')
parser.add_argument('--model-dir', default='models/gemma-3-moe-4b', help='Model config directory')
parser.add_argument('--tokenizer-dir', default='models/gemma-3-270m-bf16')
parser.add_argument('--prompt', default=None, help='Custom prompt')
parser.add_argument('--max-tokens', type=int, default=200)
parser.add_argument('--temperature', type=float, default=0.8)
parser.add_argument('--top-k', type=int, default=50)
parser.add_argument('--top-p', type=float, default=0.9)
args = parser.parse_args()

if torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE = torch.bfloat16
elif torch.backends.mps.is_available():
    DEVICE = "mps"
    DTYPE = torch.float16  # MPS is faster with fp16 than bf16
else:
    DEVICE = "cpu"
    DTYPE = torch.float32

DEFAULT_PROMPTS = [
    "The theory of relativity states that",
    "In Python, you can sort a list by",
    "The largest ocean on Earth is",
    "Machine learning is a field of",
    "Once upon a time, in a small village",
    "To solve a quadratic equation, you can",
    "The process of photosynthesis involves",
    "A neural network consists of",
]

# ─── Load ────────────────────────────────────────────────────────────
pr("Loading tokenizer...")
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)

pr("Loading model...")
from gemma3_moe import load_model
model, model_args = load_model(args.model_dir, device="cpu")

pr(f"Loading checkpoint: {args.checkpoint}")
state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
info = model.load_state_dict(state_dict, strict=True)
pr(f"  Loaded OK (missing={len(info.missing_keys)}, unexpected={len(info.unexpected_keys)})")

model = model.to(device=DEVICE, dtype=DTYPE)
model.eval()

total_p = sum(p.numel() for p in model.parameters())
active_per_tok = total_p - sum(
    p.numel() for layer in model.model.layers
    for name, p in layer.block_sparse_moe.named_parameters()
    if name in ("gate_proj", "up_proj", "down_proj")
) + sum(
    # Add back active expert params (4 experts worth)
    p.numel() // model_args.num_local_experts * model_args.num_experts_per_tok
    for layer in model.model.layers
    for name, p in layer.block_sparse_moe.named_parameters()
    if name in ("gate_proj", "up_proj", "down_proj")
)
pr(f"Model: {total_p:,} total params ({total_p/1e9:.2f}B), ~{active_per_tok:,} active/token ({active_per_tok/1e6:.0f}M)")
pr(f"Device: {DEVICE}, dtype: {DTYPE}")

# Create cached attention wrappers
cached_attns = [CachedAttention(layer.self_attn) for layer in model.model.layers]

# ─── Run ─────────────────────────────────────────────────────────────
prompts = [args.prompt] if args.prompt else DEFAULT_PROMPTS

pr(f"\n{'='*60}")
pr(f"Generating with temp={args.temperature}, top_k={args.top_k}, top_p={args.top_p}")
pr(f"{'='*60}\n")

for i, prompt in enumerate(prompts):
    pr(f"--- Prompt {i+1}/{len(prompts)} ---")
    pr(f"INPUT: {prompt}")
    pr()

    output, n_tokens, tps, prefill_tps = generate(
        model, tokenizer, prompt, cached_attns,
        args.max_tokens, args.temperature, args.top_k, args.top_p,
        device=DEVICE
    )

    pr(f"OUTPUT: {output}")
    pr(f"\n[{n_tokens} tokens, decode: {tps:.1f} tok/s, prefill: {prefill_tps:.0f} tok/s]")
    pr()

pr("Done!")
