#!/usr/bin/env python3
"""Quick inference test for the MoE model. Tests both raw completion and chat format."""

import sys
import torch
import torch.nn.functional as F
from gemma3_moe import load_model
from transformers import AutoTokenizer

MODEL_DIR = "models/gemma-3-moe-4b"
CHECKPOINT = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/step_14500/model.pt"
TOKENIZER_DIR = "models/gemma-3-270m-bf16"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def generate(model, tokenizer, prompt, max_tokens=200, temperature=0.7, top_k=50):
    """Simple autoregressive generation."""
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        for _ in range(max_tokens):
            hidden = model(input_ids)
            logits = F.linear(hidden[:, -1:, :], model.embed_weight)
            logits = logits[:, 0, :] / temperature

            # Top-k sampling
            if top_k > 0:
                vals, _ = torch.topk(logits, top_k)
                logits[logits < vals[:, -1:]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)

            input_ids = torch.cat([input_ids, next_token], dim=-1)

            # Stop on EOS
            if next_token.item() == tokenizer.eos_token_id:
                break

    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


print(f"Loading model from {CHECKPOINT}...")
model, model_args = load_model(MODEL_DIR, device="cpu")
state_dict = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
model.load_state_dict(state_dict, strict=True)
model = model.to(device=DEVICE, dtype=torch.bfloat16)
model.eval()

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
print(f"Model loaded. Device: {DEVICE}\n")
print("=" * 60)

# ─── Test 1: Raw text completion ───────────────────────────────
prompts = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"",
    "Once upon a time, in a land far away,",
    "The theory of relativity states that",
    "To make a good cup of coffee, you should",
]

print("TEST 1: Raw text completion")
print("=" * 60)
for p in prompts:
    print(f"\nPROMPT: {p}")
    result = generate(model, tokenizer, p, max_tokens=100, temperature=0.7)
    # Show only the generated part
    generated = result[len(p):]
    print(f"OUTPUT: {generated[:300]}")
    print("-" * 40)

# ─── Test 2: Chat format ───────────────────────────────────────
print("\n" + "=" * 60)
print("TEST 2: Chat format (Gemma)")
print("=" * 60)

chat_prompts = [
    "What is 25 * 37?",
    "Write a Python function that checks if a string is a palindrome.",
    "Explain what a neural network is in simple terms.",
    "What are the main differences between Python and JavaScript?",
]

for q in chat_prompts:
    chat = f"<start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>assistant\n"
    print(f"\nUSER: {q}")
    result = generate(model, tokenizer, chat, max_tokens=200, temperature=0.7)
    # Extract assistant response
    assistant_part = result.split("<start_of_turn>assistant\n")[-1]
    assistant_part = assistant_part.split("<end_of_turn>")[0]
    print(f"ASSISTANT: {assistant_part[:500]}")
    print("-" * 40)
