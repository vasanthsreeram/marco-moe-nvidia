#!/usr/bin/env python3
"""Download and prepare SFT datasets: Claude Opus 4.6 reasoning + tool calling.

Outputs a single JSONL file with format:
  {"messages": [{"role": "system/user/assistant", "content": "..."}], "category": "..."}
"""

import json
import os
import random
from datasets import load_dataset

OUT_DIR = "data/sft"
os.makedirs(OUT_DIR, exist_ok=True)

all_samples = []


def add_sample(messages, category):
    """Add a sample if it has at least one user and one assistant message."""
    roles = [m["role"] for m in messages]
    if "user" in roles and "assistant" in roles:
        messages = [m for m in messages if m["content"] and m["content"].strip()]
        if any(m["role"] == "user" for m in messages) and any(m["role"] == "assistant" for m in messages):
            all_samples.append({"messages": messages, "category": category})


# ─── 1. Roman1111111/claude-opus-4.6-10000x (9.6K reasoning) ───────
print("1. Downloading Roman1111111/claude-opus-4.6-10000x...")
try:
    ds = load_dataset("Roman1111111/claude-opus-4.6-10000x", split="train")
    count = 0
    for row in ds:
        messages = row.get("messages", [])
        if not messages:
            continue
        # Already in {"role": ..., "content": ...} format
        cleaned = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            if role in ("system", "user", "assistant") and content:
                cleaned.append({"role": role, "content": content})
        add_sample(cleaned, "reasoning")
        count += 1
    print(f"  claude-opus-4.6-10000x: {count} processed, {len(all_samples)} kept")
except Exception as e:
    print(f"  claude-opus-4.6-10000x failed: {e}")


# ─── 2. LEGENDQ/Claude-Opus-4.6-Reasoning-Dataset (2.3K) ──────────
print("2. Downloading LEGENDQ/Claude-Opus-4.6-Reasoning-Dataset...")
legendq_start = len(all_samples)
try:
    ds = load_dataset("LEGENDQ/Claude-Opus-4.6-Reasoning-Dataset", split="train")
    count = 0
    for row in ds:
        problem = row.get("problem", "")
        thinking = row.get("thinking", "")
        solution = row.get("solution", "")
        if not problem or not solution:
            continue

        # Format as chat: user asks, assistant thinks + answers
        assistant_content = ""
        if thinking:
            assistant_content += f"<think>\n{thinking}\n</think>\n\n"
        assistant_content += solution

        messages = [
            {"role": "user", "content": problem},
            {"role": "assistant", "content": assistant_content},
        ]
        add_sample(messages, "reasoning")
        count += 1
    print(f"  LEGENDQ: {count} processed, {len(all_samples) - legendq_start} kept")
except Exception as e:
    print(f"  LEGENDQ failed: {e}")


# ─── 3. TeichAI/Claude-Opus-4.6-Reasoning-887x (887) ──────────────
print("3. Downloading TeichAI/Claude-Opus-4.6-Reasoning-887x...")
teich_start = len(all_samples)
try:
    ds = load_dataset("TeichAI/Claude-Opus-4.6-Reasoning-887x", split="train")
    count = 0
    for row in ds:
        # Try messages format first
        messages = row.get("messages", [])
        if messages:
            cleaned = []
            for m in messages:
                role = m.get("role", "")
                content = m.get("content", "")
                if role in ("system", "user", "assistant") and content:
                    cleaned.append({"role": role, "content": content})
            add_sample(cleaned, "reasoning")
            count += 1
            continue
        # Fallback: problem/thinking/solution format
        problem = row.get("problem", row.get("prompt", row.get("instruction", "")))
        thinking = row.get("thinking", "")
        solution = row.get("solution", row.get("response", row.get("output", "")))
        if problem and solution:
            assistant_content = ""
            if thinking:
                assistant_content += f"<think>\n{thinking}\n</think>\n\n"
            assistant_content += solution
            messages = [
                {"role": "user", "content": problem},
                {"role": "assistant", "content": assistant_content},
            ]
            add_sample(messages, "reasoning")
            count += 1
    print(f"  TeichAI-887: {count} processed, {len(all_samples) - teich_start} kept")
except Exception as e:
    print(f"  TeichAI-887 failed: {e}")


# ─── 4. TeichAI/claude-4.5-opus-high-reasoning-250x (250) ─────────
print("4. Downloading TeichAI/claude-4.5-opus-high-reasoning-250x...")
teich2_start = len(all_samples)
try:
    ds = load_dataset("TeichAI/claude-4.5-opus-high-reasoning-250x", split="train")
    count = 0
    for row in ds:
        messages = row.get("messages", [])
        if messages:
            cleaned = []
            for m in messages:
                role = m.get("role", "")
                content = m.get("content", "")
                if role in ("system", "user", "assistant") and content:
                    cleaned.append({"role": role, "content": content})
            add_sample(cleaned, "reasoning")
            count += 1
            continue
        problem = row.get("problem", row.get("prompt", row.get("instruction", "")))
        thinking = row.get("thinking", "")
        solution = row.get("solution", row.get("response", row.get("output", "")))
        if problem and solution:
            assistant_content = ""
            if thinking:
                assistant_content += f"<think>\n{thinking}\n</think>\n\n"
            assistant_content += solution
            messages = [
                {"role": "user", "content": problem},
                {"role": "assistant", "content": assistant_content},
            ]
            add_sample(messages, "reasoning")
            count += 1
    print(f"  TeichAI-250: {count} processed, {len(all_samples) - teich2_start} kept")
except Exception as e:
    print(f"  TeichAI-250 failed: {e}")


# ─── 5. Hermes function calling v1 (tool calling, high quality) ────
print("5. Downloading NousResearch/hermes-function-calling-v1...")
hermes_start = len(all_samples)
try:
    ds = load_dataset("NousResearch/hermes-function-calling-v1", split="train")
    count = 0
    for row in ds:
        conversations = row.get("conversations", [])
        messages = []
        for turn in conversations:
            role_map = {"system": "system", "human": "user", "gpt": "assistant", "tool": "user"}
            role = role_map.get(turn.get("from", ""), None)
            if role:
                content = turn.get("value", "")
                if turn.get("from") == "tool":
                    content = f"[Tool result]: {content}"
                messages.append({"role": role, "content": content})
        add_sample(messages, "tool_calling")
        count += 1
    print(f"  Hermes FC: {count} processed, {len(all_samples) - hermes_start} kept")
except Exception as e:
    print(f"  Hermes FC failed: {e}")


# ─── 6. Function calling ShareGPT (tool calling) ──────────────────
print("6. Downloading hypervariance/function-calling-sharegpt...")
fc_start = len(all_samples)
try:
    ds = load_dataset("hypervariance/function-calling-sharegpt", split="train")
    count = 0
    indices = list(range(len(ds)))
    random.seed(42)
    random.shuffle(indices)

    for i in indices:
        row = ds[i]
        conversations = row.get("conversations", [])
        messages = []
        for turn in conversations:
            role_map = {"system": "system", "human": "user", "gpt": "assistant",
                        "function_response": "user", "tool": "user"}
            role = role_map.get(turn.get("from", ""), None)
            if role:
                content = turn.get("value", "")
                if turn.get("from") in ("function_response", "tool"):
                    content = f"[Function result]: {content}"
                messages.append({"role": role, "content": content})
        add_sample(messages, "tool_calling")
        count += 1
        if count >= 40000:
            break
    print(f"  FC-ShareGPT: {count} processed, {len(all_samples) - fc_start} kept")
except Exception as e:
    print(f"  FC-ShareGPT failed: {e}")


# ─── 7. Glaive function calling v2 (tool calling) ─────────────────
print("7. Downloading glaiveai/glaive-function-calling-v2...")
glaive_start = len(all_samples)
try:
    ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
    count = 0
    indices = list(range(len(ds)))
    random.seed(123)
    random.shuffle(indices)

    for i in indices:
        row = ds[i]
        system = row.get("system", "")
        chat = row.get("chat", "")
        if not chat:
            continue

        messages = []
        if system and system.strip():
            messages.append({"role": "system", "content": system.strip()})

        parts = chat.split("<|endoftext|>")
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if part.startswith("USER:"):
                messages.append({"role": "user", "content": part[5:].strip()})
            elif part.startswith("ASSISTANT:"):
                content = part[10:].strip()
                if content:
                    messages.append({"role": "assistant", "content": content})
            elif part.startswith("FUNCTION RESPONSE:"):
                messages.append({"role": "user", "content": f"[Function result]: {part[18:].strip()}"})

        add_sample(messages, "tool_calling")
        count += 1
        if len(all_samples) - glaive_start >= 10000:
            break

    print(f"  Glaive: {count} processed, {len(all_samples) - glaive_start} kept")
except Exception as e:
    print(f"  Glaive failed: {e}")


# ─── Shuffle and save ─────────────────────────────────────────────
random.seed(42)
random.shuffle(all_samples)

out_path = os.path.join(OUT_DIR, "all_v3.jsonl")
with open(out_path, "w") as f:
    for s in all_samples:
        f.write(json.dumps(s) + "\n")

# Stats
cats = {}
for s in all_samples:
    cats[s["category"]] = cats.get(s["category"], 0) + 1

print(f"\nTotal: {len(all_samples)} samples")
for cat, count in sorted(cats.items()):
    pct = count / len(all_samples) * 100
    print(f"  {cat}: {count} ({pct:.0f}%)")
print(f"Saved to {out_path}")
