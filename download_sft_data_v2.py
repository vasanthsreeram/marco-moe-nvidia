#!/usr/bin/env python3
"""Download and prepare SFT datasets for tool calling + instruction following.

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
        # Filter out empty content
        messages = [m for m in messages if m["content"] and m["content"].strip()]
        if any(m["role"] == "user" for m in messages) and any(m["role"] == "assistant" for m in messages):
            all_samples.append({"messages": messages, "category": category})


# ─── 1. Hermes function calling v1 (11.5K, high quality) ────────────
print("1. Downloading NousResearch/hermes-function-calling-v1...")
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
    print(f"  Hermes FC: {count} processed, {len(all_samples)} kept")
except Exception as e:
    print(f"  Hermes FC failed: {e}")


# ─── 2. Function calling ShareGPT (87K) ─────────────────────────────
print("2. Downloading hypervariance/function-calling-sharegpt...")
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


# ─── 3. Glaive function calling v2 (supplement) ─────────────────────
print("3. Downloading glaiveai/glaive-function-calling-v2...")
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


# ─── 4. Alpaca cleaned (instruction following) ──────────────────────
print("4. Downloading yahma/alpaca-cleaned...")
alpaca_start = len(all_samples)
try:
    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    count = 0
    indices = list(range(len(ds)))
    random.seed(42)
    random.shuffle(indices)

    for i in indices:
        row = ds[i]
        instruction = row.get("instruction", "")
        inp = row.get("input", "")
        output = row.get("output", "")

        if not instruction or not output:
            continue

        user_content = instruction
        if inp and inp.strip():
            user_content += f"\n\n{inp}"

        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": output},
        ]
        add_sample(messages, "instruction")
        count += 1
        if count >= 30000:
            break
    print(f"  Alpaca: {count} processed, {len(all_samples) - alpaca_start} kept")
except Exception as e:
    print(f"  Alpaca failed: {e}")


# ─── 5. Capybara (multi-turn conversations) ─────────────────────────
print("5. Downloading LDJnr/Capybara...")
cap_start = len(all_samples)
try:
    ds = load_dataset("LDJnr/Capybara", split="train")
    count = 0
    indices = list(range(len(ds)))
    random.seed(42)
    random.shuffle(indices)

    for i in indices:
        row = ds[i]
        conversation = row.get("conversation", [])
        messages = []
        for turn in conversation:
            role_map = {"human": "user", "gpt": "assistant"}
            role = role_map.get(turn.get("input", ""), None) if "input" in turn else None

            # Capybara format varies — try different keys
            if "input" in turn and "output" in turn:
                messages.append({"role": "user", "content": turn["input"]})
                messages.append({"role": "assistant", "content": turn["output"]})

        add_sample(messages, "instruction")
        count += 1
        if count >= 10000:
            break
    print(f"  Capybara: {count} processed, {len(all_samples) - cap_start} kept")
except Exception as e:
    print(f"  Capybara failed: {e}")


# ─── 6. LIMA (1.3K, ultra high quality) ─────────────────────────────
print("6. Downloading GAIR/lima...")
lima_start = len(all_samples)
try:
    ds = load_dataset("GAIR/lima", split="train")
    count = 0
    for row in ds:
        conversations = row.get("conversations", [])
        if len(conversations) < 2:
            continue

        messages = []
        for i, text in enumerate(conversations):
            role = "user" if i % 2 == 0 else "assistant"
            messages.append({"role": role, "content": text})

        add_sample(messages, "instruction")
        count += 1
    print(f"  LIMA: {count} processed, {len(all_samples) - lima_start} kept")
except Exception as e:
    print(f"  LIMA failed: {e}")


# ─── Shuffle and save ───────────────────────────────────────────────
random.seed(42)
random.shuffle(all_samples)

out_path = os.path.join(OUT_DIR, "all.jsonl")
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
