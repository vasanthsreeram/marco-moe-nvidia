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
        all_samples.append({"messages": messages, "category": category})


# ─── 1. Salesforce xLAM function calling (60K) ──────────────────────
print("Downloading xLAM-function-calling-60k...")
try:
    ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
    for row in ds:
        # Format: query, tools (list of tool defs), answers (list of function calls)
        tools_desc = json.dumps(row["tools"]) if isinstance(row["tools"], list) else str(row["tools"])
        system_msg = f"You are a helpful assistant with access to the following tools:\n{tools_desc}\n\nUse the tools by responding with a JSON function call."

        answers = row.get("answers", "")
        if isinstance(answers, str):
            try:
                answers = json.loads(answers)
            except:
                pass

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": str(row["query"])},
            {"role": "assistant", "content": json.dumps(answers) if isinstance(answers, (list, dict)) else str(answers)},
        ]
        add_sample(messages, "tool_calling")
    print(f"  xLAM: {len([s for s in all_samples if s['category'] == 'tool_calling'])} samples")
except Exception as e:
    print(f"  xLAM failed: {e}")


# ─── 2. Glaive function calling v2 (113K) ───────────────────────────
print("Downloading glaive-function-calling-v2...")
try:
    ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
    count = 0
    for row in ds:
        # Format: system, chat (alternating USER/ASSISTANT/FUNCTION RESPONSE)
        system = row.get("system", "")
        chat = row.get("chat", "")

        messages = []
        if system:
            messages.append({"role": "system", "content": system})

        # Parse chat into turns
        parts = chat.split("<|endoftext|>")
        for part in parts:
            part = part.strip()
            if part.startswith("USER:"):
                messages.append({"role": "user", "content": part[5:].strip()})
            elif part.startswith("ASSISTANT:"):
                content = part[10:].strip()
                messages.append({"role": "assistant", "content": content})
            elif part.startswith("FUNCTION RESPONSE:"):
                messages.append({"role": "user", "content": f"[Function result]: {part[18:].strip()}"})

        add_sample(messages, "tool_calling")
        count += 1
        if count >= 30000:  # Cap at 30K to balance with other datasets
            break
    print(f"  Glaive: {count} samples")
except Exception as e:
    print(f"  Glaive failed: {e}")


# ─── 3. OpenHermes 2.5 (subset for instruction following) ───────────
print("Downloading OpenHermes-2.5 (subset)...")
try:
    ds = load_dataset("teknium/OpenHermes-2.5", split="train")
    count = 0
    indices = list(range(len(ds)))
    random.seed(42)
    random.shuffle(indices)

    for i in indices:
        row = ds[i]
        conversations = row.get("conversations", [])

        messages = []
        for turn in conversations:
            role_map = {"system": "system", "human": "user", "gpt": "assistant"}
            role = role_map.get(turn.get("from", ""), None)
            if role:
                messages.append({"role": role, "content": turn["value"]})

        add_sample(messages, "instruction")
        count += 1
        if count >= 30000:  # 30K subset
            break
    print(f"  OpenHermes: {count} samples")
except Exception as e:
    print(f"  OpenHermes failed: {e}")


# ─── 4. Agent-FLAN (subset — agentic tasks) ─────────────────────────
print("Downloading Agent-FLAN (subset)...")
try:
    ds = load_dataset("internlm/Agent-FLAN", split="train")
    count = 0
    indices = list(range(len(ds)))
    random.seed(42)
    random.shuffle(indices)

    for i in indices:
        row = ds[i]
        conversations = row.get("conversations", [])

        messages = []
        for turn in conversations:
            role_map = {"system": "system", "human": "user", "gpt": "assistant"}
            role = role_map.get(turn.get("from", ""), None)
            if role:
                messages.append({"role": role, "content": turn["value"]})

        if messages:
            add_sample(messages, "agentic")
            count += 1
        if count >= 15000:
            break
    print(f"  Agent-FLAN: {count} samples")
except Exception as e:
    print(f"  Agent-FLAN failed: {e}")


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
    print(f"  {cat}: {count}")
print(f"Saved to {out_path}")
