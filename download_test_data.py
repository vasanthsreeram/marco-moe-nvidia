"""Download a small slice of FineWeb-EDU for testing MoE pre-training."""
import sys, json, os

def pr(*a):
    sys.stdout.write(" ".join(str(x) for x in a) + "\n")
    sys.stdout.flush()

pr("Installing/checking datasets library...")
os.system("pip3 install -q datasets")

from datasets import load_dataset

OUT = "data/fineweb-edu-sample"
os.makedirs(OUT, exist_ok=True)

pr("Streaming FineWeb-EDU (sample-10BT subset)...")
ds = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True,
)

target = 50000
texts = []
total_chars = 0

for i, row in enumerate(ds):
    if i >= target:
        break
    text = row["text"]
    texts.append(text)
    total_chars += len(text)
    if (i + 1) % 10000 == 0:
        pr(f"  {i+1}/{target} examples, ~{total_chars // 4 / 1e6:.1f}M tokens")

pr(f"\nCollected {len(texts)} examples")
pr(f"Total chars: {total_chars:,} (~{total_chars // 4 / 1e6:.0f}M tokens)")

out_path = os.path.join(OUT, "train.jsonl")
with open(out_path, "w") as f:
    for text in texts:
        f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

file_size = os.path.getsize(out_path) / 1e6
pr(f"Saved to {out_path} ({file_size:.0f} MB)")
