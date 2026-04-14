"""
Drop-Upcycling: Convert Gemma 3 270M dense model into a ~4.7B MoE model.

Method (from Marco-Nano paper):
- Split each FFN layer's gate/up/down projections into 4 slices along intermediate dim
- Replicate each slice 64 times -> 256 experts total, 4 active per token
- Scale all expert weights by lambda = 64^(1/3) ≈ 4.0
- For replicas 1-63 of each slice: randomly drop 10% of weights,
  reinitialize dropped positions with Gaussian(mean, std) of the dropped values
- Add router weights initialized with N(0, 0.01)
"""

import json
import os
import shutil
import torch
from safetensors.torch import load_file, save_file
from pathlib import Path

# Config — use relative paths for portability
SRC_DIR = Path("models/gemma-3-270m-bf16")
DST_DIR = Path("models/gemma-3-moe-4b")

NUM_LAYERS = 18
HIDDEN_SIZE = 640
INTERMEDIATE_SIZE = 2048
N_ACTIVE = 4  # num_experts_per_tok
N_REPLICAS = 64  # each slice replicated this many times
NUM_EXPERTS = N_ACTIVE * N_REPLICAS  # 256
EXPERT_DIM = INTERMEDIATE_SIZE // N_ACTIVE  # 512
DROP_RATE = 0.10
LAMBDA = N_REPLICAS ** (1.0 / 3.0)  # ~4.0

torch.manual_seed(42)

print(f"Drop-Upcycling config:")
print(f"  {NUM_EXPERTS} experts, {N_ACTIVE} active/token, expert_dim={EXPERT_DIM}")
print(f"  lambda = {LAMBDA:.4f}, drop_rate = {DROP_RATE}")
print(f"  Loading from: {SRC_DIR}")
print(f"  Saving to:   {DST_DIR}")
print()

# Load source weights
print("Loading source model...")
src_weights = load_file(str(SRC_DIR / "model.safetensors"))
print(f"  Loaded {len(src_weights)} tensors")

# Build output weights dict
out_weights = {}

# Copy all non-MLP weights as-is
for key, tensor in src_weights.items():
    if ".mlp." not in key:
        out_weights[key] = tensor.clone()

print("Processing MLP layers...")
total_experts_created = 0

for layer_idx in range(NUM_LAYERS):
    prefix = f"model.layers.{layer_idx}.mlp"

    gate_w = src_weights[f"{prefix}.gate_proj.weight"]  # [2048, 640]
    up_w = src_weights[f"{prefix}.up_proj.weight"]      # [2048, 640]
    down_w = src_weights[f"{prefix}.down_proj.weight"]   # [640, 2048]

    # Split into N_ACTIVE slices along intermediate dimension
    gate_slices = gate_w.chunk(N_ACTIVE, dim=0)
    up_slices = up_w.chunk(N_ACTIVE, dim=0)
    down_slices = down_w.chunk(N_ACTIVE, dim=1)

    for slice_idx in range(N_ACTIVE):
        base_gate = gate_slices[slice_idx].clone()
        base_up = up_slices[slice_idx].clone()
        base_down = down_slices[slice_idx].clone()

        for replica_idx in range(N_REPLICAS):
            expert_idx = slice_idx * N_REPLICAS + replica_idx
            expert_prefix = f"model.layers.{layer_idx}.block_sparse_moe.experts.{expert_idx}"

            if replica_idx == 0:
                eg = base_gate * LAMBDA
                eu = base_up * LAMBDA
                ed = base_down * LAMBDA
            else:
                eg = base_gate.clone() * LAMBDA
                eu = base_up.clone() * LAMBDA
                ed = base_down.clone() * LAMBDA

                for w in [eg, eu, ed]:
                    mask = torch.rand_like(w, dtype=torch.float32) < DROP_RATE
                    if mask.any():
                        dropped_vals = w[mask]
                        mean_val = dropped_vals.float().mean().item()
                        std_val = dropped_vals.float().std().item()
                        if std_val < 1e-8:
                            std_val = 0.01
                        reinit = torch.normal(mean_val, std_val, size=(mask.sum().item(),),
                                              dtype=torch.float32).to(w.dtype)
                        w[mask] = reinit

            # Store pre-transposed for direct bmm (no runtime transpose)
            out_weights[f"{expert_prefix}.gate_proj.weight"] = eg.t().contiguous().to(torch.bfloat16)
            out_weights[f"{expert_prefix}.up_proj.weight"] = eu.t().contiguous().to(torch.bfloat16)
            out_weights[f"{expert_prefix}.down_proj.weight"] = ed.t().contiguous().to(torch.bfloat16)
            total_experts_created += 1

    # Router
    router_prefix = f"model.layers.{layer_idx}.block_sparse_moe.gate"
    router_w = torch.randn(NUM_EXPERTS, HIDDEN_SIZE, dtype=torch.bfloat16) * 0.01
    router_b = torch.randn(NUM_EXPERTS, dtype=torch.bfloat16) * 0.01
    out_weights[f"{router_prefix}.weight"] = router_w
    out_weights[f"{router_prefix}.bias"] = router_b

    print(f"  Layer {layer_idx:2d}: {NUM_EXPERTS} experts + router done")

print(f"\nTotal experts created: {total_experts_created}")

total_params = sum(t.numel() for t in out_weights.values())
print(f"Total parameters: {total_params:,} ({total_params / 1e9:.2f}B)")

non_mlp_params = sum(t.numel() for k, t in out_weights.items()
                     if "block_sparse_moe.experts" not in k)
per_expert_params = EXPERT_DIM * HIDDEN_SIZE * 3
active_expert_params = N_ACTIVE * per_expert_params * NUM_LAYERS
active_params = non_mlp_params + active_expert_params
print(f"Active params per token: {active_params:,} ({active_params / 1e6:.1f}M)")

# Save
DST_DIR.mkdir(parents=True, exist_ok=True)

print(f"\nSaving {len(out_weights)} tensors to safetensors...")
shard_map = {}
index_map = {}

for key, tensor in out_weights.items():
    if "block_sparse_moe" in key:
        parts = key.split(".")
        layer_i = int(parts[2])
        shard_name = f"model-{layer_i + 1:05d}-of-{NUM_LAYERS + 1:05d}.safetensors"
    else:
        shard_name = f"model-00000-of-{NUM_LAYERS + 1:05d}.safetensors"

    if shard_name not in shard_map:
        shard_map[shard_name] = {}
    shard_map[shard_name][key] = tensor
    index_map[key] = shard_name

for shard_name, tensors in shard_map.items():
    print(f"  Saving {shard_name} ({len(tensors)} tensors)...")
    save_file(tensors, str(DST_DIR / shard_name))

index = {
    "metadata": {"total_size": sum(t.numel() * t.element_size() for t in out_weights.values())},
    "weight_map": index_map
}
with open(DST_DIR / "model.safetensors.index.json", "w") as f:
    json.dump(index, f, indent=2, sort_keys=True)

for fname in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
              "chat_template.jinja", "generation_config.json"]:
    src_path = SRC_DIR / fname
    if src_path.exists():
        shutil.copy2(str(src_path), str(DST_DIR / fname))
        print(f"  Copied {fname}")

with open(SRC_DIR / "config.json") as f:
    config = json.load(f)

config["architectures"] = ["Gemma3MoeForCausalLM"]
config["model_type"] = "gemma3_moe_text"
config["num_local_experts"] = NUM_EXPERTS
config["num_experts_per_tok"] = N_ACTIVE
config["expert_intermediate_size"] = EXPERT_DIM
config["intermediate_size"] = INTERMEDIATE_SIZE

with open(DST_DIR / "config.json", "w") as f:
    json.dump(config, f, indent=2)
print("  Wrote config.json")

print(f"\nDone! Model saved to {DST_DIR}")
print(f"Total parameters: {total_params:,} ({total_params / 1e9:.2f}B)")
