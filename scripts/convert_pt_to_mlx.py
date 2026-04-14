"""
Convert a PyTorch training checkpoint (model.pt) to MLX safetensors format
for fast inference with the MLX Apple Silicon model.

Usage:
  python scripts/convert_pt_to_mlx.py \
    --checkpoint checkpoints/step_6500/model.pt \
    --output models/mlx-moe-4b \
    --config models/gemma-3-moe-4b/config.json
"""
import argparse, json, shutil
from pathlib import Path

import torch
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--config", default="models/gemma-3-moe-4b/config.json")
args = parser.parse_args()

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)

print(f"Loading PyTorch checkpoint: {args.checkpoint}")
state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)

print(f"  {len(state)} keys loaded")

# PyTorch model key format:
#   model.embed_tokens.weight                          -> same
#   model.layers.X.self_attn.{q,k,v,o}_proj.weight     -> same
#   model.layers.X.self_attn.{q,k}_norm.weight          -> same
#   model.layers.X.block_sparse_moe.gate.weight         -> same
#   model.layers.X.block_sparse_moe.gate_proj            -> [E, H, ED] (nn.Parameter, no .weight suffix)
#   model.layers.X.block_sparse_moe.up_proj              -> [E, H, ED]
#   model.layers.X.block_sparse_moe.down_proj             -> [E, ED, H]
#   model.layers.X.*layernorm.weight                     -> same
#   model.norm.weight                                    -> same
#
# MLX SwitchGLU key format:
#   model.layers.X.block_sparse_moe.switch_mlp.gate_proj.weight -> [E, ED, H]  (transposed)
#   model.layers.X.block_sparse_moe.switch_mlp.up_proj.weight   -> [E, ED, H]  (transposed)
#   model.layers.X.block_sparse_moe.switch_mlp.down_proj.weight -> [E, H, ED]  (transposed)
#
# Key differences:
# 1. Expert proj params need .weight suffix added and "switch_mlp." inserted
# 2. Expert proj weights are transposed: PyTorch uses x @ W, MLX nn.Linear uses x @ W.T
#    So PyTorch gate_proj [E, H, ED] -> MLX [E, ED, H]

mlx_weights = {}
expert_projs = {"gate_proj", "up_proj", "down_proj"}

for k, v in state.items():
    # Check if this is an expert projection parameter
    is_expert = False
    for proj in expert_projs:
        suffix = f".block_sparse_moe.{proj}"
        if k.endswith(suffix):
            # Transpose and remap to SwitchGLU format
            # PyTorch [E, in, out] -> MLX [E, out, in]
            mlx_key = k.replace(f".block_sparse_moe.{proj}",
                               f".block_sparse_moe.switch_mlp.{proj}.weight")
            # Transpose last two dims: [E, A, B] -> [E, B, A]
            v_t = v.transpose(1, 2).contiguous()
            mlx_weights[mlx_key] = v_t
            is_expert = True
            break

    if not is_expert:
        mlx_weights[k] = v

print(f"  {len(mlx_weights)} MLX keys")

# Verify shapes
sample_keys = [k for k in mlx_weights if "switch_mlp.gate_proj" in k][:1]
for k in sample_keys:
    print(f"  {k}: {mlx_weights[k].shape}")

# Save as safetensors (MLX can load these)
from safetensors.torch import save_file

out_path = out / "model.safetensors"
print(f"Saving to {out_path}...")

# Convert all to bfloat16 for storage
for k in mlx_weights:
    if mlx_weights[k].dtype == torch.float32:
        mlx_weights[k] = mlx_weights[k].to(torch.bfloat16)

save_file(mlx_weights, str(out_path))

# Copy config
shutil.copy2(args.config, out / "config.json")

# Write a minimal tokenizer config pointing to the tokenizer dir
# (mlx_lm expects tokenizer files in the model dir)
print(f"Done! Model saved to {out}")
print(f"\nTo run with MLX:")
print(f"  cd /Users/vas/Documents/marco-moe-apple-silicon")
print(f"  python -c \"from gemma3_moe import load_model; ...\"")
print(f"  # Or copy tokenizer files to {out} and use mlx_lm.generate")

size_gb = out_path.stat().st_size / 1e9
print(f"\nFile size: {size_gb:.1f} GB")
