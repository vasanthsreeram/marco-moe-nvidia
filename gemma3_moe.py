"""
Gemma 3 MoE model definition for PyTorch + CUDA.

Based on the MLX Apple Silicon version, rewritten for NVIDIA GPUs.
Uses padded-batched expert dispatch with torch.compile for fused kernels.
"""
from dataclasses import dataclass
from typing import Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelArgs:
    hidden_size: int = 640
    num_hidden_layers: int = 18
    intermediate_size: int = 2048
    num_attention_heads: int = 4
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    vocab_size: int = 262144
    num_key_value_heads: int = 1
    rope_theta: float = 1_000_000.0
    rope_local_base_freq: float = 10_000.0
    query_pre_attn_scalar: float = 256
    sliding_window: int = 512
    sliding_window_pattern: int = 6
    max_position_embeddings: int = 32768
    # MoE params
    num_local_experts: int = 256
    num_experts_per_tok: int = 4
    expert_intermediate_size: int = 512


class RMSNorm(nn.Module):
    def __init__(self, dims, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dims))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * rms).to(dtype) * (1.0 + self.weight)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000.0, max_seq_len=32768):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len = max_seq_len
        self._cos_cached = None
        self._sin_cached = None

    def _build_cache(self, seq_len, device):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cos_cached = emb.cos()[None, None, :, :]
        self._sin_cached = emb.sin()[None, None, :, :]

    def forward(self, x, offset=0):
        seq_len = x.shape[2] + offset
        if self._cos_cached is None or seq_len > self._cos_cached.shape[2]:
            self._build_cache(max(seq_len, 2048), x.device)
        cos = self._cos_cached[:, :, offset:offset + x.shape[2], :x.shape[-1]].to(x.dtype)
        sin = self._sin_cached[:, :, offset:offset + x.shape[2], :x.shape[-1]].to(x.dtype)
        # Rotate: split into halves and apply rotation
        x1, x2 = x.chunk(2, dim=-1)
        rotated = torch.cat([-x2, x1], dim=-1)
        return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = args.query_pre_attn_scalar ** -0.5
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.is_sliding = (layer_idx + 1) % args.sliding_window_pattern != 0
        base = args.rope_local_base_freq if self.is_sliding else args.rope_theta
        self.rope = RotaryEmbedding(dim=self.head_dim, base=base)
        self.sliding_window = args.sliding_window if self.is_sliding else None

    def forward(self, x, mask=None):
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q = self.rope(q)
        k = self.rope(k)
        # GQA: expand KV heads
        if self.n_kv_heads < self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        # Scaled dot-product attention (uses Flash Attention on CUDA when available)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
        out = out.transpose(1, 2).reshape(B, L, -1)
        return self.o_proj(out)


class MoEBlock(nn.Module):
    """Sparse MoE block with grouped_mm (fast) or padded-bmm (fallback)."""
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_experts = args.num_local_experts
        self.num_experts_per_tok = args.num_experts_per_tok
        self.hidden_size = args.hidden_size
        self.expert_dim = args.expert_intermediate_size
        self.aux_loss = 0.0
        self.z_loss = 0.0

        self.gate = nn.Linear(args.hidden_size, self.num_experts, bias=False)
        self.gate_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.expert_dim))
        self.up_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.expert_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.expert_dim, self.hidden_size))
        nn.init.kaiming_uniform_(self.gate_proj, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.up_proj, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.down_proj, a=math.sqrt(5))

        self._has_grouped_mm = hasattr(F, 'grouped_mm')

    def forward(self, x):
        B, S, H = x.shape
        T = B * S
        K = self.num_experts_per_tok
        x_flat = x.reshape(T, H)

        logits = self.gate(x_flat)

        # Router z-loss: penalizes large logits to prevent instability (ST-MoE)
        self.z_loss = torch.logsumexp(logits, dim=-1).square().mean()

        scores, idx = torch.topk(logits, K, dim=-1)
        scores = F.softmax(scores, dim=-1)

        # Load-balancing auxiliary loss (Switch Transformer eq. 4-6)
        # f_i = fraction of tokens dispatched to expert i (detached — no gradient through dispatch)
        # P_i = mean router probability for expert i (has gradient — trains the router)
        router_probs = F.softmax(logits, dim=-1)  # [T, E]
        P_i = router_probs.mean(dim=0)  # [E]
        # bincount gives fixed-size output, detach f_i so only P_i carries gradients
        f_i = torch.bincount(idx.reshape(-1), minlength=self.num_experts).float()
        f_i = f_i / (T * K)  # normalize to fraction
        self.aux_loss = self.num_experts * (f_i.detach() * P_i).sum()

        expert_ids = idx.flatten()
        weights = scores.flatten()
        token_ids = torch.arange(T, device=x.device).unsqueeze(1).expand(T, K).flatten()

        sort_idx = expert_ids.argsort(stable=True)
        expert_ids_sorted = expert_ids[sort_idx]
        token_ids_sorted = token_ids[sort_idx]
        weights_sorted = weights[sort_idx]

        x_sorted = x_flat[token_ids_sorted]
        unique_e, counts = expert_ids_sorted.unique_consecutive(return_counts=True)

        if self._has_grouped_mm:
            out_sorted = self._dispatch_grouped_mm(x_sorted, unique_e, counts)
        else:
            offsets = torch.zeros(len(counts) + 1, device=x.device, dtype=torch.long)
            offsets[1:] = counts.cumsum(0)
            out_sorted = self._dispatch_loop(x_sorted, unique_e, offsets)

        out_sorted = out_sorted * weights_sorted.unsqueeze(-1)
        output = torch.zeros(T, H, device=x.device, dtype=out_sorted.dtype)
        output.scatter_add_(0, token_ids_sorted.unsqueeze(-1).expand_as(out_sorted), out_sorted)
        return output.view(B, S, H)

    def _dispatch_grouped_mm(self, x_sorted, unique_e, counts):
        # offs must be cumulative end-offsets, monotonically increasing int32
        offs = counts.cumsum(0).to(torch.int32)
        dtype = x_sorted.dtype
        ag = self.gate_proj[unique_e].to(dtype)
        au = self.up_proj[unique_e].to(dtype)
        ad = self.down_proj[unique_e].to(dtype)

        g = F.grouped_mm(x_sorted, ag, offs=offs)
        u = F.grouped_mm(x_sorted, au, offs=offs)
        h = F.silu(g) * u
        return F.grouped_mm(h, ad, offs=offs)

    def _dispatch_loop(self, x_sorted, unique_e, offsets):
        out = torch.zeros_like(x_sorted)
        for i in range(len(unique_e)):
            eid = unique_e[i]
            start, end = offsets[i], offsets[i + 1]
            xi = x_sorted[start:end]
            g = xi @ self.gate_proj[eid]
            u = xi @ self.up_proj[eid]
            h = F.silu(g) * u
            out[start:end] = h @ self.down_proj[eid]
        return out


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.block_sparse_moe = MoEBlock(args)
        self.input_layernorm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.pre_feedforward_layernorm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_feedforward_layernorm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.selective_checkpoint = False

    def forward(self, x, mask=None):
        # Attention — Flash Attn is already memory-efficient, no checkpoint needed
        r = self.self_attn(self.input_layernorm(x), mask)
        h = x + self.post_attention_layernorm(r)
        # MoE — checkpoint this (large expert weights, high memory)
        if self.selective_checkpoint:
            from torch.utils.checkpoint import checkpoint
            r = checkpoint(
                lambda h_: self.block_sparse_moe(self.pre_feedforward_layernorm(h_)),
                h, use_reentrant=False
            )
        else:
            r = self.block_sparse_moe(self.pre_feedforward_layernorm(h))
        return h + self.post_feedforward_layernorm(r)


class Gemma3MoEModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(args, i) for i in range(args.num_hidden_layers)])
        self.norm = RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def forward(self, inputs):
        h = self.embed_tokens(inputs)
        h = h * (self.args.hidden_size ** 0.5)

        # Build causal mask
        B, S = inputs.shape
        causal_mask = torch.triu(
            torch.full((S, S), float("-inf"), device=inputs.device, dtype=h.dtype),
            diagonal=1,
        )

        for layer in self.layers:
            h = layer(h, mask=causal_mask)
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model = Gemma3MoEModel(args)

    def forward(self, inputs):
        return self.model(inputs)  # returns hidden states [B, S, H]

    @property
    def embed_weight(self):
        return self.model.embed_tokens.weight

    @property
    def layers(self):
        return self.model.layers

    def enable_selective_checkpointing(self):
        for layer in self.model.layers:
            layer.selective_checkpoint = True

    def get_aux_loss(self):
        """Average auxiliary load-balancing + z-loss across all MoE layers."""
        total_aux = 0.0
        total_z = 0.0
        for layer in self.model.layers:
            total_aux = total_aux + layer.block_sparse_moe.aux_loss
            total_z = total_z + layer.block_sparse_moe.z_loss
        n = len(self.model.layers)
        return total_aux / n, total_z / n


def load_model(model_dir, device="cuda"):
    """Load the upcycled Gemma3 MoE model from safetensors."""
    import json, glob
    from safetensors.torch import load_file

    with open(f"{model_dir}/config.json") as f:
        config = json.load(f)

    args = ModelArgs(
        hidden_size=config["hidden_size"],
        num_hidden_layers=config["num_hidden_layers"],
        intermediate_size=config["intermediate_size"],
        num_attention_heads=config["num_attention_heads"],
        head_dim=config["head_dim"],
        rms_norm_eps=config["rms_norm_eps"],
        vocab_size=config["vocab_size"],
        num_key_value_heads=config["num_key_value_heads"],
        rope_theta=config["rope_theta"],
        rope_local_base_freq=config["rope_local_base_freq"],
        query_pre_attn_scalar=config["query_pre_attn_scalar"],
        sliding_window=config["sliding_window"],
        sliding_window_pattern=config.get("_sliding_window_pattern", 6),
        num_local_experts=config["num_local_experts"],
        num_experts_per_tok=config["num_experts_per_tok"],
        expert_intermediate_size=config["expert_intermediate_size"],
    )

    model = Model(args)

    # Load safetensors weights
    weight_files = sorted(glob.glob(f"{model_dir}/model-*.safetensors"))
    if not weight_files:
        weight_files = sorted(glob.glob(f"{model_dir}/model.safetensors"))

    weights = {}
    for wf in weight_files:
        weights.update(load_file(wf, device="cpu"))

    # Remap weight keys from HF format to our model format
    new_weights = {}
    for k, v in weights.items():
        if ".experts." in k:
            continue
        new_weights[k] = v

    # Stack expert weights (already pre-transposed by upcycling script for x @ W dispatch)
    # On disk: gate_proj/up_proj [hidden, expert_dim], down_proj [expert_dim, hidden]
    # Model:   gate_proj/up_proj [E, hidden, expert_dim], down_proj [E, expert_dim, hidden]
    for layer_idx in range(args.num_hidden_layers):
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            expert_weights = []
            for e in range(args.num_local_experts):
                key = f"model.layers.{layer_idx}.block_sparse_moe.experts.{e}.{proj}.weight"
                if key in weights:
                    expert_weights.append(weights[key])
            if expert_weights:
                stacked = torch.stack(expert_weights, dim=0)
                new_key = f"model.layers.{layer_idx}.block_sparse_moe.switch_mlp.{proj}.weight"
                new_weights[new_key] = stacked

    # Map stacked expert weights to our Parameter names
    final_weights = {}
    for k, v in new_weights.items():
        nk = k
        # Map switch_mlp.{proj}.weight -> {proj} (our MoEBlock uses direct params, not nn.Linear)
        nk = nk.replace(".switch_mlp.", ".")
        # Strip .weight suffix for bare nn.Parameter expert projections
        # (nn.Parameter keys don't have .weight, only nn.Linear does)
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            suffix = f".block_sparse_moe.{proj}.weight"
            bare = f".block_sparse_moe.{proj}"
            if nk.endswith(suffix):
                nk = nk[:-len(".weight")]
                break
        final_weights[nk] = v

    info = model.load_state_dict(final_weights, strict=False)
    if info.missing_keys:
        print(f"WARNING: missing keys: {info.missing_keys[:10]}...")
    if info.unexpected_keys:
        print(f"WARNING: unexpected keys: {info.unexpected_keys[:10]}...")
    model = model.to(device=device, dtype=torch.bfloat16)
    return model, args
