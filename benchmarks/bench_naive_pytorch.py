"""
Benchmark MoE training throughput — naive per-token gather dispatch on CUDA.
This is the slow baseline to compare against padded-batched.
"""
import torch
import torch.nn as nn
import time

DEVICE = "cuda"
DTYPE = torch.bfloat16

HIDDEN = 640
EXPERT_DIM = 512
NUM_EXPERTS = 256
N_ACTIVE = 4
NUM_LAYERS = 18
BATCH = 2
SEQ = 256


class MoELayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(HIDDEN, NUM_EXPERTS, bias=True)
        self.gate_proj = nn.Parameter(torch.randn(NUM_EXPERTS, EXPERT_DIM, HIDDEN) * 0.01)
        self.up_proj = nn.Parameter(torch.randn(NUM_EXPERTS, EXPERT_DIM, HIDDEN) * 0.01)
        self.down_proj = nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN, EXPERT_DIM) * 0.01)

    def forward(self, x):
        B, S, H = x.shape
        x_flat = x.reshape(-1, H)

        logits = self.router(x_flat)
        scores, idx = torch.topk(logits, N_ACTIVE, dim=-1)
        scores = torch.softmax(scores, dim=-1)

        out = torch.zeros_like(x_flat)
        for k in range(N_ACTIVE):
            eidx = idx[:, k]
            w = scores[:, k].unsqueeze(-1)
            g = self.gate_proj[eidx]
            u = self.up_proj[eidx]
            d = self.down_proj[eidx]
            hg = torch.bmm(g, x_flat.unsqueeze(-1)).squeeze(-1)
            hu = torch.bmm(u, x_flat.unsqueeze(-1)).squeeze(-1)
            h = torch.nn.functional.silu(hg) * hu
            o = torch.bmm(d, h.unsqueeze(-1)).squeeze(-1)
            out = out + w * o

        return out.view(B, S, H)


class SimpleMoEModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([MoELayer() for _ in range(NUM_LAYERS)])
        self.norm = nn.LayerNorm(HIDDEN)

    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)
        return self.norm(x)


print(f"Device: {DEVICE}, dtype: {DTYPE}")
print(f"GPU: {torch.cuda.get_device_name()}")
print(f"Config: {NUM_EXPERTS} experts, {N_ACTIVE} active, {NUM_LAYERS} layers")
print(f"Batch: {BATCH}, Seq: {SEQ}")
print()

print("Building MoE model...")
model = SimpleMoEModel().to(device=DEVICE, dtype=DTYPE)
model.train()

total_params = sum(p.numel() for p in model.parameters())
mem_gb = total_params * 2 / 1e9
print(f"Total params: {total_params:,} ({total_params/1e9:.2f}B)")
print(f"Model memory (bf16): {mem_gb:.1f} GB")
print()

optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)

num_steps = 10
times = []

print("Running training steps...")
for step in range(num_steps):
    x = torch.randn(BATCH, SEQ, HIDDEN, device=DEVICE, dtype=DTYPE)

    start = time.time()
    out = model(x)
    loss = out.sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    torch.cuda.synchronize()
    elapsed = time.time() - start

    tokens = BATCH * SEQ
    tps = tokens / elapsed
    print(f"  Step {step+1:2d}: {elapsed:.3f}s  {tps:,.0f} tok/s")
    times.append((elapsed, tokens))

warm = times[3:]
total_t = sum(t for t, _ in warm)
total_n = sum(n for _, n in warm)
avg_tps = total_n / total_t

print(f"\nAvg MoE throughput (naive): {avg_tps:,.0f} tokens/sec")
print(f"(batch={BATCH}, seq={SEQ}, SGD optimizer, bf16)")
print()

print("Extrapolated training times:")
for label, count in [
    ("1M tokens", 1e6), ("10M tokens", 10e6), ("100M tokens", 100e6),
    ("1B tokens", 1e9), ("10B tokens", 10e9), ("100B tokens", 100e9),
]:
    secs = count / avg_tps
    if secs < 60: t = f"{secs:.0f} sec"
    elif secs < 3600: t = f"{secs/60:.1f} min"
    elif secs < 86400: t = f"{secs/3600:.1f} hrs"
    elif secs < 86400 * 365: t = f"{secs/86400:.1f} days"
    else: t = f"{secs/86400/365:.1f} years"
    print(f"  {label:>15s}: {t}")
