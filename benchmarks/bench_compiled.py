"""
CUDA MoE benchmark — padded-batched dispatch + torch.compile.
Tests the effect of torch.compile operator fusion on NVIDIA GPUs.
"""
import sys, time, torch, torch.nn as nn, torch.nn.functional as F
def pr(*a, **k): sys.stdout.write(" ".join(str(x) for x in a) + k.get("end", "\n")); sys.stdout.flush()

DEVICE = "cuda"
DTYPE = torch.bfloat16
HIDDEN, EXPERT_DIM, NUM_EXPERTS, N_ACTIVE, NUM_LAYERS = 640, 512, 256, 4, 18
BATCH, SEQ = 4, 512

class MoELayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(HIDDEN, NUM_EXPERTS, bias=True)
        self.gate_proj = nn.Parameter(torch.randn(NUM_EXPERTS, EXPERT_DIM, HIDDEN) * 0.01)
        self.up_proj   = nn.Parameter(torch.randn(NUM_EXPERTS, EXPERT_DIM, HIDDEN) * 0.01)
        self.down_proj = nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN, EXPERT_DIM) * 0.01)

    def forward(self, x):
        B, S, H = x.shape
        T = B * S
        x_flat = x.reshape(T, H)

        logits = self.router(x_flat)
        scores, idx = torch.topk(logits, N_ACTIVE, dim=-1)
        scores = F.softmax(scores, dim=-1)

        x_rep = x_flat.unsqueeze(1).expand(T, N_ACTIVE, H).reshape(T * N_ACTIVE, H)
        expert_ids = idx.flatten()
        weights = scores.flatten().unsqueeze(-1)

        sort_idx = expert_ids.argsort(stable=True)
        x_sorted = x_rep[sort_idx]
        eid_sorted = expert_ids[sort_idx]
        unique_e, counts = eid_sorted.unique_consecutive(return_counts=True)
        n_act = unique_e.shape[0]
        max_c = counts.max().item()

        group_idx = torch.repeat_interleave(torch.arange(n_act, device=DEVICE), counts)
        cum = counts.cumsum(0)
        starts = torch.cat([torch.zeros(1, device=DEVICE, dtype=torch.long), cum[:-1]])
        pos = torch.arange(T * N_ACTIVE, device=DEVICE) - starts[group_idx]
        flat_idx = group_idx * max_c + pos

        padded = torch.zeros(n_act * max_c, H, device=DEVICE, dtype=DTYPE)
        padded[flat_idx] = x_sorted
        padded = padded.view(n_act, max_c, H)

        ag = self.gate_proj[unique_e]
        au = self.up_proj[unique_e]
        ad = self.down_proj[unique_e]

        g = torch.bmm(padded, ag.transpose(1, 2))
        u = torch.bmm(padded, au.transpose(1, 2))
        h = F.silu(g) * u
        out_p = torch.bmm(h, ad.transpose(1, 2))

        out_sorted = out_p.reshape(n_act * max_c, H)[flat_idx]
        out_unsorted = torch.empty_like(out_sorted)
        out_unsorted[sort_idx] = out_sorted
        output = (out_unsorted * weights).reshape(T, N_ACTIVE, H).sum(dim=1)
        return output.view(B, S, H)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([MoELayer() for _ in range(NUM_LAYERS)])
        self.norm = nn.LayerNorm(HIDDEN)
    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)
        return self.norm(x)

pr(f"PyTorch {torch.__version__} | {DEVICE} | {DTYPE}")
pr(f"GPU: {torch.cuda.get_device_name()}")
pr(f"MoE: {NUM_EXPERTS} experts, {N_ACTIVE} active, {NUM_LAYERS} layers")
pr(f"Batch={BATCH}, Seq={SEQ}, tokens/step={BATCH*SEQ}")
pr()

# ─── Without compile ─────────────────────────────────────────────────
pr("=== WITHOUT torch.compile ===")
model = Model().to(device=DEVICE, dtype=DTYPE)
total_p = sum(p.numel() for p in model.parameters())
pr(f"Params: {total_p:,} ({total_p/1e9:.2f}B)")
model.train()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)

times = []
for step in range(8):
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
    tag = " (warmup)" if step < 2 else ""
    pr(f"  Step {step+1}: {elapsed:.2f}s  {tps:>7,.0f} tok/s{tag}")
    times.append((elapsed, tokens))

warm = times[2:]
no_compile_tps = sum(n for _, n in warm) / sum(t for t, _ in warm)
del model, optimizer

# ─── With compile ─────────────────────────────────────────────────────
pr("\n=== WITH torch.compile ===")
model = Model().to(device=DEVICE, dtype=DTYPE)
model.train()
model = torch.compile(model)
optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)

times = []
for step in range(10):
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
    tag = " (compile warmup)" if step < 3 else ""
    pr(f"  Step {step+1}: {elapsed:.2f}s  {tps:>7,.0f} tok/s{tag}")
    times.append((elapsed, tokens))

warm = times[3:]
compile_tps = sum(n for _, n in warm) / sum(t for t, _ in warm)

pr(f"\n{'='*55}")
pr(f"  Without torch.compile:  {no_compile_tps:>8,.0f} tok/s")
pr(f"  With torch.compile:     {compile_tps:>8,.0f} tok/s")
pr(f"  Speedup:                {compile_tps/no_compile_tps:.2f}x")
pr(f"{'='*55}")
for label, count in [("1M", 1e6), ("10M", 10e6), ("1B", 1e9), ("10B", 10e9), ("100B", 100e9)]:
    s = count / compile_tps
    if s < 60: t = f"{s:.0f}s"
    elif s < 3600: t = f"{s/60:.1f} min"
    elif s < 86400: t = f"{s/3600:.1f} hrs"
    elif s < 86400*365: t = f"{s/86400:.1f} days"
    else: t = f"{s/86400/365:.1f} years"
    pr(f"  {label:>5s} tokens: {t}")
