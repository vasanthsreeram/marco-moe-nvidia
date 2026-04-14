# GPU Watchdog Kernel Panic on Apple Silicon

## What Happened

During MoE benchmark testing, the naive gather + batched matmul approach on MLX caused two full system crashes (kernel panics) on a Mac Studio M3 Ultra.

## Root Cause

The naive MoE dispatch creates a per-token gather of expert weights:

```python
# For each of K=4 active experts per token:
expert_weights = self.gate_proj[expert_indices]  # [T, expert_dim, hidden_size]
```

With T=2048 tokens (batch=4, seq=512), this creates a `[2048, 512, 640]` tensor — **2.68 GB** — for a single projection in a single layer. There are 3 projections per MoE layer (gate, up, down) and 18 layers. The total intermediate memory exceeds what the Metal GPU can handle.

## The Crash

The Metal GPU locked up processing these enormous tensors. The macOS GPU watchdog timer checks in periodically — when the GPU failed to respond for **93+ seconds**, the watchdog triggered a kernel panic and forced a reboot.

From the panic log (`/Library/Logs/DiagnosticReports/`):

```
panic(cpu 0 caller ...): GPU Watchdog timeout - Loss of connection to GPU
...
GPU had not serviced fence value in over 93.xxx seconds
```

## Symptoms

- System becomes unresponsive (mouse frozen, no keyboard input)
- Screen goes black
- Mac reboots with "Your computer restarted because of a problem" dialog
- Panic log shows GPU watchdog timeout

## Prevention

**Do not use per-token gather for MoE expert dispatch on Apple Silicon.** Use `mx.gather_mm` instead, which handles the batched expert computation in a single fused Metal kernel without creating enormous intermediate tensors.

```python
# Bad: creates [T, expert_dim, hidden_size] intermediate
weights = self.gate_proj[expert_indices]
output = mx.bmm(x, weights)

# Good: fused dispatch, no large intermediates
output = self.switch_mlp(x, expert_indices)  # uses mx.gather_mm internally
```

## Affected Hardware

Tested on M3 Ultra (60-core GPU, 96GB unified memory). The crash is likely reproducible on any Apple Silicon Mac with sufficient token count to create large gather tensors.
