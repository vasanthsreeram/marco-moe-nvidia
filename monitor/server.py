#!/usr/bin/env python3
"""Training monitor — serves dashboard + JSON API by parsing the training log."""

import json
import re
import os
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

LOG_DIR = os.path.expanduser("~")

# Pretraining log format: Step  100/50000 loss=4.30 aux=3.50 lr=1.00e-04 8,500 tok/s 120.5M tokens VRAM=33.0GB 15.0 min
PRETRAIN_RE = re.compile(
    r"Step\s+(\d+)/(\d+)\s+loss=([\d.]+)\s+aux=([\d.]+)\s+lr=([\d.e+-]+)\s+"
    r"([\d,.]+)\s+tok/s\s+([\d.]+)M tokens\s+VRAM=([\d.]+)GB\s+([\d.]+)\s+min"
)

# SFT log format: Step   65/7713  epoch=1  loss=5.6702  aux=3.9902  lr=2.00e-05  VRAM=33.3GB  9.2min
SFT_RE = re.compile(
    r"Step\s+(\d+)/(\d+)\s+epoch=(\d+)\s+loss=([\d.]+)\s+aux=([\d.]+)\s+lr=([\d.e+-]+)\s+"
    r"VRAM=([\d.]+)GB\s+([\d.]+)min"
)


def parse_log():
    """Parse the most recent training log file (pretrain or SFT)."""
    # Find the most recently modified log file
    candidates = []
    sft_log = Path(LOG_DIR) / "sft.log"
    if sft_log.exists() and sft_log.stat().st_size > 0:
        candidates.append(sft_log)
    candidates.extend(sorted(Path(LOG_DIR).glob("train_v*.log")))

    if not candidates:
        return {"steps": [], "config": {}, "log_file": None}

    # Pick the most recently modified
    log_file = max(candidates, key=lambda p: p.stat().st_mtime)

    # Detect mode from filename
    if "sft" in log_file.name:
        mode = "sft"
    else:
        mode = "pretrain"

    steps = []
    config = {}

    with open(log_file) as f:
        for line in f:
            if mode == "sft":
                m = SFT_RE.search(line)
                if m:
                    steps.append({
                        "step": int(m.group(1)),
                        "max_steps": int(m.group(2)),
                        "epoch": int(m.group(3)),
                        "loss": float(m.group(4)),
                        "aux": float(m.group(5)),
                        "lr": float(m.group(6)),
                        "vram": float(m.group(7)),
                        "minutes": float(m.group(8)),
                        "tokens_m": 0,  # SFT doesn't log tokens
                    })
            else:
                m = PRETRAIN_RE.search(line)
                if m:
                    steps.append({
                        "step": int(m.group(1)),
                        "max_steps": int(m.group(2)),
                        "loss": float(m.group(3)),
                        "aux": float(m.group(4)),
                        "lr": float(m.group(5)),
                        "tps": float(m.group(6).replace(",", "")),
                        "tokens_m": float(m.group(7)),
                        "vram": float(m.group(8)),
                        "minutes": float(m.group(9)),
                    })

            # Config parsing (works for both formats)
            if "Seq length:" in line or "Max seq len:" in line:
                config["seq_len"] = int(line.split(":")[-1].strip())
            elif "Effective batch:" in line:
                config["eff_batch"] = int(line.split(":")[-1].strip())
            elif "LR:" in line and "lr=" not in line:
                config["lr"] = line.split(":")[-1].strip()
            elif "Micro batch:" in line:
                config["micro_batch"] = int(line.split(":")[-1].strip())
            elif "Grad accum:" in line:
                config["grad_accum"] = int(line.split(":")[-1].strip())
            elif "Tokens/step:" in line:
                config["tokens_per_step"] = line.split(":")[-1].strip()
            elif "Resuming from step" in line:
                config["resumed_from"] = line.strip()
            elif "GPU:" in line:
                config["gpu"] = line.split(":")[-1].strip()
            elif "Epochs:" in line:
                config["epochs"] = int(line.split(":")[-1].strip())
            elif "Aux weight:" in line:
                config["aux_weight"] = line.split(":")[-1].strip()
            elif "Warmup:" in line:
                config["warmup"] = int(line.split(":")[-1].strip())
            elif "Train samples:" in line:
                config["train_samples"] = int(line.split(":")[-1].strip())

    # Parse eval losses
    eval_losses = []
    with open(log_file) as f:
        for line in f:
            if "eval loss:" in line.lower() or "Eval loss:" in line:
                m2 = re.search(r"[Ee]val loss:\s*([\d.]+)", line)
                if m2:
                    eval_losses.append(float(m2.group(1)))

    config["mode"] = mode
    return {"steps": steps, "config": config, "log_file": str(log_file.name), "eval_losses": eval_losses}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path(__file__).parent), **kwargs)

    def do_GET(self):
        if self.path == "/api/data":
            data = parse_log()
            payload = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", len(payload))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(payload)
        else:
            super().do_GET()

    def log_message(self, format, *args):
        pass  # silence request logs


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"Monitor running at http://0.0.0.0:{port}")
    server.serve_forever()
