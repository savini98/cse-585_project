#!/usr/bin/env python3
"""Context/KV evaluation metrics (CLAUDE-context-kv.md), from the replay outputs of scripts/context_kv_eval.sh.

Per input run and arm: LLM time per cycle, cache hit rate, KV memory needed, plus arm 4's warm-up time and
the failed-answer count. Prints a table and writes <replay dir>/context_kv_metrics.csv.
  python scripts/context_kv_metrics.py                 # reads outputs/replay
  python scripts/context_kv_metrics.py <replay dir>
"""
import glob
import json
import os
import re
import sys

import pandas as pd

BYTES_PER_TOKEN = 57344  # Qwen2.5-7B: 28 layers x 2 (K, V) x 4 KV heads x 128 dims x 2 bytes
ARMS = {1: ("none", "stock"), 2: ("full", "stock"), 3: ("chunked", "stock"), 4: ("chunked", "ours")}

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "outputs", "replay")
rows = []
for d in sorted(glob.glob(os.path.join(root, "*_cacheon"))):
    m = re.match(r"(.+)_arm([1-4])_(none|full|chunked)_cacheon$", os.path.basename(d))
    if not m or ARMS[int(m[2])][0] != m[3] or not os.path.exists(os.path.join(d, "summary.json")):
        continue
    s = json.load(open(os.path.join(d, "summary.json")))
    c = pd.read_csv(os.path.join(d, "calls.csv"))
    tokens = (c.prompt_tokens.fillna(0) + c.completion_tokens.fillna(0)).groupby(c.cycle).sum().max()
    hit = s.get("srv_hit_rate")
    rows.append({"run": m[1], "counties": s["regions"], "cycles": s["cycles"], "arm": int(m[2]),
                 "context": ARMS[int(m[2])][0], "kv": ARMS[int(m[2])][1],
                 "llm_time_per_cycle_s": round(s["mean_llm_stage_s"], 2),
                 "cache_hit_rate": round(hit, 4) if hit is not None else None,
                 "kv_memory_needed_gb": round(tokens * BYTES_PER_TOKEN / 1e9, 2),
                 "warmup_s": round(s.get("prewarm_s") or 0, 1), "fallbacks": s["fallbacks"]})
if not rows:
    sys.exit(f"no replay outputs in {root}")
t = pd.DataFrame(rows).sort_values(["counties", "cycles", "run", "arm"])
t.to_csv(os.path.join(root, "context_kv_metrics.csv"), index=False)
print(t.to_string(index=False))
