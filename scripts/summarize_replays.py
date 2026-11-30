#!/usr/bin/env python3
"""Table of replay results (scripts/llm_replay.py output folders).

    python scripts/summarize_replays.py outputs/replay/c3_r30_*

hit_rate is from the per-request cached-token counts, when the server returns them. srv_hit_rate is
from the server's own prefix-cache counters (llm_metrics.jsonl), which every vLLM version keeps;
prefill_est = prompt tokens x (1 - srv_hit_rate) is the number of prompt tokens actually computed.
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from runtime.server_metrics import burst_hit_rate, load   # noqa: E402

rows = []
for d in sys.argv[1:]:
    p = os.path.join(d, "summary.json")
    if not os.path.exists(p):
        continue
    s = json.load(open(p))
    c = s.get("context", {})
    a = s.get("args", {})
    srv = burst_hit_rate(load(os.path.join(d, "llm_metrics.jsonl")))
    reported = s.get("cached_tokens_reported", True)
    rows.append({"replay": os.path.basename(d.rstrip("/")), "context": c.get("policy"),
                 "regions": s["regions"], "cycles": s["cycles"], "concurrency": a.get("concurrency"),
                 "mean_llm_stage_s": round(s["mean_llm_stage_s"], 2), "total_s": round(s["total_s"], 1),
                 "prompt_tok": s["prompt_tokens"],
                 "hit_rate": round(s["hit_rate"], 3) if (reported and s.get("hit_rate") is not None) else None,
                 "srv_hit_rate": None if srv is None else round(srv, 3),
                 "prefill_est": None if srv is None else int(round(s["prompt_tokens"] * (1 - srv))),
                 "max_prompt": s["max_prompt_tokens"], "compactions": c.get("compactions"),
                 "kv": s.get("kv_policy", "stock"), "order": a.get("burst_order"), "prewarm": s.get("prewarm", "off"),
                 "prewarm_tok": s.get("prewarm_prompt_tokens"), "prewarm_s": round(s.get("prewarm_s") or 0, 1),
                 "overflows": c.get("overflow_calls"), "fallbacks": s.get("fallbacks"),
                 "agree_vs_ref": s.get("agreement_vs_reference")})
if not rows:
    sys.exit("no replay summaries found")
df = pd.DataFrame(rows).sort_values(["regions", "cycles", "replay"])
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(df.to_string(index=False))
