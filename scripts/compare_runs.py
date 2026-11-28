#!/usr/bin/env python3
"""Compare runtime runs: makespan, speedup vs sequential, utilisation, LLM-stage cost, and whether the
epidemic outputs (decisions + world cases) are identical across strategies.

    python scripts/compare_runs.py outputs/runtime/sequential_strict_smoke outputs/runtime/fifo_strict_smoke

The first run is the reference. Runs with the same context policy must give identical epi outputs
(scheduling and prefix caching must not change results). Runs with a different context policy see
different prompts, so for them the share of (county, cycle) decisions equal to the reference is reported
instead (context consistency, CONTEXT_KV_PLAN.md §7.3).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pandas as pd                                    # noqa: E402
from runtime.metrics import epi_fingerprint            # noqa: E402


def decision_agreement(fp_a, fp_b):
    same = total = 0
    for f in fp_a:
        if f not in fp_b:
            continue
        for x, y in zip(fp_a[f]["decisions"], fp_b[f]["decisions"]):
            total += 1
            same += x == y
    return same / total if total else None


runs = [d for d in sys.argv[1:] if os.path.exists(os.path.join(d, "summary.json"))]
rows, fps, policy = [], {}, {}
for d in runs:
    s = json.load(open(os.path.join(d, "summary.json")))
    policy[d] = (s.get("context") or {}).get("policy", "none")
    rows.append({"run": os.path.basename(d), "strategy": s["strategy"], "mode": s["mode"], "context": policy[d],
                 "total_s": round(s["total_s"], 1), "mean_cycle_s": round(s["mean_cycle_makespan_s"], 1),
                 "llm_stage_s": round(s["mean_llm_stage_s"], 2) if s.get("mean_llm_stage_s") is not None else None,
                 "prompt_tok": s.get("llm_prompt_tokens"), "prefill_tok": s.get("llm_prefill_tokens"),
                 "hit_rate": (round(s["llm_token_hit_rate"], 3) if s.get("llm_token_hit_rate") is not None
                              else None),
                 "srv_hit_rate": (round(s["llm_server_hit_rate"], 3) if s.get("llm_server_hit_rate") is not None
                                  else None),
                 "gpu_util": round(s["utilization"]["gpu"], 3), "cpu_util": round(s["utilization"]["cpu"], 3),
                 "peak_gpu_gb": round(s["peak_gpu_mem_gb_abm"], 2), "fallbacks": s["regional_fallbacks"]})
    fps[d] = epi_fingerprint(d, s["counties"])
df = pd.DataFrame(rows)
seq = df[df.strategy == "sequential"]["mean_cycle_s"]
if len(seq):
    df["speedup_vs_seq"] = (seq.iloc[0] / df["mean_cycle_s"]).round(2)
ref = runs[0] if runs else None
if ref:
    df["agree_vs_ref"] = [decision_agreement(fps[ref], fps[d]) for d in runs]
print(df.to_string(index=False))
for d in runs[1:]:
    if policy[d] != policy[ref]:
        print(f"context differs ({policy[ref]} vs {policy[d]}): {os.path.basename(d)} agrees with "
              f"{os.path.basename(ref)} on {decision_agreement(fps[ref], fps[d]):.1%} of decisions")
        continue
    same = fps[d] == fps[ref]
    print(f"epi outputs identical {os.path.basename(ref)} vs {os.path.basename(d)}: {same}")
    if not same:
        for f in fps[ref]:
            if fps[ref][f] != fps[d][f]:
                print(f"  {f}: decisions {fps[ref][f]['decisions']} vs {fps[d][f]['decisions']}")
if runs:
    out = os.path.join(os.path.dirname(runs[0]), "comparison_" + "_".join(sorted({r["run"].split("_", 2)[-1] for r in rows})) + ".csv")
    df.to_csv(out, index=False)
    print("->", out)
