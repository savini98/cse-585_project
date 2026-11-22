#!/usr/bin/env python3
"""Compare runtime runs: makespan, speedup vs sequential, utilisation, and whether the epidemic
outputs (decisions + world cases) are identical across strategies.

    python scripts/compare_runs.py outputs/runtime/sequential_strict_smoke outputs/runtime/fifo_strict_smoke
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pandas as pd                                    # noqa: E402
from runtime.metrics import epi_fingerprint            # noqa: E402

runs = [d for d in sys.argv[1:] if os.path.exists(os.path.join(d, "summary.json"))]
rows, fps = [], {}
for d in runs:
    s = json.load(open(os.path.join(d, "summary.json")))
    rows.append({"run": os.path.basename(d), "strategy": s["strategy"], "mode": s["mode"],
                 "total_s": round(s["total_s"], 1), "mean_cycle_s": round(s["mean_cycle_makespan_s"], 1),
                 "gpu_util": round(s["utilization"]["gpu"], 3), "cpu_util": round(s["utilization"]["cpu"], 3),
                 "peak_gpu_gb": round(s["peak_gpu_mem_gb_abm"], 2), "fallbacks": s["regional_fallbacks"]})
    fps[d] = epi_fingerprint(d, s["counties"])
df = pd.DataFrame(rows)
seq = df[df.strategy == "sequential"]["mean_cycle_s"]
if len(seq):
    df["speedup_vs_seq"] = (seq.iloc[0] / df["mean_cycle_s"]).round(2)
print(df.to_string(index=False))
ref = runs[0] if runs else None
for d in runs[1:]:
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
