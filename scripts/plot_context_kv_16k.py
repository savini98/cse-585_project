#!/usr/bin/env python3
"""Memory-short run (CLAUDE-context-kv.md): per-week figures of the 12-week runs, 32k vs 16k tokens per server.

Draws each week's cache hit rate and LLM time: rows = input run (Baseline FIFO, Cycleplan), columns =
32k (the main runs, plots/context_kv/context_kv_per_cycle.csv) and 16k (outputs/replay_2gpu_16k), one line per arm.
Also copies the 16k metrics table (scripts/context_kv_metrics.py) and per-week table into <out>.
  python scripts/plot_context_kv_16k.py [16k replay dir] [32k per-cycle csv] [out dir]
  defaults: outputs/replay_2gpu_16k plots/context_kv/context_kv_per_cycle.csv plots/context_kv_16k
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "outputs/replay_2gpu_16k"
ref = sys.argv[2] if len(sys.argv) > 2 else "plots/context_kv/context_kv_per_cycle.csv"
out = sys.argv[3] if len(sys.argv) > 3 else "plots/context_kv_16k"
os.makedirs(out, exist_ok=True)

ARM_LABEL = {1: "none, stock vLLM", 2: "full, stock vLLM", 3: "chunked, stock vLLM", 4: "chunked, ours"}
ARM_COLOR = {1: "0.7", 2: "0.45", 3: "#1f77b4", 4: "#2ca02c"}       # as scripts/plot_context_kv.py
INPUT = {"fifo_strict_p10h84": "Baseline (FIFO)", "cycleplan_pipelined_p10h84": "Cycleplan"}
NAME = re.compile(r"(.+)_arm([1-4])_(none|full|chunked)_cacheon$")

# per-week rows of both memory sizes: run, arm, week, hit rate (server counters), LLM time
per_week = []
ref_t = pd.read_csv(ref)
for run_arm, c in ref_t.groupby("run_arm"):
    per_week.append(c.assign(run_arm=run_arm, memory="32k"))
for d in sorted(os.listdir(root)):
    f = os.path.join(root, d, "cycles.csv")
    if NAME.match(d) and os.path.exists(f):
        per_week.append(pd.read_csv(f).assign(run_arm=d, memory="16k"))
t = pd.concat(per_week, ignore_index=True)
m = t.run_arm.str.extract(NAME)
t["run"], t["arm"] = m[0], pd.to_numeric(m[1])
t = t[t.run.isin(list(INPUT))]
if not (t.memory == "16k").any():
    sys.exit(f"no 16k replay outputs of {', '.join(INPUT)} in {root}")
t["week"] = t.cycle + 1
t["cache_hit_rate"] = 100 * t.srv_hit_rate.fillna(t.hit_rate)
t[["memory", "run", "arm", "week", "llm_stage_s", "cache_hit_rate", "prompt_tokens", "compactions_total"]] \
    .sort_values(["memory", "run", "arm", "week"]).to_csv(os.path.join(out, "per_week.csv"), index=False)
if os.path.exists(os.path.join(root, "context_kv_metrics.csv")):
    pd.read_csv(os.path.join(root, "context_kv_metrics.csv")).to_csv(
        os.path.join(out, "context_kv_metrics_16k.csv"), index=False)

for col, ylabel, stem in [("cache_hit_rate", "cache hit rate (%)", "hit_rate_weekly"),
                          ("llm_stage_s", "LLM time per cycle (s)", "llm_time_weekly")]:
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, sharey=True)
    for i, (run, run_label) in enumerate(INPUT.items()):
        for j, mem in enumerate(["32k", "16k"]):
            ax = axes[i, j]
            for arm in range(1, 5):
                a = t[(t.run == run) & (t.arm == arm) & (t.memory == mem)].sort_values("week")
                ax.plot(a.week, a[col], marker="o", ms=3, lw=1.2, color=ARM_COLOR[arm], label=ARM_LABEL[arm])
            ax.set_title(f"{run_label}, {mem} tokens per server", fontsize=9)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", lw=0.4, color="0.9")
        axes[i, 0].set_ylabel(ylabel)
    for ax in axes[1]:
        ax.set_xlabel("week")
        ax.set_xticks(range(1, int(t.week.max()) + 1))
    axes[0, 1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"{stem}.png"), dpi=160)
    plt.close(fig)

print(f"wrote {out}:", ", ".join(sorted(os.listdir(out))))
