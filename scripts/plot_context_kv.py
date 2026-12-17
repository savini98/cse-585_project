#!/usr/bin/env python3
"""Context/KV ablation plots (CLAUDE-context-kv.md metrics) from the 2-GPU replays.

Reads <replay dir>/context_kv_metrics.csv (scripts/context_kv_metrics.py) and each run's cycles.csv, copies the
results into <out>, and draws one figure per metric and ablation (horizon: 10 counties, 28/56/84 days; counties:
10/15/20, 28 days): two panels in a row, FIFO-strict input left and Cycleplan input right, one line per arm.
  python scripts/plot_context_kv.py [replay dir] [out dir]      # defaults: outputs/replay_2gpu plots/context_kv
"""
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "outputs/replay_2gpu"
out = sys.argv[2] if len(sys.argv) > 2 else "plots/context_kv"
os.makedirs(out, exist_ok=True)

ARM_LABEL = {1: "none, stock vLLM", 2: "full, stock vLLM", 3: "chunked, stock vLLM", 4: "chunked, ours"}
ARM_COLOR = {1: "0.7", 2: "0.45", 3: "#1f77b4", 4: "#2ca02c"}
INPUT = {"fifo": "Baseline (FIFO)", "cycleplan": "Cycleplan"}
METRICS = [("llm_time_per_cycle_s", "LLM time per cycle (s)", "llm_time"),
           ("cache_hit_rate", "cache hit rate (%)", "hit_rate"),
           ("kv_memory_needed_gb", "KV memory needed (GB)", "kv_memory")]

t = pd.read_csv(os.path.join(root, "context_kv_metrics.csv"))
assert (t.fallbacks == 0).all(), "an arm has fallbacks; it does not count"
t["input"] = t.run.str.split("_").str[0]
INPUT = {k: v for k, v in INPUT.items() if k in set(t.input)}  # one panel per kind of input run present
t["days"] = t.cycles * 7
t["cache_hit_rate"] *= 100

# results: metrics table + per-cycle table of every run and arm
t.drop(columns="input").to_csv(os.path.join(out, "context_kv_metrics.csv"), index=False)
per_cycle = []
for d in sorted(os.listdir(root)):
    f = os.path.join(root, d, "cycles.csv")
    if d.endswith("_cacheon") and os.path.exists(f):
        c = pd.read_csv(f)
        c.insert(0, "run_arm", d)
        per_cycle.append(c)
pd.concat(per_cycle).to_csv(os.path.join(out, "context_kv_per_cycle.csv"), index=False)
shutil.copy(os.path.join(os.path.dirname(__file__), "..", "CLAUDE-context-kv.md"), os.path.join(out, "PLAN.md"))

ABL = {"horizon": (t[t.counties == 10], "days", "horizon (days)"),
       "counties": (t[t.cycles == 4], "counties", "counties")}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=160)
    plt.close(fig)


for abl, (d, x, xlabel) in ABL.items():
    for col, ylabel, stem in METRICS + [("warmup_s", "warm-up time (s)", "warmup")]:
        arms = [4] if stem == "warmup" else range(1, 5)  # warm-up exists only for arm 4 (between cycles)
        fig, axes = plt.subplots(1, len(INPUT), figsize=(4.5 * len(INPUT), 3.6), sharey=True, squeeze=False)
        axes = axes[0]
        for ax, (inp, inp_label) in zip(axes, INPUT.items()):
            di = d[d.input == inp]
            for arm in arms:
                a = di[di.arm == arm].sort_values(x)
                ax.plot(a[x], a[col], marker="o", ms=4, lw=1.2, color=ARM_COLOR[arm], label=ARM_LABEL[arm])
            ax.set_xticks(sorted(di[x].unique()))
            ax.set_xlabel(xlabel)
            ax.set_title(inp_label)
        # y from 0 to above the highest point of either panel (setting it per panel froze the top at the left
        # panel's data, which clipped the right panel)
        for ax in axes:
            ax.relim()
            ax.autoscale_view()
        axes[0].set_ylim(bottom=0)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(fontsize=7, frameon=False, loc="lower right")
        save(fig, f"{stem}_{abl}.png")

# poster: hit rate vs horizon, Cycleplan input only, arms named as on the poster
POSTER_LABEL = {4: "EpiRuntime (ours)\ncache-sized history + schedule-aware eviction",
                3: "Cache-sized history\nstock vLLM eviction",
                1: "No history\nstock vLLM eviction",
                2: "Full history\nstock vLLM eviction"}
d, x, xlabel = ABL["horizon"]
di = d[d.input == "cycleplan"]
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for arm in POSTER_LABEL:
    a = di[di.arm == arm].sort_values(x)
    ax.plot(a[x], a["cache_hit_rate"], marker="o", ms=4, lw=1.2, color=ARM_COLOR[arm], label=POSTER_LABEL[arm])
ax.set_xticks(sorted(di[x].unique()))
ax.set_xlabel(xlabel, fontsize=12)
ax.set_ylim(0, 100)
ax.tick_params(labelsize=12)
ax.set_ylabel("hit rate (%)", fontsize=12)
ax.set_title("KV cache hit rate")
ax.legend(fontsize=9, frameon=False, loc="lower center", ncol=2)
save(fig, "hit_rate_horizon_cycleplan.png")

print(f"wrote {out}:", ", ".join(sorted(os.listdir(out))))
