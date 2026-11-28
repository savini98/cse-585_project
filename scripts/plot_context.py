#!/usr/bin/env python3
"""Figures and result tables for the context / KV-cache study (CONTEXT_KV_PLAN.md §10.6).

Reads the local copies of the clarity3 results (outputs/replay_c3, outputs/directive_suite_c3,
outputs/runtime_c3) and the simulator grids (outputs/kv_sim/*.csv); writes PNG figures and CSV tables to
outputs/figures/. Missing inputs are skipped, so it can be re-run as results arrive.

Colours follow the entity in every figure (reference categorical palette, slots in validated order).
"""
import glob
import json
import os
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from runtime.server_metrics import burst_hit_rate, load, per_interval   # noqa: E402

OUT = os.path.join(REPO, "outputs", "figures")
REP = os.path.join(REPO, "outputs", "replay_c3")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
CTX = {"chunked": "#2a78d6", "full": "#eb6834", "window": "#1baf7a", "summary": "#eda100", "none": "#e87ba4",
       "stubbed": "#008300"}
CTX_LABEL = {"chunked": "chunked (ours)", "full": "full history", "window": "window (4 turns)",
             "summary": "rolling summary", "none": "no history", "stubbed": "stubbed (ContextRender-style)"}
KV = {"sched": "#2a78d6", "lru": "#eb6834", "conv": "#1baf7a", "learned": "#eda100", "pin": "#e87ba4",
      "mortis": "#008300", "oracle": INK2}
KV_LABEL = {"sched": "schedule-aware (ours)", "lru": "LRU (vLLM, SGLang)", "conv": "KVFlow-like",
            "learned": "CacheScout-like", "pin": "Continuum-like", "mortis": "Mortis-like", "oracle": "oracle (Belady)"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "lines.markersize": 6, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 150,
    "axes.axisbelow": True,
})


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), matplotlib.ticker.ScalarFormatter) and axis.get_scale() == "linear":
                axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if abs(v) >= 1000
                                                                         else f"{v:g}"))
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {name}")


def _end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK2)


def summary(d):
    p = os.path.join(d, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def replay_table():
    rows = []
    for d in sorted(glob.glob(os.path.join(REP, "*"))):
        s = summary(d)
        if not s:
            continue
        a, c = s["args"], s.get("context", {})
        name = os.path.basename(d)
        if s.get("srv_hit_rate") is None:          # older summaries: recompute from the /metrics snapshots
            s["srv_hit_rate"] = burst_hit_rate(load(os.path.join(d, "llm_metrics.jsonl")))
        rows.append({"replay": name, "context": c.get("policy"), "regions": s["regions"], "cycles": s["cycles"],
                     "pool": a.get("kv_pool_tokens"), "kv": s.get("kv_policy", "stock"),
                     "order": a.get("burst_order", "fifo"), "prewarm": s.get("prewarm", "off"),
                     "concurrency": a.get("concurrency", 1), "layout": c.get("layout", "turns"),
                     "bulletin": c.get("bulletin", "off"), "summarizer": c.get("summarizer"),
                     "total_s": s["total_s"], "llm_stage_s": s.get("sum_llm_stage_s", s["total_s"]),
                     "prompt_tokens": s["prompt_tokens"], "srv_hit_rate": s.get("srv_hit_rate"),
                     "computed_tokens": (s["prompt_tokens"] * (1 - s["srv_hit_rate"])
                                         if s.get("srv_hit_rate") is not None else None),
                     "max_prompt": s.get("max_prompt_tokens"), "compactions": c.get("compactions"),
                     "overflows": c.get("overflow_calls"), "prewarm_tokens": s.get("prewarm_prompt_tokens"),
                     "prewarm_s": s.get("prewarm_s"), "high": c.get("high"), "fallbacks": s.get("fallbacks")})
    return pd.DataFrame(rows)


def per_cycle_hits(d):
    iv = [x for x in per_interval(load(os.path.join(d, "llm_metrics.jsonl"))) if str(x["at"]).startswith("cycle")]
    return [x["hit_rate"] for x in iv]


# ------------------------------------------------------------------------------------------------------
def fig_cliff():
    """Per-cycle server hit rate at 30 regions, full pool: LRU vs schedule-aware eviction, full vs chunked."""
    runs = [("kvA_r30_stock_full_cacheon", "full history, LRU", KV["lru"], "-"),
            ("kvA_r30_sched_full_cacheon", "full history, ours", KV["sched"], "-"),
            ("kvA_r30_stock_chunked_cacheon", "chunked, LRU", KV["lru"], "--"),
            ("kvA_r30_sched_chunked_cacheon", "chunked, ours", KV["sched"], "--")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    series = []
    for name, label, col, ls in runs:
        d = os.path.join(REP, name)
        if summary(d):
            series.append([label, col, ls, per_cycle_hits(d)])
    # runs with the same per-cycle hit rates are drawn once, labelled as identical
    merged = []
    for lab, col, ls, h in series:
        twin = next((m for m in merged if m[2] == ls and len(m[3]) == len(h)
                     and max(abs(a - b) for a, b in zip(m[3], h)) < 1e-3), None)
        if twin:
            twin[0] = twin[0].split(",")[0] + ", LRU and ours identical"
            twin[1] = col
        else:
            merged.append([lab, col, ls, h])
    n = 0
    for label, col, ls, h in merged:
        ax.plot(range(len(h)), [100 * x for x in h], color=col, ls=ls, label=label, marker="o", ms=3)
        _end_label(ax, len(h) - 1, 100 * h[-1], label)
        n += 1
    if not n:
        plt.close(fig)
        return
    ax.set_xlabel("weekly cycle")
    ax.set_ylabel("prefix-cache hit rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("30 regions, 96k-token KV pool: LRU loses the cache once full histories exceed the pool")
    ax.legend(loc="lower left", ncol=2)
    _save(fig, "fig_cliff_r30.png")


def fig_context_policies(df):
    """Real server, stock LRU: tokens computed and LLM time per context policy (10 and 30 regions)."""
    sel = df[(df.kv == "stock") & (df.prewarm == "off") & (df.order == "fifo") & (df.concurrency == 1)
             & (df.layout == "turns") & (df.bulletin == "off") & (df.summarizer == "template") & (df.cycles == 22)
             & (df.replay.str.startswith("c3_r10c22fix") | df.replay.str.startswith("kvA_r30_stock")
                | df.replay.str.startswith("c3_r30c22fix") | df.replay.str.startswith("kvA_p32_stock_")
                # 30-region runs from before the input-rebuild fix: their timings are valid for the policies the
                # fix did not affect (CONTEXT_KV_PLAN.md §10.4); kvA_r30_stock_* replaces them when present
                | df.replay.isin(["c3_r30c22_full_cacheon", "c3_r30c22_summary_cacheon",
                                  "c3_r30c22_chunked_cacheon"]))]
    sel = sel.sort_values("replay")
    if sel.empty:
        return
    groups = [("10 regions, 96k pool", sel[(sel.regions == 10) & (sel.pool > 90000)]),
              ("10 regions, 32k pool", sel[(sel.regions == 10) & (sel.pool == 32000)]),
              ("30 regions, 96k pool", sel[(sel.regions == 30) & (sel.pool > 90000)])]
    groups = [(t, g.drop_duplicates("context", keep="last")) for t, g in groups if not g.empty]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.0 * len(groups), 3.4), sharey=False)
    axes = np.atleast_1d(axes)
    order = ["none", "full", "window", "summary", "stubbed", "chunked"]
    for ax, (title, g) in zip(axes, groups):
        g = g.set_index("context").reindex([o for o in order if o in set(g.context)])
        y = g.computed_tokens / 1e3
        ax.barh(range(len(g)), y, color=[CTX[c] for c in g.index], height=0.6)
        for i, (v, t) in enumerate(zip(y, g.llm_stage_s)):
            ax.annotate(f"{v:,.0f}k · {t:,.0f} s", (v, i), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
        ax.set_yticks(range(len(g)), [CTX_LABEL[c] for c in g.index])
        ax.set_title(title)
        ax.set_xlabel("prompt tokens computed (thousands)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, y.max() * 1.75)
    fig.suptitle("Context policies on the real server (stock LRU): tokens computed · total LLM time",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    _save(fig, "fig_context_policies.png")
    sel.to_csv(os.path.join(OUT, "table_context_policies.csv"), index=False)


def fig_sim_pool(grid_csv, trace, fname, title, at_pool=32000):
    """Simulator: left, tokens recomputed vs KV pool for LRU, Mortis-like, ours and the oracle; right, every
    policy at one pool size (bars, labelled), so policies that coincide are still visible."""
    if not os.path.exists(grid_csv):
        return
    d = pd.read_csv(grid_csv)
    d = d[d.replay.str.contains(trace) & (d.order == "fifo") & (d.prewarm == "off") & (d.servers == 1)]
    if d.empty:
        return
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.25, 1]})
    for pol in ["lru", "mortis", "sched", "oracle"]:
        x = d[d.policy == pol].sort_values("pool_tokens")
        if x.empty:
            continue
        ls = (0, (4, 3)) if pol == "oracle" else "-"
        ax.plot(x.pool_tokens / 1e3, x.computed_tokens / 1e3, color=KV[pol], ls=ls, marker="o" if pol != "oracle"
                else None, label=KV_LABEL[pol])
    ax.set_xlabel("KV pool (thousands of tokens)")
    ax.set_ylabel("prompt tokens recomputed (thousands)")
    ax.set_title("by pool size")
    ax.legend(loc="upper right")
    ax.set_ylim(bottom=0)
    pools = sorted(d.pool_tokens.unique())
    p = min(pools, key=lambda v: abs(v - at_pool))
    b = d[d.pool_tokens == p].set_index("policy")
    order = [k for k in ["lru", "pin", "mortis", "learned", "conv", "sched", "oracle",
                         "lru+host", "sched+host"] if k in b.index]
    y = b.loc[order, "computed_tokens"] / 1e3
    cols = [KV.get(k.split("+")[0], INK2) for k in order]
    bars = bx.barh(range(len(order)), y, color=cols, height=0.6)
    for bar, k in zip(bars, order):
        if "+host" in k:                       # same policy, plus a host tier: texture marks the variant
            bar.set_hatch("////")
            bar.set_edgecolor(SURFACE)
            bar.set_linewidth(0)
    for i, v in enumerate(y):
        bx.annotate(f"{v:,.0f}k", (v, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                    color=INK2)
    bx.set_yticks(range(len(order)), [KV_LABEL.get(k, k) if "+" not in k else
                                      KV_LABEL[k.split("+")[0]] + " + host tier" for k in order])
    bx.invert_yaxis()
    bx.grid(axis="y", visible=False)
    bx.set_xlim(0, y.max() * 1.25)
    bx.set_xlabel("prompt tokens recomputed (thousands)")
    bx.set_title(f"every policy at a {p / 1e3:.0f}k-token pool")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    _save(fig, fname)


def fig_chunk_sensitivity():
    """Simulated tokens recomputed against the chunked high mark: 10 regions at a 32k and a 96k pool, and
    100 regions at a 96k pool. Each point is a replay rebuilt with that mark from recorded replies."""
    panels = []
    p10 = os.path.join(REPO, "outputs", "kv_sim", "sens_chunk.csv")
    p100 = os.path.join(REPO, "outputs", "kv_sim", "sens_chunk_r100.csv")
    if os.path.exists(p10):
        d = pd.read_csv(p10)
        d = d[(d.prewarm == "off") & d.replay.str.startswith("chunk")]
        for pool, auto in ((32000, 914), (96496, 2757)):
            panels.append((d[d.pool_tokens == pool], f"10 regions, {pool / 1e3:.0f}k pool", auto))
    if os.path.exists(p100):
        d = pd.read_csv(p100)
        panels.append((d[(d.prewarm == "off") & (d.pool_tokens == 96496)], "100 regions, 96k pool", 283))
    panels = [(x.assign(H=x.replay.str.extract(r"_h(\d+)")[0].astype(int)), t, au) for x, t, au in panels
              if not x.empty]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.6))
    for ax, (d, title, auto) in zip(np.atleast_1d(axes), panels):
        for pol in ["lru", "sched", "oracle"]:
            x = d[d.policy == pol].sort_values("H")
            ls = (0, (4, 3)) if pol == "oracle" else "-"
            ax.plot(x.H, x.computed_tokens / 1e3, color=KV[pol], ls=ls, marker="o" if pol != "oracle" else None,
                    label=KV_LABEL[pol])
        ax.set_xscale("log")
        ticks = sorted(d.H.unique())
        ax.set_xticks(ticks, [f"{t / 1e3:.1f}k" if t >= 1000 else str(t) for t in ticks], fontsize=8)
        ax.minorticks_off()
        ax.set_title(title)
        ax.set_xlabel("chunked high mark (tokens)")
        ax.set_ylim(bottom=0)
        if auto:
            ax.axvline(auto, color=INK2, lw=0.8)
            ax.annotate("auto mark", (auto, 0.97), xycoords=("data", "axes fraction"), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, color=INK2, va="top")
    axs = np.atleast_1d(axes)
    axs[0].set_ylabel("prompt tokens recomputed (thousands)")
    if len(axs) > 1:
        axs[1].legend(loc="lower left", fontsize=8)
        axs[1].annotate("all three coincide", (0.03, 0.36), xycoords="axes fraction", ha="left", fontsize=8,
                        color=INK2)
    else:
        axs[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Chunk size, simulated: with schedule-aware eviction larger chunks pay off at 100 regions",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    _save(fig, "fig_chunk_sensitivity.png")


def _keep_current(a):
    """Accuracy of answering every directive with the region's current setting (no LLM): the null model."""
    a = a.sort_values(["region", "cycle"])
    ps = a.groupby("region").truth_school.shift(1)
    pw = a.groupby("region").truth_work.shift(1)
    return a.assign(correct=(ps == a.truth_school) & (pw == a.truth_work))[a.cycle > 0]


def fig_directive_suite():
    rows = []
    for d in glob.glob(os.path.join(REPO, "outputs", "directive_suite_c3", "*")):
        s = summary(d)
        if not s or not os.path.exists(os.path.join(d, "answers.csv")):
            continue
        a = pd.read_csv(os.path.join(d, "answers.csv"), dtype={"region": str})
        a["policy"] = s["context"]["policy"] + ("+llm" if s["context"]["summarizer"] == "llm" else "")
        a["history"] = s["history"]
        a["model"] = s["args"].get("model", "Qwen/Qwen2.5-7B-Instruct").split("/")[-1]
        a["run"] = os.path.basename(d)
        rows.append(a)
    if not rows:
        return
    df = pd.concat(rows)
    df.to_csv(os.path.join(OUT, "table_directive_suite_answers.csv"), index=False)
    t = df[df.history == "truth"]
    bins, labels = [-1, 0, 1, 2, 4, 8, 30], ["0", "1", "2", "3-4", "5-8", "9+"]
    t = t.assign(depth_bin=pd.cut(t.depth, bins, labels=labels))
    acc = t.groupby(["model", "policy", "depth_bin"], observed=True).correct.mean().unstack()
    acc.to_csv(os.path.join(OUT, "table_directive_accuracy_by_depth.csv"))
    ref = t[(t.model == "Qwen2.5-7B-Instruct") & (t.policy == "full")]
    null = _keep_current(ref).assign(depth_bin=lambda x: pd.cut(x.depth, bins, labels=labels))
    null_acc = null.groupby("depth_bin", observed=True).correct.mean()
    # overall table: accuracy, history-dependent accuracy (depth >= 2), and how often the answer = current setting
    tab = []
    for (m, pol), a in t.groupby(["model", "policy"]):
        a = a.sort_values(["region", "cycle"])
        ps, pw = a.groupby("region").truth_school.shift(1), a.groupby("region").truth_work.shift(1)
        h = a[(a.depth >= 2) & (a.cycle > 0)]
        keep = ((ps == a.ans_school) & (pw == a.ans_work))[(a.depth >= 2) & (a.cycle > 0)]
        tab.append({"model": m, "policy": pol, "accuracy": a.correct.mean(), "history_dependent": h.correct.mean(),
                    "answer_is_current_setting": keep.mean(), "n": len(a)})
    nl = _keep_current(ref)
    tab.append({"model": "(no LLM)", "policy": "keep current setting", "accuracy": nl.correct.mean(),
                "history_dependent": nl[nl.depth >= 2].correct.mean(), "answer_is_current_setting": 1.0, "n": len(nl)})
    tab = pd.DataFrame(tab)
    tab.to_csv(os.path.join(OUT, "table_directive_suite.csv"), index=False)
    print(tab.round(3).to_string(index=False))
    # history-dependent directives (depth >= 2) by style, against keeping the current setting
    hd = t[(t.depth >= 2) & (t.cycle > 0)]
    by_style = hd.groupby(["model", "policy", "style"]).correct.mean().unstack()
    nls = nl[nl.depth >= 2].groupby("style").correct.mean().rename(("(no LLM)", "keep current setting"))
    by_style = pd.concat([by_style, nls.to_frame().T])
    by_style["n_calls"] = None
    by_style.loc[:, "n_calls"] = [len(hd[(hd.model == m) & (hd.policy == p)]) if m != "(no LLM)" else
                                  len(nl[nl.depth >= 2]) for m, p in by_style.index]
    by_style.index.names = ["model", "policy"]
    by_style.to_csv(os.path.join(OUT, "table_directive_by_style.csv"))
    models = [m for m in ["Qwen2.5-1.5B-Instruct", "Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct-AWQ"]
              if m in acc.index.get_level_values(0)]
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models) + 0.6, 3.8), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for pol in ["none", "full", "window", "summary", "stubbed", "chunked"]:
            if (m, pol) not in acc.index:
                continue
            y = acc.loc[(m, pol)]
            ax.plot(range(len(y)), 100 * y.values, color=CTX[pol], marker="o", label=CTX_LABEL[pol])
        ax.plot(range(len(null_acc)), 100 * null_acc.values, color=INK2, ls=(0, (4, 3)), lw=1.5,
                label="keep current setting (no LLM)")
        ax.set_xticks(range(len(labels[:len(null_acc)])), labels[:len(null_acc)])
        ax.set_xlabel("weeks of history the directive refers to")
        ax.set_title(m.replace("-Instruct", "").replace("Qwen2.5-", "Qwen2.5 "))
        ax.set_ylim(0, 102)
    axes[0][0].set_ylabel("decisions correct (%)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.suptitle("History-dependent directives, teacher-forced (20 regions x 22 cycles)", x=0.01, ha="left",
                 fontsize=11, fontweight="semibold")
    fig.tight_layout()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8)
    _save(fig, "fig_directive_depth.png")


def fig_daily():
    """E8: 10 regions x 154 daily cycles, 96k pool, 4 calls in flight. (a) longest prompt, (b) LLM time per day."""
    runs = [("full", "kvE_daily_full_cacheon", CTX["full"], "-", "full history, LRU"),
            ("stubbed", "kvE_daily_stubbed_cacheon", CTX["stubbed"], "-", "stubbed, LRU"),
            ("chunked", "kvE_daily_chunked_cacheon", CTX["chunked"], "-", "chunked, LRU"),
            ("chunked", "kvE_daily_sched_warm_chunked_cacheon", CTX["chunked"], (0, (2, 1.5)),
             "chunked, ours + prewarm")]
    runs = [(p, os.path.join(REP, d), c, ls, lab) for p, d, c, ls, lab in runs if summary(os.path.join(REP, d))]
    if not runs:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    for pol, d, color, ls, lab in runs:
        c = pd.read_csv(os.path.join(d, "cycles.csv"))
        if "ours" not in lab:                  # same marks as chunked LRU, so the prompt lengths coincide
            a.plot(c.cycle, c.max_prompt_tokens, color=color, ls=ls, label=CTX_LABEL[pol])
        b.plot(c.cycle, c.llm_stage_s.rolling(7, min_periods=1).mean(), color=color, ls=ls, label=lab)
    a.axhline(8192, color=INK2, lw=1)
    a.annotate("context window (8,192 tokens)", (0, 8192), xytext=(2, 4),
               textcoords="offset points", fontsize=8, color=INK2)
    a.set_xlabel("day")
    a.set_ylabel("longest prompt (tokens)")
    a.set_title("(a) Longest prompt")
    a.set_ylim(0, 9000)
    a.legend(loc="center right")
    b.set_xlabel("day")
    b.set_ylabel("LLM stage per day (s, 7-day mean)")
    b.set_title("(b) LLM time per daily cycle")
    b.set_ylim(bottom=0)
    b.legend(loc="center right")
    fig.suptitle("Daily sync, 10 regions, 154 days: full history fills the context window by day 27",
                 x=0.06, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    _save(fig, "fig_daily_horizon.png")


def fig_concurrency(df):
    sel = df[df.replay.str.startswith("kvF_c")].sort_values("concurrency")
    if sel.empty:
        return
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(sel.concurrency, sel.llm_stage_s / sel.cycles, color=CTX["chunked"], marker="o")
    for _, r in sel.iterrows():
        ax.annotate(f"{r.llm_stage_s / r.cycles:.1f} s", (r.concurrency, r.llm_stage_s / r.cycles), xytext=(4, 4),
                    textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sel.concurrency, [str(int(c)) for c in sel.concurrency])
    ax.set_xlabel("LLM calls in flight")
    ax.set_ylabel("LLM stage per cycle (s)")
    ax.set_title("30 regions, chunked: batching the burst")
    ax.set_ylim(bottom=0)
    _save(fig, "fig_concurrency.png")


def time_model():
    p = os.path.join(REPO, "outputs", "kv_sim", "time_model.json")
    return json.load(open(p)) if os.path.exists(p) else None


def fig_regions_supported():
    """E6: simulated prefill seconds per cycle vs number of regions (96k pool, one call in flight)."""
    p = os.path.join(REPO, "outputs", "kv_sim", "scale.csv")
    tm = time_model()
    if not os.path.exists(p) or not tm:
        return
    d = pd.read_csv(p)
    d["ctx"] = d.replay.str.extract(r"^(\w+?)_n")[0]
    d["N"] = d.replay.str.extract(r"_n(\d+)")[0].astype(int)
    d["cycles"] = d.per_cycle_computed.apply(lambda x: len(eval(x)))
    d["prefill_s"] = d.computed_tokens * tm["s_per_prefill_token"] / d.cycles
    d["stage_s"] = (d.computed_tokens * tm["s_per_prefill_token"] + d.output_tokens * tm["s_per_output_token"]
                    + d.calls * tm["s_per_call"]) / d.cycles
    d.to_csv(os.path.join(OUT, "table_regions_supported.csv"), index=False)
    # regions supported: the largest N whose prompt computation per cycle stays within a target (linear
    # interpolation between the simulated N; ">100" when every simulated N fits)
    sup = []
    for (ctx, pol, warm), x in d.groupby(["ctx", "policy", "prewarm"]):
        x = x.sort_values("N")
        row = {"context": ctx, "eviction": pol, "prewarm": warm}
        for tgt in (5, 10, 20):
            ok = x[x.prefill_s <= tgt]
            if len(ok) == len(x):
                row[f"N_at_{tgt}s"] = ">100"
                continue
            if ok.empty:
                row[f"N_at_{tgt}s"] = "<10"
                continue
            i = x.index.get_loc(ok.index[-1])
            a, b = x.iloc[i], x.iloc[i + 1]
            row[f"N_at_{tgt}s"] = int(a.N + (tgt - a.prefill_s) * (b.N - a.N) / (b.prefill_s - a.prefill_s))
        sup.append(row)
    sup = pd.DataFrame(sup)
    sup.to_csv(os.path.join(OUT, "table_regions_supported_summary.csv"), index=False)
    print(sup.to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    combos = [("full", "lru", "off"), ("full", "sched", "budget"), ("chunked", "lru", "off"),
              ("chunked", "sched", "budget"), ("none", "lru", "off")]
    for ax, col, ttl in zip(axes, ["prefill_s", "stage_s"],
                            ["prompt computation per cycle (estimated)", "whole LLM stage per cycle, one call in flight"]):
        for ctx, pol, warm in combos:
            x = d[(d.ctx == ctx) & (d.policy == pol) & (d.prewarm == warm)].sort_values("N")
            if x.empty:
                continue
            ls = "-" if pol == "lru" else (0, (4, 2))
            lab = f"{CTX_LABEL[ctx]}, {'ours + prewarm' if pol == 'sched' else 'LRU'}"
            ax.plot(x.N, x[col], color=CTX[ctx], ls=ls, marker="o", label=lab)
        ax.set_xlabel("regions")
        ax.set_ylabel("seconds per cycle")
        ax.set_title(ttl)
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Regions supported on one RTX 3090 (96k-token pool), simulated with the fitted time model",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    _save(fig, "fig_regions_supported.png")


def table_e11(df):
    """E11 ablation at 10 regions, 32k-token pool (real server), plus simulator-only parts."""
    want = [("our method: chunked + schedule-aware eviction + prewarm", "kvA_p32_sched_warm_chunked_cacheon"),
            ("- prewarm", "kvA_p32_sched_chunked_cacheon"),
            ("- schedule-aware eviction (LRU)", "kvA_p32_stock_warm_chunked_cacheon"),
            ("- both (chunked, LRU)", "kvA_p32_stock_chunked_cacheon"),
            ("- chunking (full history, ours + prewarm)", "kvA_p32_sched_warm_full_cacheon"),
            ("- chunking and ours (full history, LRU)", "kvA_p32_stock_full_cacheon"),
            ("stubbed instead of chunked (ours)", "kvA_p32_sched_stubbed_cacheon"),
            ("no history at all", "kvA_p32_stock_none_cacheon")]
    rows = []
    for label, name in want:
        r = df[df.replay == name]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append({"variant": label, "replay": name, "llm_stage_s": round(r.llm_stage_s, 1),
                     "computed_tokens_k": round((r.computed_tokens or 0) / 1e3), "srv_hit_rate": r.srv_hit_rate,
                     "prewarm_tokens_k": round((r.prewarm_tokens or 0) / 1e3), "max_prompt": r.max_prompt})
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "table_e11_ablation.csv"), index=False)
        print(pd.DataFrame(rows).to_string(index=False))


def fig_pool_sweep(df):
    """E8: real server, 10 regions x 22 cycles, LLM time vs KV pool per context policy (stock LRU), and ours."""
    sel = df[(df.regions == 10) & (df.cycles == 22) & (df.prewarm == "off") & (df.order == "fifo")
             & (df.concurrency == 1) & (df.layout == "turns") & (df.bulletin == "off") & (df.summarizer == "template")
             & (df.replay.str.startswith(("kvA_p32_stock_", "kvC_b", "c3_r10c22fix_")))]
    sel = sel[sel.kv == "stock"]
    if sel.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for ctx in ["none", "full", "window", "summary", "stubbed", "chunked"]:
        x = sel[sel.context == ctx].sort_values("pool").drop_duplicates("pool", keep="last")
        if len(x) < 2:
            continue
        ax.plot(x.pool / 1e3, x.llm_stage_s, color=CTX[ctx], marker="o", label=CTX_LABEL[ctx])
    ours = df[df.replay.str.startswith(("kvA_p32_sched_warm_", "kvC_b")) & (df.kv == "sched")
              & (df.context == "chunked")].sort_values("pool")
    if len(ours) >= 2:
        ax.plot(ours.pool / 1e3, ours.llm_stage_s, color=CTX["chunked"], ls=(0, (4, 2)), marker="s",
                label="chunked + ours + prewarm")
    ax.set_xlabel("KV pool (thousands of tokens)")
    ax.set_ylabel("total LLM time, 22 cycles (s)")
    ax.set_title("KV pool sweep on the real server (10 regions, weekly cycles)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    _save(fig, "fig_pool_sweep.png")


def e2e_table():
    """E1/E9/E4 end to end (runtime on clarity3, county 01031)."""
    root = os.path.join(REPO, "outputs", "runtime_c3")
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        s = summary(d)
        if not s:
            continue
        hit = s.get("llm_server_hit_rate")
        cfg = s.get("config") or {}
        rows.append({"run": os.path.basename(d), "context": (s.get("context") or {}).get("policy", "none"),
                     "directive_style": cfg.get("directive_style", "explicit"), "cycles": s.get("cycles"),
                     "mean_cycle_s": round(s.get("mean_cycle_makespan_s"), 2),
                     "mean_llm_stage_s": s.get("mean_llm_stage_s"),
                     "llm_share_of_cycle": (s["mean_llm_stage_s"] / s["mean_cycle_makespan_s"]
                                            if s.get("mean_llm_stage_s") else None),
                     "llm_prompt_tokens": s.get("llm_prompt_tokens"), "srv_hit_rate": hit,
                     # vLLM 0.8.5 reports no cached tokens per request: computed = prompt x (1 - server hit rate)
                     "llm_computed_tokens": (round(s["llm_prompt_tokens"] * (1 - hit)) if hit is not None
                                             else s.get("llm_prompt_tokens")),
                     "peak_gpu_gb_abm": s.get("peak_gpu_mem_gb_abm"), "total_s": round(s.get("total_s"), 1)})
    if rows:
        t = pd.DataFrame(rows)
        t.to_csv(os.path.join(OUT, "table_end_to_end.csv"), index=False)
        print(t.to_string(index=False))


def fig_sim_validation():
    """The simulator against the server: per replay, simulated vs measured prefix-cache hit rate."""
    parts = []
    for p in sorted(glob.glob(os.path.join(REPO, "outputs", "kv_sim", "validate*.csv"))):
        parts.append(pd.read_csv(p))
    if not parts:
        return
    d = pd.concat(parts)
    d = d[(d.token_match >= 0.99) & d.measured_srv_hit.notna()].drop_duplicates("replay", keep="last")
    d["summarizer_calls"] = d.replay.str.contains("llmsum")
    d.to_csv(os.path.join(OUT, "table_sim_validation.csv"), index=False)
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 100], [0, 100], color=GRID, lw=1.2, zorder=1)
    for pol in ["lru", "sched", "conv"]:
        x = d[(d.policy == pol) & ~d.summarizer_calls]
        if x.empty:
            continue
        ax.scatter(100 * x.measured_srv_hit, 100 * x.block_hit_rate, s=36, color=KV[pol], edgecolor=SURFACE,
                   linewidth=1.5, zorder=3, label=f"{KV_LABEL[pol]} ({len(x)} run{'s' if len(x) > 1 else ''})")
    x = d[d.summarizer_calls]
    if not x.empty:
        ax.scatter(100 * x.measured_srv_hit, 100 * x.block_hit_rate, s=36, facecolor="none", edgecolor=INK2,
                   linewidth=1.2, zorder=3, label="LLM-summarizer runs\n(summary calls not traced)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("measured on vLLM (%)")
    ax.set_ylabel("simulated (%)")
    ax.set_title("Prefix-cache hit rate: simulator vs server")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, "fig_sim_validation.png")
    ok = d[~d.summarizer_calls]
    print(f"[plot] validation: {len(ok)} runs, max |sim - measured| = "
          f"{(ok.block_hit_rate - ok.measured_srv_hit).abs().max():.4f}, max per-cycle error "
          f"{ok.max_cycle_abs_err.max():.4f}")


def table_layout_bulletin(df):
    """E5 prompt layout and state bulletin, and the LLM summarizer, on the real server (stock LRU)."""
    rows = []
    for label, name in [("30 regions x 8 cycles, no history, bulletin off", "kvG_bul_off_none_cacheon"),
                        ("  bulletin first (shared prefix)", "kvG_bul_first_none_cacheon"),
                        ("  bulletin last", "kvG_bul_last_none_cacheon"),
                        ("  bulletin auto", "kvG_bul_auto_none_cacheon"),
                        ("30 regions x 8 cycles, chunked, bulletin off", "kvG_bul_off_chunked_cacheon"),
                        ("  bulletin first", "kvG_bul_first_chunked_cacheon"),
                        ("  bulletin last", "kvG_bul_last_chunked_cacheon"),
                        ("  bulletin auto", "kvG_bul_auto_chunked_cacheon"),
                        ("10 regions x 22 cycles, full history, turns layout", "c3_r10c22fix_full_cacheon"),
                        ("  inline layout (history in one message)", "kvG_inline_full_cacheon"),
                        ("10 regions x 22 cycles, chunked, template summary", "c3_r10c22fix_chunked_cacheon"),
                        ("  LLM summary", "kvG_llmsum_chunked_cacheon"),
                        ("10 regions x 22 cycles, rolling summary, template", "c3_r10c22fix_summary_cacheon"),
                        ("  LLM summary", "kvG_llmsum_summary_cacheon")]:
        r = df[df.replay == name]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append({"variant": label, "replay": name, "llm_stage_s": round(r.llm_stage_s, 1),
                     "prompt_tokens_k": round(r.prompt_tokens / 1e3), "srv_hit_rate": round(r.srv_hit_rate or 0, 3),
                     "computed_tokens_k": round((r.computed_tokens or 0) / 1e3)})
    if rows:
        t = pd.DataFrame(rows)
        t.to_csv(os.path.join(OUT, "table_layout_bulletin.csv"), index=False)
        print(t.to_string(index=False))


def table_real_policies(df):
    """RQ2 on the real server: eviction policy x context policy x pool (10 regions x 22 cycles), 30 and 100
    regions at the 96k pool."""
    sel = df[df.replay.str.startswith(("kvA_", "kvC_", "kvD_", "v_"))]
    cols = ["replay", "regions", "cycles", "context", "pool", "kv", "order", "prewarm", "concurrency", "llm_stage_s",
            "total_s", "prompt_tokens", "srv_hit_rate", "computed_tokens", "prewarm_tokens"]
    sel[cols].sort_values(["regions", "pool", "context", "kv", "prewarm"]).to_csv(
        os.path.join(OUT, "table_real_server_policies.csv"), index=False)


E10_MODELS = [("Qwen2.5-1.5B", {"none": "kvE10_1p5b_none_cacheon", "full": "kvE10_1p5b_full_cacheon",
                                "full_off": "kvE10_1p5b_full_cacheoff", "chunked": "kvE10_1p5b_chunked_cacheon"}),
              ("Qwen2.5-7B", {"none": "c3_r10c22fix_none_cacheon", "full": "c3_r10c22fix_full_cacheon",
                              "full_off": "c3_r10c22_full_cacheoff", "chunked": "c3_r10c22fix_chunked_cacheon"}),
              ("Qwen2.5-14B-AWQ", {"none": "kvE10_14b_none_cacheon", "full": "kvE10_14b_full_cacheon",
                                   "full_ours": "kvE10_14b_sched_full_cacheon",
                                   "full_off": "kvE10_14b_full_cacheoff", "chunked": "kvE10_14b_chunked_cacheon"})]
E10_CONFIGS = [("none", "no history"), ("full", "full history, cached"),
               ("full_ours", "full history, cached, schedule-aware eviction"), ("full_off", "full history, no cache"),
               ("chunked", "chunked, cached")]


def fig_model_size(df):
    """E10: LLM time per weekly cycle by model size, 10 regions x 22 cycles, one call in flight, LRU."""
    rows = []
    for model, runs in E10_MODELS:
        got = {k: df[df.replay == r].iloc[0] for k, r in runs.items() if (df.replay == r).any()}
        if not got:
            continue
        rate = None
        if "none" in got and "full_off" in got:     # prefill rate from the uncached and the stateless run
            n, f = got["none"], got["full_off"]
            n_comp = n.computed_tokens if pd.notna(n.computed_tokens) else n.prompt_tokens
            dt = f.llm_stage_s - n.llm_stage_s
            rate = (f.prompt_tokens - n_comp) / dt if dt > 0 else None
        for k, r in got.items():
            rows.append({"model": model, "config": k, "llm_stage_s": r.llm_stage_s,
                         "per_cycle_s": r.llm_stage_s / r.cycles, "srv_hit_rate": r.srv_hit_rate,
                         "prompt_tokens": r.prompt_tokens,
                         "computed_tokens": r.computed_tokens if pd.notna(r.computed_tokens) else r.prompt_tokens,
                         "max_prompt": r.max_prompt, "pool": r.pool, "high": r.high,
                         "prefill_tok_per_s": rate})
    if not rows:
        return
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "table_model_size.csv"), index=False)
    models = list(dict.fromkeys(t.model))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    w = 0.17
    have = {m: [c for c, _ in E10_CONFIGS if ((t.model == m) & (t.config == c)).any()] for m in models}
    for cfg, lab in E10_CONFIGS:
        xs, ys = [], []
        for i, m in enumerate(models):              # each model's bars centred on the configs it has
            r = t[(t.model == m) & (t.config == cfg)]
            if not r.empty:
                k, n = have[m].index(cfg), len(have[m])
                xs.append(i + (k - (n - 1) / 2) * (w + 0.02))
                ys.append(float(r.per_cycle_s.iloc[0]))
        if not xs:
            continue
        pol = "full" if cfg.startswith("full") else cfg
        if cfg == "full_off":
            ax.bar(xs, ys, width=w, facecolor=SURFACE, edgecolor=CTX[pol], hatch="////", linewidth=1.2, label=lab)
        elif cfg == "full_ours":
            ax.bar(xs, ys, width=w, facecolor=CTX[pol], edgecolor=SURFACE, hatch="...", linewidth=0, label=lab)
        else:
            ax.bar(xs, ys, width=w, color=CTX[pol], label=lab)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 2), textcoords="offset points", ha="center",
                        fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("LLM stage per weekly cycle (s)")
    ax.set_title("10 regions, one call in flight: LLM time by model size")
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.grid(axis="x", visible=False)
    _save(fig, "fig_model_size.png")


def main():
    df = replay_table()
    if not df.empty:
        os.makedirs(OUT, exist_ok=True)
        df.to_csv(os.path.join(OUT, "table_replays.csv"), index=False)
        fig_context_policies(df)
        fig_concurrency(df)
    fig_cliff()
    g = os.path.join(REPO, "outputs", "kv_sim", "grid_r10.csv")
    fig_sim_pool(g, "fix_full", "fig_sim_pool_full_r10.png",
                 "Simulated, 10 regions, full history: tokens recomputed vs KV pool")
    fig_sim_pool(g, "fix_chunked", "fig_sim_pool_chunked_r10.png",
                 "Simulated, 10 regions, chunked: tokens recomputed vs KV pool")
    g30 = os.path.join(REPO, "outputs", "kv_sim", "grid_r30.csv")
    fig_sim_pool(g30, "_full_", "fig_sim_pool_full_r30.png",
                 "Simulated, 30 regions, full history: tokens recomputed vs KV pool", at_pool=96496)
    fig_sim_pool(g30, "_chunked_", "fig_sim_pool_chunked_r30.png",
                 "Simulated, 30 regions, chunked: tokens recomputed vs KV pool", at_pool=48000)
    g100 = os.path.join(REPO, "outputs", "kv_sim", "grid_r100.csv")
    fig_sim_pool(g100, "_full_", "fig_sim_pool_full_r100.png",
                 "Simulated, 100 regions, full history: tokens recomputed vs KV pool", at_pool=192000)
    fig_sim_pool(g100, "_chunked_", "fig_sim_pool_chunked_r100.png",
                 "Simulated, 100 regions, chunked: tokens recomputed vs KV pool", at_pool=96496)
    fig_sim_validation()
    fig_chunk_sensitivity()
    fig_directive_suite()
    fig_daily()
    fig_regions_supported()
    if not df.empty:
        fig_pool_sweep(df)
        table_e11(df)
        table_layout_bulletin(df)
        table_real_policies(df)
        fig_model_size(df)
    e2e_table()


if __name__ == "__main__":
    main()
