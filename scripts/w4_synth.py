#!/usr/bin/env python3
"""W4 (CONTEXT_KV_PLAN.md §7.1): a synthetic periodic agent workload for the KV simulator, to check that
the eviction results do not depend on this simulation's prompts.

N conversations are each called once per cycle, in the same order every cycle. A call's prompt is a shared
system message (`shared` tokens), the conversation's history, a new user turn (`turn` tokens) and the
generation prompt; the reply is `reply` tokens. Token ids are random but fixed by the seed, and laid out as
Qwen's chat template lays them out, so the next prompt starts with the previous prompt and reply, as in
the real replays.

Context:
  full      the history grows by one turn per cycle
  chunked   when the history passes `chunk_turns` turns, the oldest half is folded into a summary message
            of `summary` tokens right after the system message (the next call then reuses only the system
            message: keep = 1)
The KV pool is `pool_ratio` x the largest working set of a cycle (all histories, shared prefix once).
Schedule: the same order every cycle (as in this runtime), or a new random order each cycle (`order
shuffle`), and/or only a share of the conversations called each cycle (`call_prob`).

Every configuration runs through scripts/kv_sim.simulate (vLLM's block cache) with LRU, ours, the oracle
and the approximations of the published policies. Output: outputs/kv_sim/w4.csv (tokens computed per
policy) and, with --plot, outputs/figures/fig_w4_synthetic.png.

    python scripts/w4_synth.py --jobs 6 --plot
"""
import argparse
import os
import random
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import pandas as pd                                   # noqa: E402

from kv_sim import prepare, simulate                  # noqa: E402
from runtime.kv.hints import IM_START, Hint, Planner  # noqa: E402

IM_END, NL, ASSISTANT = 151645, 198, 77091
POLICIES = ["lru", "pin", "mortis", "learned", "conv", "sched", "oracle"]
BASE = dict(regions=30, cycles=22, turn=150, reply=40, shared=300, context="full", pool_ratio=0.5,
            chunk_turns=4, summary=100, order="fixed", call_prob=1.0, seed=0)
SWEEPS = [
    ("pool", "pool 0.25x working set", dict(pool_ratio=0.25)),
    ("pool", "pool 0.5x (base)", dict()),
    ("pool", "pool 0.75x", dict(pool_ratio=0.75)),
    ("pool", "pool 1.0x", dict(pool_ratio=1.0)),
    ("turn", "turn 50 tokens", dict(turn=50)),
    ("turn", "turn 500 tokens", dict(turn=500)),
    ("shared", "no shared prefix", dict(shared=0)),
    ("shared", "shared prefix 2,000", dict(shared=2000)),
    ("regions", "10 regions", dict(regions=10)),
    ("regions", "100 regions", dict(regions=100)),
    ("chunked", "chunked, 2 turns", dict(context="chunked", chunk_turns=2)),
    ("chunked", "chunked, 4 turns", dict(context="chunked", chunk_turns=4)),
    ("chunked", "chunked, 8 turns", dict(context="chunked", chunk_turns=8)),
    ("chunked", "chunked, 8 turns, pool 0.25x", dict(context="chunked", chunk_turns=8, pool_ratio=0.25)),
    ("order", "shuffled order each cycle", dict(order="shuffle")),
    ("order", "70% of regions called per cycle", dict(call_prob=0.7)),
    ("order", "shuffled, 70% called", dict(order="shuffle", call_prob=0.7)),
    ("order", "shuffled, 70% called, chunked 4", dict(order="shuffle", call_prob=0.7, context="chunked")),
]


def build(p):
    """The request stream [(req, Hint)] of one configuration, its pool size and largest working set (tokens).
    order "shuffle": a new random call order every cycle; call_prob < 1: each conversation is called in a
    cycle with that probability (event-driven agents). The hints carry the planned position of each
    conversation's next actual call, as the runtime's schedule would."""
    rng = random.Random(p["seed"])
    orng = random.Random(p["seed"] + 1)                 # order and skips; token ids stay as without them

    def toks(n):
        return [rng.randrange(1000, 150000) for _ in range(n)]
    n, C = p["regions"], p["cycles"]
    orders = []
    for k in range(C):
        ro = list(range(n))
        if p.get("order", "fixed") == "shuffle":
            orng.shuffle(ro)
        if p.get("call_prob", 1.0) < 1.0:
            ro = [c for c in ro if orng.random() < p["call_prob"]]
        orders.append(ro)
    plan = Planner(n)
    pos = {(k, c): plan.seq(k, i) for k, ro in enumerate(orders) for i, c in enumerate(ro)}

    def next_call(k, c):
        return next((pos[(j, c)] for j in range(k + 1, C) if (j, c) in pos), -1)
    system = [IM_START] + toks(p["shared"]) + [IM_END, NL]
    turns = {c: [] for c in range(n)}               # each turn: user message + assistant reply, as tokens
    summary = {c: [] for c in range(n)}
    stream, working = [], []
    for k in range(C):
        ws = len(system)
        for c in orders[k]:
            user = [IM_START] + toks(p["turn"]) + [IM_END, NL]
            prompt = system + summary[c] + [t for tu in turns[c] for t in tu] + user + [IM_START, ASSISTANT, NL]
            out = toks(p["reply"] - 1) + [IM_END]
            turns[c].append(user + [IM_START, ASSISTANT, NL] + out + [NL])
            compact = p["context"] == "chunked" and len(turns[c]) > p["chunk_turns"]
            keep = 1 if compact else -1             # the next call reuses only the system message
            if compact:                             # fold the oldest half into a new summary message
                turns[c] = turns[c][len(turns[c]) // 2:]
                summary[c] = [IM_START] + toks(p["summary"]) + [IM_END, NL]
            req = {"cycle": k, "region": f"c{c}", "role": "gov", "prewarm": False, "prompt": prompt,
                   "output": out, "keep": keep}
            stream.append((req, Hint(f"c{c}", pos[(k, c)], next_call(k, c), keep)))
            ws += len(prompt) + len(out) - len(system)
        called = set(orders[k])
        ws += sum(len(summary[c]) + sum(map(len, turns[c])) for c in range(n) if c not in called)
        working.append(ws)
    longest = max(len(r["prompt"]) + len(r["output"]) for r, _ in stream)
    pool = max(int(p["pool_ratio"] * max(working)), 2 * longest + 256)
    return stream, pool, max(working)


def run_config(args):
    group, label, over = args
    p = {**BASE, **over}
    stream, pool, ws = build(p)
    hs = prepare(stream)
    rows = []
    for pol in POLICIES:
        res = simulate(stream, pol, pool, hashes=hs)
        rows.append({"group": group, "config": label, **p, "pool_tokens": pool, "working_set": ws,
                     "policy": pol, "prompt_tokens": res["prompt_tokens"], "computed_tokens": res["computed_tokens"],
                     "block_hit_rate": res["block_hit_rate"]})
    print(f"[w4] {label}: pool {pool:,} of working set {ws:,}; computed "
          + ", ".join(f"{r['policy']} {r['computed_tokens']:,}" for r in rows), flush=True)
    return rows


def plot(df, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import plot_context as pc
    plt = pc.plt
    piv = df.pivot_table(index="config", columns="policy", values="computed_tokens")
    rel = piv.div(piv["oracle"], axis=0)
    order = [lab for _, lab, _ in SWEEPS if lab in rel.index]
    groups = {lab: g for g, lab, _ in SWEEPS}
    rel = rel.loc[order]
    pols = ["lru", "pin", "mortis", "learned", "conv", "sched"]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rel) + 1.6))
    ys = list(range(len(rel)))[::-1]
    for j, pol in enumerate(pols):                  # dodge: policies that tie stay visible side by side
        dy = 0.3 - 0.12 * j
        ax.scatter(rel[pol], [y + dy for y in ys], s=26, color=pc.KV[pol], edgecolor=pc.SURFACE, linewidth=1,
                   zorder=3, label=pc.KV_LABEL[pol])
    ax.axvline(1.0, color=pc.INK2, lw=1, zorder=2)
    ax.annotate("oracle", (1.0, len(rel) - 0.35), xytext=(3, 0), textcoords="offset points", fontsize=8,
                color=pc.INK2)
    for i in range(1, len(order)):                  # thin rule between sweep groups
        if groups[order[i]] != groups[order[i - 1]]:
            ax.axhline(ys[i] + 0.5, color=pc.GRID, lw=1, zorder=1)
    ax.set_yticks(ys, rel.index)
    ax.set_ylim(-0.6, len(rel) - 0.2)
    ax.set_xlim(0.95, max(1.1, float(rel[pols].max().max())) * 1.05)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.set_xlabel("tokens computed relative to the oracle (1x = optimal)")
    ax.set_title("Synthetic workload (W4): one knob changed per row from the base\n"
                 "(30 regions, fixed order, full history, turn 150, shared prefix 300, pool 0.5x working set)",
                 fontsize=10)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=3, fontsize=8)
    pc._save(fig, os.path.basename(out_png))
    rel.round(4).to_csv(os.path.join(pc.OUT, "table_w4_synthetic.csv"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(REPO, "outputs", "kv_sim", "w4.csv"))
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--only", default="", help="config labels separated by ';' (default: all)")
    a = ap.parse_args()
    todo = [s for s in SWEEPS if not a.only or s[1] in a.only.split(";")]
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            rows = [r for rs in pool.imap_unordered(run_config, todo) for r in rs]
    else:
        rows = [r for s in todo for r in run_config(s)]
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    if a.plot:
        plot(df, "fig_w4_synthetic.png")


if __name__ == "__main__":
    main()
