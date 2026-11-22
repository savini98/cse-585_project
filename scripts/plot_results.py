"""Aggregate one runtime run folder into tables + figures under <run_dir>/results/.

Usage:
    .venv/bin/python scripts/plot_results.py baselines/fifo_strict_10cty_w30

Reads only the raw run outputs (trace.csv, summary.json, run_config.json, decisions_/epi_/stages_<fips>);
never modifies them. Works for strict and pipelined runs (stage spans may overlap in pipelined mode).
"""
import argparse
import ast
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KINDS = ["GOV_FORECAST", "GOV_DIRECTIVE", "REGIONAL", "SIM"]
KIND_LABEL = {"GOV_FORECAST": "Gov. forecast", "GOV_DIRECTIVE": "Gov. directive",
              "REGIONAL": "Regional LLM", "SIM": "World sim (CPU)"}
COLORS = {"GOV_FORECAST": "#1f77b4", "GOV_DIRECTIVE": "#9467bd", "REGIONAL": "#ff7f0e", "SIM": "#2ca02c"}
CF_LABEL = {1: "all open", 2: "school closed", 3: "work closed", 4: "all closed"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def county_names():
    """NAMES dict from run_runtime.py without importing it (avoids torch)."""
    try:
        src = open(os.path.join(ROOT, "run_runtime.py")).read()
        m = re.search(r"^NAMES\s*=\s*(\{.*?\})", src, re.S | re.M)
        return ast.literal_eval(m.group(1)) if m else {}
    except Exception:
        return {}


def load(run):
    tr = pd.read_csv(os.path.join(run, "trace.csv"), dtype={"county": str})
    tr["dur"] = tr["end"] - tr["start"]
    tr["wait"] = tr["start"] - tr["ready"]
    summ = json.load(open(os.path.join(run, "summary.json")))
    fips = [str(f) for f in summ["counties"]]
    dec, epi, stg = {}, {}, {}
    for f in fips:
        dec[f] = json.load(open(os.path.join(run, f"decisions_{f}.json")))
        epi[f] = pd.read_csv(os.path.join(run, f"epi_{f}.csv"))
        stg[f] = pd.read_csv(os.path.join(run, f"stages_{f}.csv"))
    return tr, summ, fips, dec, epi, stg


def busy_in(tr, res, a, b):
    """Busy seconds of resource type `res` clipped to the window [a, b]."""
    s = tr[tr.resource == res]
    return float((np.minimum(s["end"], b) - np.maximum(s["start"], a)).clip(lower=0).sum())


def per_cycle(tr, summ):
    n_gpu, n_cpu = summ["gpus"], summ["cpu_workers"]
    rows, prev = [], 0.0
    for k in sorted(tr.cycle.unique()):
        sub = tr[tr.cycle == k]
        end = sub[sub.kind == "SIM"]["end"].max()
        row = {"cycle": int(k), "start_s": prev, "end_s": end, "makespan_s": end - prev}
        for kind in KINDS:
            s = sub[sub.kind == kind]
            row[f"{kind}_first_start_s"] = s["start"].min()
            row[f"{kind}_last_end_s"] = s["end"].max()
            row[f"{kind}_span_s"] = s["end"].max() - s["start"].min()
            row[f"{kind}_busy_s"] = s["dur"].sum()
        row["gpu_util"] = busy_in(tr, "gpu", prev, end) / ((end - prev) * n_gpu)
        row["cpu_util"] = busy_in(tr, "cpu", prev, end) / ((end - prev) * n_cpu)
        rows.append(row)
        prev = end
    return pd.DataFrame(rows)


def write_tables(run, out, tr, summ, fips, dec, stg, names, cyc):
    n_agents = {f: int(round(stg[f].iloc[0][["S", "E", "I", "R", "V"]].sum())) for f in fips}

    sim = tr[tr.kind == "SIM"]
    lb = [max(sim[sim.cycle == k]["dur"].max(), sim[sim.cycle == k]["dur"].sum() / summ["cpu_workers"])
          for k in sorted(sim.cycle.unique())]
    metrics = {
        "run": os.path.basename(os.path.normpath(run)), "strategy": summ["strategy"], "mode": summ["mode"],
        "n_counties": len(fips), "n_worlds": summ.get("n_worlds"), "cycles": summ["cycles"],
        "gpus": summ["gpus"], "cpu_workers": summ["cpu_workers"],
        "mean_cycle_makespan_s": summ["mean_cycle_makespan_s"], "total_s": summ["total_s"],
        "gpu_util": summ["utilization"]["gpu"], "cpu_util": summ["utilization"]["cpu"],
        "mean_forecast_span_s": cyc["GOV_FORECAST_span_s"].mean(),
        "mean_sim_span_s": cyc["SIM_span_s"].mean(),
        "mean_sim_span_lower_bound_s": float(np.mean(lb)),
        "forecast_wait_mean_s": tr[tr.kind == "GOV_FORECAST"]["wait"].mean(),
        "forecast_wait_max_s": tr[tr.kind == "GOV_FORECAST"]["wait"].max(),
        "sim_wait_mean_s": sim["wait"].mean(), "sim_wait_max_s": sim["wait"].max(),
        "peak_gpu_mem_gb_abm": summ["peak_gpu_mem_gb_abm"],
        "llm_prompt_tokens": summ["llm_prompt_tokens"], "llm_completion_tokens": summ["llm_completion_tokens"],
        "regional_fallbacks": summ["regional_fallbacks"], "decision_consistency": summ["decision_consistency"],
    }
    pd.DataFrame([metrics]).round(4).to_csv(os.path.join(out, "metrics.csv"), index=False)
    cyc.round(3).to_csv(os.path.join(out, "per_cycle.csv"), index=False)

    bk = tr.groupby("kind").agg(n=("dur", "size"), mean_dur_s=("dur", "mean"), max_dur_s=("dur", "max"),
                                total_dur_s=("dur", "sum"), mean_wait_s=("wait", "mean"),
                                max_wait_s=("wait", "max")).reindex(KINDS)
    bk.round(3).to_csv(os.path.join(out, "by_kind.csv"))

    rows = []
    for f in fips:
        r = {"fips": f, "name": names.get(f, ""), "agents": n_agents[f]}
        for kind in KINDS:
            s = tr[(tr.kind == kind) & (tr.county == f)]
            r[f"{kind}_mean_dur_s"] = s["dur"].mean()
            r[f"{kind}_mean_wait_s"] = s["wait"].mean()
        rows.append(r)
    pc = pd.DataFrame(rows).sort_values("agents")
    pc.round(3).to_csv(os.path.join(out, "per_county.csv"), index=False)

    drows = [{"fips": f, "name": names.get(f, ""), "cycle": d["cycle"], "t": d["t"],
              "school_closed": d["school_closed"], "work_closed": d["work_closed"],
              "rule_cf": d["rule_cf"], "agent_cf": d["agent_cf"], "consistent": d["consistent"],
              "fallback": d["fallback"], **{f"cf{k}_cases_per100k_14d": v for k, v in d["cf_totals"].items()}}
             for f in fips for d in dec[f]]
    pd.DataFrame(drows).to_csv(os.path.join(out, "decisions.csv"), index=False)
    return n_agents, pc


def write_fingerprint(out, fips, dec, epi):
    fp = {f: {"decisions": [[d["school_closed"], d["work_closed"]] for d in dec[f]],
              "cases": np.round(epi[f]["cases"].values, 4).tolist()} for f in fips}
    json.dump(fp, open(os.path.join(out, "epi_fingerprint.json"), "w"), indent=1)


def fig_gantt(out, tr, cyc):
    workers = sorted(tr.worker.unique(), key=lambda w: (not w.startswith("gpu"), w))
    y = {w: i for i, w in enumerate(workers)}
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(workers) + 1.6))
    for kind in KINDS:
        s = tr[tr.kind == kind]
        ax.barh([y[w] for w in s.worker], s["dur"], left=s["start"], height=0.7,
                color=COLORS[kind], edgecolor="white", linewidth=0.3, label=KIND_LABEL[kind])
    for e in cyc["end_s"]:
        ax.axvline(e, color="k", ls="--", lw=0.8)
    ax.set_yticks(range(len(workers)))
    ax.set_yticklabels(workers)
    ax.invert_yaxis()
    ax.set_xlabel("wall time (s)")
    ax.set_title("Task timeline per worker (dashed = cycle barrier)")
    ax.legend(loc="lower right", fontsize=7, ncol=4, frameon=False, bbox_to_anchor=(1, 1.06))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_gantt.png"), dpi=160)
    plt.close(fig)


def fig_makespan_stages(out, cyc):
    """Per cycle: time from barrier to forecast-stage end, then to regional end, then to SIM end."""
    c = cyc.copy()
    fc = c["GOV_FORECAST_last_end_s"] - c["start_s"]
    llm = c[["GOV_DIRECTIVE_last_end_s", "REGIONAL_last_end_s"]].max(axis=1) - c["GOV_FORECAST_last_end_s"]
    sim = c["end_s"] - c[["GOV_DIRECTIVE_last_end_s", "REGIONAL_last_end_s"]].max(axis=1)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    x = c["cycle"]
    ax.bar(x, fc, color=COLORS["GOV_FORECAST"], label="forecast stage")
    ax.bar(x, llm, bottom=fc, color=COLORS["REGIONAL"], label="directive + regional")
    ax.bar(x, sim, bottom=fc + llm, color=COLORS["SIM"], label="world-sim stage")
    for xi, m in zip(x, c["makespan_s"]):
        ax.text(xi, m + 3, f"{m:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xlabel("cycle")
    ax.set_ylabel("seconds")
    ax.set_title(f"Cycle makespan by stage (mean {c['makespan_s'].mean():.1f} s)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_makespan_stages.png"), dpi=160)
    plt.close(fig)


def fig_util(out, cyc):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    x = cyc["cycle"].values
    ax.bar(x - 0.18, cyc["gpu_util"], 0.36, color=COLORS["GOV_FORECAST"], label="GPU")
    ax.bar(x + 0.18, cyc["cpu_util"], 0.36, color=COLORS["SIM"], label="CPU")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xlabel("cycle")
    ax.set_ylabel("utilisation (busy / capacity)")
    ax.set_title("Resource utilisation per cycle")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_utilisation.png"), dpi=160)
    plt.close(fig)


def fig_wait(out, tr):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    data = [tr[tr.kind == k]["wait"].values for k in KINDS]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False)
    for patch, k in zip(bp["boxes"], KINDS):
        patch.set_facecolor(COLORS[k])
        patch.set_alpha(0.5)
    rng = np.random.default_rng(0)
    for i, d in enumerate(data, 1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=6, color="k", alpha=0.6)
    ax.set_xticks(range(1, len(KINDS) + 1))
    ax.set_xticklabels([KIND_LABEL[k] for k in KINDS], fontsize=8)
    ax.set_ylabel("queue wait = start − ready (s)")
    ax.set_title("Queue wait by task kind")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_queue_wait.png"), dpi=160)
    plt.close(fig)


def fig_duration_vs_size(out, tr, n_agents):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for kind in ("GOV_FORECAST", "SIM"):
        s = tr[tr.kind == kind]
        ax.scatter(s["county"].map(n_agents) / 1e3, s["dur"], s=14, color=COLORS[kind],
                   alpha=0.75, label=KIND_LABEL[kind])
    ax.set_xlabel("county agents (thousands)")
    ax.set_ylabel("task duration (s)")
    ax.set_title("Task duration vs county size (all cycles)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig5_duration_vs_size.png"), dpi=160)
    plt.close(fig)


def fig_epi(out, fips, dec, epi, n_agents, names, period):
    order = sorted(fips, key=lambda f: n_agents[f])
    nc = 5
    nr = int(np.ceil(len(order) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.1 * nr), squeeze=False)
    shade = {(True, True): "#d62728", (True, False): "#ffbb78", (False, True): "#c5b0d5"}
    for ax, f in zip(axes.flat, order):
        e = epi[f]
        per100k = 1e5 / n_agents[f]
        m = e["cases"] * per100k
        sd = (e["cases_sd"].fillna(0) if "cases_sd" in e else 0 * e["cases"]) * per100k
        for d in dec[f]:
            key = (d["school_closed"], d["work_closed"])
            if key in shade:
                ax.axvspan(d["t"], d["t"] + period, color=shade[key], alpha=0.25, lw=0)
        ax.fill_between(e["day"], m - sd, m + sd, color="k", alpha=0.15, lw=0)
        ax.plot(e["day"], m, color="k", lw=1)
        ax.set_title(f"{f} {names.get(f, '').replace(' County', '')}", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(order):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("cases /100k/day", fontsize=7)
    for ax in axes[-1, :]:
        ax.set_xlabel("day", fontsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.4) for c in shade.values()]
    fig.legend(handles, ["all closed", "school closed", "work closed"], loc="upper right",
               fontsize=7, frameon=False, ncol=3)
    fig.suptitle("World cases (mean ± sd over worlds) and closure decisions", fontsize=9, x=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, "fig6_epi_decisions.png"), dpi=160)
    plt.close(fig)


README = """# Results for run `{run}`

Generated by `scripts/plot_results.py` from the raw run files in the parent folder (which are left unchanged).

## System metrics (what the scheduling strategies are compared on)

| file | contents |
|---|---|
| `metrics.csv` | one row of headline numbers: mean cycle makespan, total time, GPU/CPU utilisation, mean forecast-stage and sim-stage spans, sim-stage lower bound (max(longest SIM, total SIM / CPU workers)), queue waits, peak ABM GPU memory, LLM tokens, fallbacks, decision consistency |
| `per_cycle.csv` | per cycle: start/end, makespan, first-start / last-end / span / busy time of each task kind, GPU and CPU utilisation within the cycle |
| `by_kind.csv` | per task kind: count, mean/max/total duration, mean/max queue wait |
| `per_county.csv` | per county: agents, mean duration and wait of each task kind |

Definitions: makespan = barrier k-1 to barrier k (last SIM of the cycle); utilisation = busy time / (time x units);
queue wait = start - ready. Utilisation is from task timings, not nvidia-smi. Peak GPU memory is the ABM worker only
(vLLM's reservation is extra).

## Correctness outputs (must be identical across strategies)

| file | contents |
|---|---|
| `decisions.csv` | per county x cycle: closures applied, rule vs LLM choice, CF1-4 forecast cases per 100k over 14 days |
| `epi_fingerprint.json` | per county decisions + world cases (rounded 4 dp); diff two runs' files to check |

## Figures

| file | shows |
|---|---|
| `fig1_gantt.png` | every task on its worker over wall time, cycle barriers dashed: idle gaps and stage structure |
| `fig2_makespan_stages.png` | each cycle's makespan split into forecast stage, directive+regional, world-sim stage |
| `fig3_utilisation.png` | GPU and CPU utilisation per cycle |
| `fig4_queue_wait.png` | queue-wait distribution per task kind |
| `fig5_duration_vs_size.png` | forecast and SIM task duration vs county agents (the heterogeneity longest-first exploits) |
| `fig6_epi_decisions.png` | world cases per 100k (mean +- sd over worlds) per county with closure weeks shaded (sanity check) |
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    a = ap.parse_args()
    run = a.run_dir
    out = os.path.join(run, "results")
    os.makedirs(out, exist_ok=True)

    tr, summ, fips, dec, epi, stg = load(run)
    names = county_names()
    cyc = per_cycle(tr, summ)
    n_agents, _ = write_tables(run, out, tr, summ, fips, dec, stg, names, cyc)
    write_fingerprint(out, fips, dec, epi)

    fig_gantt(out, tr, cyc)
    fig_makespan_stages(out, cyc)
    fig_util(out, cyc)
    fig_wait(out, tr)
    fig_duration_vs_size(out, tr, n_agents)
    fig_epi(out, fips, dec, epi, n_agents, names, summ.get("period", 7))

    open(os.path.join(out, "README.md"), "w").write(
        README.format(run=os.path.basename(os.path.normpath(run))))
    print(f"-> {out}")
    for p in sorted(glob.glob(os.path.join(out, "*"))):
        print("  ", os.path.basename(p))


if __name__ == "__main__":
    main()
