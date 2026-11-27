"""Aggregate a run's trace into per-cycle and summary metrics, and dump per-county epi outputs."""
import json
import os

import numpy as np
import pandas as pd


def summarize(trace, pool_sizes, total_s, setup, counties, outdir, cfg):
    tr = pd.DataFrame(trace)
    tr["dur"] = tr["end"] - tr["start"]
    tr["wait"] = tr["start"] - tr["ready"]
    tr.to_csv(os.path.join(outdir, "trace.csv"), index=False)

    # cycle k ends when its last SIM finishes
    sim_end = tr[tr.kind == "SIM"].groupby("cycle")["end"].max().sort_index()
    prev, rows = 0.0, []
    for k, e in sim_end.items():
        sub = tr[tr.cycle == k]
        rows.append({"cycle": k, "end_s": e, "makespan_s": e - prev,
                     **{f"{kind}_busy_s": sub[sub.kind == kind]["dur"].sum()
                        for kind in ("GOV_FORECAST", "GOV_DIRECTIVE", "REGIONAL", "SIM")}})
        prev = e
    cycles = pd.DataFrame(rows)
    cycles.to_csv(os.path.join(outdir, "cycles.csv"), index=False)

    util = {res: float(tr[tr.resource == res]["dur"].sum() / (total_s * n)) if n else None
            for res, n in pool_sizes.items()}
    by_kind = tr.groupby("kind").agg(n=("dur", "size"), mean_dur_s=("dur", "mean"),
                                     total_dur_s=("dur", "sum"), mean_wait_s=("wait", "mean"),
                                     max_wait_s=("wait", "max")).round(3)
    # profiler accuracy: estimate made when the task was dispatched vs its measured duration
    est = tr[tr["est_s"].notna()] if "est_s" in tr else tr.iloc[:0]
    est_err = {kind: {"n": int(len(g)), "mape": float(((g["est_s"] - g["dur"]).abs() / g["dur"]).mean()),
                      "mean_abs_err_s": float((g["est_s"] - g["dur"]).abs().mean())}
               for kind, g in est.groupby("kind")}
    summary = {
        "strategy": cfg["strategy"], "mode": cfg["mode"], "counties": list(counties), "n_worlds": cfg["n_worlds"],
        "cycles": cfg["cycles"], "period": cfg["period"], "gpus": pool_sizes["gpu"], "cpu_workers": pool_sizes["cpu"],
        "total_s": total_s, "mean_cycle_makespan_s": float(cycles["makespan_s"].mean()),
        "cycle_makespans_s": cycles["makespan_s"].round(2).tolist(),
        "utilization": util,
        "peak_gpu_mem_gb_abm": float(tr["peak_gpu_bytes"].max() / 1e9),
        "llm_prompt_tokens": int(tr.get("prompt_tokens", pd.Series(dtype=float)).fillna(0).sum()),
        "llm_completion_tokens": int(tr.get("completion_tokens", pd.Series(dtype=float)).fillna(0).sum()),
        "regional_fallbacks": int(tr.get("fallback", pd.Series(dtype=float)).fillna(False).astype(bool).sum()),
        "decision_consistency": float(np.mean([d["consistent"] for c in counties.values() for d in c.decisions])),
        "by_kind": by_kind.reset_index().to_dict(orient="records"),
        "estimate_error": est_err,
        "setup": setup, "config": cfg,
    }
    json.dump(summary, open(os.path.join(outdir, "summary.json"), "w"), indent=2, default=str)

    for f, c in counties.items():
        days = sorted(d for d in c.world_cases if d >= cfg["first_day"])
        pd.DataFrame({"day": days, "cases": [c.world_cases[d] for d in days],
                      "cases_sd": [c.world_cases_sd.get(d) for d in days]}).to_csv(
            os.path.join(outdir, f"epi_{f}.csv"), index=False)
        pd.DataFrame(c.stage_counts).to_csv(os.path.join(outdir, f"stages_{f}.csv"), index=False)
        json.dump(c.decisions, open(os.path.join(outdir, f"decisions_{f}.json"), "w"), indent=2)
    return summary, cycles, by_kind


def epi_fingerprint(outdir, counties):
    """Per-county decisions + world cases, for the identical-across-strategies check."""
    fp = {}
    for f in counties:
        d = json.load(open(os.path.join(outdir, f"decisions_{f}.json")))
        e = pd.read_csv(os.path.join(outdir, f"epi_{f}.csv"))
        fp[f] = {"decisions": [(x["school_closed"], x["work_closed"]) for x in d],
                 "cases": np.round(e["cases"].values, 4).tolist()}
    return fp
