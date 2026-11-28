#!/usr/bin/env python3
"""Fit the LLM-stage time of a cycle on one server (one call in flight) as
    seconds = a x prompt tokens computed + b x tokens generated + c x calls
from measured replays (computed = prompt tokens - the server's prefix-cache hits x 16). The simulator's
token counts are converted to seconds with it (labelled "estimated").

    python scripts/fit_time_model.py outputs/replay_c3/* --out outputs/kv_sim/time_model.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from runtime.server_metrics import load, per_interval   # noqa: E402


def cycle_rows(d):
    s = json.load(open(os.path.join(d, "summary.json")))
    if s["args"].get("concurrency", 1) != 1 or s.get("backend", "vllm") != "vllm":
        return []
    cyc = pd.read_csv(os.path.join(d, "cycles.csv"))
    calls = pd.read_csv(os.path.join(d, "calls.csv"))
    iv = {x["at"]: x for x in per_interval(load(os.path.join(d, "llm_metrics.jsonl")))}
    off = "cacheoff" in os.path.basename(d)
    out = []
    for _, c in cyc.iterrows():
        k = int(c.cycle)
        x = iv.get(f"cycle{k}")
        if x is None and not off:
            continue
        sub = calls[calls.cycle == k]
        prompt = sub.prompt_tokens.sum()
        out.append({"run": os.path.basename(d), "cycle": k, "t": c.llm_stage_s,
                    "computed": prompt if off else prompt - x["hits"] * 16,
                    "out": sub.completion_tokens.sum(), "calls": int(sub.attempts.sum())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replays", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for pat in a.replays:
        for d in glob.glob(pat):
            if os.path.exists(os.path.join(d, "summary.json")):
                rows += cycle_rows(d)
    df = pd.DataFrame(rows)
    X = np.c_[df.computed, df.out, df.calls]
    coef, *_ = np.linalg.lstsq(X, df.t.values, rcond=None)
    err = np.abs(X @ coef - df.t.values) / df.t.values
    m = {"s_per_prefill_token": coef[0], "s_per_output_token": coef[1], "s_per_call": coef[2],
         "prefill_tok_per_s": 1 / coef[0], "decode_tok_per_s": 1 / coef[1],
         "n_cycles": len(df), "n_runs": int(df.run.nunique()),
         "median_rel_err": float(np.median(err)), "p90_rel_err": float(np.quantile(err, 0.9))}
    print(json.dumps(m, indent=1))
    if a.out:
        json.dump(m, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
