#!/usr/bin/env python3
"""Directive suite (CONTEXT_KV_PLAN.md §5.3, E4/RQ4): can the regional agent still resolve directives that
refer to its past weeks when its context is bounded?

Every region follows a synthetic target schedule (a seeded random walk over the four settings). Each
cycle the regional agent gets this week's state (counts and cases from a runtime run, via the replay
Workload) and a directive in one of the styles of runtime/directives.py ("keep the current settings",
"return to the settings before the last change", "same as 3 weeks ago", "close workplaces if cases
rose in each of the last two weeks", or explicit). The answer is checked against the resolver's ground
truth.

History is teacher-forced by default: past turns hold the correct settings, so each cycle tests only
whether the context policy kept the information needed (--history own feeds the agent's own replies
back instead, which shows compounding). Only regional calls are made.

  python scripts/directive_suite.py baselines/fifo_strict_10cty_w30 --ports 8000 --context window --tag ds_window
Output: outputs/directive_suite/<tag>/ answers.csv, summary.json (accuracy by style and by look-back),
        requests.jsonl.gz (for scripts/kv_sim.py), context files.
"""
import argparse
import gzip
import json
import os
import sys
import threading
import time
from collections import deque

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import pandas as pd                                                       # noqa: E402

from llm_replay import DAY0, Source, Workload                             # noqa: E402
from runtime.context import POLICIES, ContextManager                     # noqa: E402
from runtime.context.budget import resolve_marks                         # noqa: E402
from runtime.directives import styled_directive, target_walk             # noqa: E402
from runtime.kv.hints import Hint, Planner                               # noqa: E402
from runtime.llm_client import LLMClient, reset_prefix_cache, scrape_metrics   # noqa: E402
from runtime.llm_fake import FakeLLM                                     # noqa: E402
from runtime.regional_agent import REG_SYSTEM, RegionalAgent, regional_user_prompt   # noqa: E402
from runtime.server_metrics import burst_hit_rate                        # noqa: E402

import datetime as dt                                                     # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "fake"])
    ap.add_argument("--ports", default="8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--regions", type=int, default=10)
    ap.add_argument("--cycles", type=int, default=22)
    ap.add_argument("--context", default="full", choices=POLICIES)
    ap.add_argument("--ctx-window", type=int, default=4)
    ap.add_argument("--ctx-high", default="1300")
    ap.add_argument("--ctx-low", default="auto")
    ap.add_argument("--ctx-summary", default="template", choices=["template", "llm"])
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--history", default="truth", choices=["truth", "own"])
    ap.add_argument("--style", default="mixed", choices=["mixed", "explicit"])
    ap.add_argument("--p-change", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--kv-hints", action="store_true")
    ap.add_argument("--kv-pool-tokens", type=int, default=0, help="accepted for scripts/replay_local.sh; unused")
    ap.add_argument("--gpu-mem-util", type=float, default=0.9, help="accepted for scripts/replay_local.sh; unused")
    ap.add_argument("--kv-policy", default="lru", help="label only")
    ap.add_argument("--kv-grace", type=int, default=0, help="label only")
    ap.add_argument("--out", default=os.path.join(REPO, "outputs", "directive_suite"))
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    wl = Workload(Source(a.run), a.regions, a.cycles)
    if a.backend == "fake":
        llm, url = FakeLLM(), None
    else:
        port = int(a.ports.split(",")[0])
        llm, url = LLMClient(f"http://127.0.0.1:{port}/v1", a.model), f"http://127.0.0.1:{port}"
        llm.wait_ready()
        if not reset_prefix_cache(url):
            raise SystemExit("could not reset the prefix cache (start vLLM with VLLM_SERVER_DEV_MODE=1)")
    agent = RegionalAgent(llm)
    hi, lo = resolve_marks("chunked" if a.context == "stubbed" else a.context, a.ctx_high, a.ctx_low, 0,
                           a.regions, 1, True, a.max_model_len)
    outdir = os.path.join(a.out, a.tag)
    os.makedirs(outdir, exist_ok=True)
    ev = os.path.join(outdir, "context_events.jsonl")
    if os.path.exists(ev):
        os.remove(ev)
    ctx = ContextManager(a.context, window=a.ctx_window, high=hi, low=lo, max_model_len=a.max_model_len,
                         events_path=ev, summarizer=a.ctx_summary, summary_llm=llm if a.ctx_summary == "llm" else None)
    plan = Planner(a.regions)
    targets = {rid: target_walk(a.cycles, a.seed, rid, a.p_change) for rid, _, _ in wl.regions}
    applied = {rid: [] for rid, _, _ in wl.regions}       # settings in force each past week (truth or own)
    cases = {rid: [] for rid, _, _ in wl.regions}
    rows, lock = [], threading.Lock()
    dump = gzip.open(os.path.join(outdir, "requests.jsonl.gz"), "wt")
    snaps = []

    def scrape(label):
        if url:
            snaps.append({"at": label, "time": time.time(), "server0": scrape_metrics(url)})

    def one(k, i):
        rid = wl.regions[i][0]
        r_in = wl.reg_inputs(k, i)
        with lock:
            hist, cs = list(applied[rid]), cases[rid] + [r_in["last_week_cases"]]
        prev = hist[-1] if hist else (False, False)
        d = styled_directive(targets[rid][k], hist, cs, a.seed, k, rid, a.style)
        r_in["directive"] = d["text"]
        r_in["previous"] = {"school_closed": bool(prev[0]), "work_closed": bool(prev[1])}
        user = regional_user_prompt(**r_in)
        with lock:
            msgs, info = ctx.build(rid, "regional", REG_SYSTEM, user, 40)
        h = Hint(f"{rid}/regional", plan.seq(k, i), plan.seq(k + 1, i) if k + 1 < a.cycles else -1, info["keep_msgs"])
        t0 = time.time()
        out = agent.interpret_messages(msgs, r_in["previous"], **({"hint": h} if a.kv_hints else {}))
        t1 = time.time()
        p = out["params"]
        ans = (bool(p["school_closed"]), bool(p["work_closed"]))
        truth = d["truth"]
        rec_settings = truth if a.history == "truth" else ans
        reply = json.dumps({"school_closed": rec_settings[0], "work_closed": rec_settings[1]})
        with lock:
            ctx.record(rid, "regional", k, msgs, reply,
                       {"t": wl.day(k), "date": str(DAY0 + dt.timedelta(days=wl.day(k))),
                        "cases_last_week": r_in["last_week_cases"], "school_closed": rec_settings[0],
                        "work_closed": rec_settings[1], "fallback": out["fallback"]},
                       out.get("prompt_tokens") if out["attempts"] == 1 else None)
            applied[rid].append(rec_settings)
            cases[rid].append(r_in["last_week_cases"])
            rows.append({"cycle": k, "region": rid, "style": d["style"], "depth": d["depth"],
                         "truth_school": truth[0], "truth_work": truth[1], "ans_school": ans[0], "ans_work": ans[1],
                         "correct": ans == truth, "fallback": out["fallback"], "prompt_tokens": out.get("prompt_tokens"),
                         "ctx_turns": info["ctx_turns"], "ctx_summary": info["ctx_summary"], "llm_s": t1 - t0,
                         "directive": d["text"], "raw": out["raw"]})
            dump.write(json.dumps({"cycle": k, "region": rid, "role": "regional", "server": 0, "prewarm": False,
                                   "conv": h.conv, "seq": h.seq, "next": h.next, "keep": h.keep,
                                   "attempts": out["attempts"], "start": t0, "end": t1,
                                   "prompt_tokens": out.get("prompt_tokens"), "messages": msgs,
                                   "reply": out["raw"]}) + "\n")

    scrape("start")
    t_run = time.time()
    for k in range(a.cycles):
        q, qlock, errs = deque(range(a.regions)), threading.Lock(), []

        def worker():
            while not errs:
                with qlock:
                    if not q:
                        return
                    i = q.popleft()
                try:
                    one(k, i)
                except Exception as e:      # noqa: BLE001
                    errs.append(e)
        ths = [threading.Thread(target=worker) for _ in range(a.concurrency)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        if errs:
            raise errs[0]
        scrape(f"cycle{k}")
        acc = sum(r["correct"] for r in rows if r["cycle"] == k) / a.regions
        print(f"[suite] cycle {k}: accuracy {acc:.0%}", flush=True)
    dump.close()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "answers.csv"), index=False)
    ctx.dump(outdir)
    hist = df[df.depth >= 2]
    summary = {"context": ctx.summary(), "regions": a.regions, "cycles": a.cycles, "history": a.history,
               "style_mode": a.style, "total_s": time.time() - t_run,
               "accuracy": float(df.correct.mean()),
               "accuracy_history_dependent": float(hist.correct.mean()) if len(hist) else None,
               "by_style": df.groupby("style").correct.agg(["mean", "count"]).round(4).to_dict("index"),
               "by_depth": df.groupby("depth").correct.agg(["mean", "count"]).round(4).to_dict("index"),
               "prompt_tokens": int(df.prompt_tokens.fillna(0).sum()),
               "max_prompt_tokens": int(df.prompt_tokens.max()) if df.prompt_tokens.notna().any() else None,
               "srv_hit_rate": burst_hit_rate(snaps), "fallbacks": int(df.fallback.sum()), "args": vars(a)}
    json.dump(summary, open(os.path.join(outdir, "summary.json"), "w"), indent=2, default=str)
    print(f"[suite] {a.context}: accuracy {summary['accuracy']:.1%}, history-dependent "
          f"{(summary['accuracy_history_dependent'] or 0):.1%}, by style "
          + ", ".join(f"{s} {v['mean']:.0%}" for s, v in summary["by_style"].items()), flush=True)


if __name__ == "__main__":
    main()
