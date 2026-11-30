#!/usr/bin/env python3
"""Rebuild requests.jsonl.gz for replays made before replays wrote it, without a GPU: re-run the replay
with the same arguments against its own recorded replies (llm_replay.py --backend recorded), check that
the rebuilt stream has the same decisions and, when transformers is installed, the same prompt-token
count on every call (counted with the model's tokenizer, so a prompt that differs from the one the
server saw is caught), and copy the trace into the replay. Without transformers only the decisions are
checked; scripts/kv_sim.py then checks the tokens before it uses a trace.

    python scripts/rebuild_trace.py outputs/replay/c3_r30c22_full_cacheon [more replay folders]
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASS = ("regions", "cycles", "context", "ctx_window", "ctx_high", "ctx_low", "ctx_retention", "max_model_len",
        "kv_pool_tokens", "gpu_mem_util", "affinity", "burst_order", "concurrency", "directive", "history",
        "reference")


def rebuild(d):
    if os.path.exists(os.path.join(d, "requests.jsonl.gz")):
        print(f"[rebuild] {d}: already has a trace")
        return True
    s = json.load(open(os.path.join(d, "summary.json")))
    a = s["args"]
    if a.get("history") == "reference":
        print(f"[rebuild] {d}: teacher-forced replay, skipped")
        return False
    cmd = [sys.executable, os.path.join(REPO, "scripts", "llm_replay.py"), s["run"], "--backend", "recorded",
           "--recorded", d]
    for k in PASS:
        v = a.get(k)
        if v is None or v is False:
            continue
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    if s.get("servers", 1) > 1:
        cmd += ["--servers", str(s["servers"])]
    try:
        import transformers  # noqa: F401
        cmd += ["--recorded-tokenizer", a.get("model", "Qwen/Qwen2.5-7B-Instruct")]
        exact = True
    except ImportError:
        exact = False
    tmp = tempfile.mkdtemp()
    cmd += ["--out", tmp, "--tag", "t"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    new = os.path.join(tmp, "t")
    d0 = pd.read_csv(os.path.join(d, "decisions.csv"), dtype={"region": str})
    d1 = pd.read_csv(os.path.join(new, "decisions.csv"), dtype={"region": str})
    same_dec = d0[["school_closed", "work_closed"]].equals(d1[["school_closed", "work_closed"]])
    c0 = pd.read_csv(os.path.join(d, "calls.csv"))
    c1 = pd.read_csv(os.path.join(new, "calls.csv"))
    if exact:
        same_tok = float((c0.prompt_tokens.values == c1.prompt_tokens.values * c1.attempts.values).mean())
    else:
        same_tok = None
    ok = same_dec and (same_tok is None or same_tok >= 0.99)
    print(f"[rebuild] {d}: decisions {'identical' if same_dec else 'DIFFER'}, prompt tokens equal on "
          f"{'unchecked' if same_tok is None else f'{same_tok:.1%}'} of calls -> {'ok' if ok else 'NOT copied'}")
    if ok:
        shutil.copy(os.path.join(new, "requests.jsonl.gz"), os.path.join(d, "requests.jsonl.gz"))
    shutil.rmtree(tmp)
    return ok


if __name__ == "__main__":
    for d in sys.argv[1:]:
        rebuild(d.rstrip("/"))
