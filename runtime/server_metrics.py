"""Prefix-cache hit rates from vLLM /metrics snapshots (llm_metrics.jsonl, written per cycle by the
orchestrator and by scripts/llm_replay.py).

Some vLLM versions do not return a cached-token count per request (0.8.5 with the V1 engine leaves
usage.prompt_tokens_details empty), but the server's counters still count prefix-cache lookups and
hits. Hits and lookups are in the same unit (tokens or blocks, depending on the version), so their
ratio is the token hit rate whatever the unit.
"""
import json

HIT_KEYS = ("vllm:gpu_prefix_cache_hits_total", "vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits")
QUERY_KEYS = ("vllm:gpu_prefix_cache_queries_total", "vllm:prefix_cache_queries_total",
              "vllm:gpu_prefix_cache_queries")


def _first(m, keys):
    for k in keys:
        if k in m:
            return m[k]
    return None


def load(path):
    try:
        with open(path) as fh:
            return [json.loads(line) for line in fh if line.strip()]
    except FileNotFoundError:
        return []


def _totals(rec):
    """(hits, queries) summed over the servers in one snapshot; None if no server reported them."""
    hits = queries = 0.0
    seen = False
    for k, m in rec.items():
        if not k.startswith("server") or not m:
            continue
        h, q = _first(m, HIT_KEYS), _first(m, QUERY_KEYS)
        if h is None or q is None:
            continue
        hits, queries, seen = hits + h, queries + q, True
    return (hits, queries) if seen else None


def per_interval(snapshots):
    """One row per snapshot after the first: the hits, lookups and hit rate since the previous one."""
    rows, prev = [], None
    for rec in snapshots:
        cur = _totals(rec)
        if cur is not None and prev is not None:
            dh, dq = cur[0] - prev[0], cur[1] - prev[1]
            rows.append({"at": rec.get("at"), "hits": dh, "queries": dq, "hit_rate": dh / dq if dq > 0 else None})
        if cur is not None:
            prev = cur
    return rows


def overall_hit_rate(snapshots):
    """Hit rate between the first and the last snapshot that carry the counters, or None."""
    tot = [t for t in (_totals(r) for r in snapshots) if t is not None]
    if len(tot) < 2:
        return None
    dq = tot[-1][1] - tot[0][1]
    return (tot[-1][0] - tot[0][0]) / dq if dq > 0 else None


def burst_hit_rate(snapshots):
    """Hit rate over the LLM bursts only: the intervals ending at a "cycle<k>" snapshot. Idle-time
    warm-up calls (between a "cycle<k>" and the next "prewarm<k>" snapshot) are left out."""
    iv = [x for x in per_interval(snapshots) if str(x["at"]).startswith("cycle")]
    q = sum(x["queries"] for x in iv)
    return sum(x["hits"] for x in iv) / q if q > 0 else None
