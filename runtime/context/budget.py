"""KV-cache budget: how many tokens a server can hold, and the per-conversation compaction marks
derived from it (the `auto` setting of --ctx-high / --ctx-low).

The pool size should come from the server (vLLM logs "GPU KV cache size: N tokens" at start-up;
scripts/runtime_job.sbatch passes it as --kv-pool-tokens). The estimate here is the fallback.
"""
import math

# Architecture numbers for the KV cost per token. Weights in GB (bf16). Add models as they are used.
MODELS = {
    "Qwen/Qwen2.5-7B-Instruct": {"layers": 28, "kv_heads": 4, "head_dim": 128, "dtype_bytes": 2, "weights_gb": 15.2},
    "Qwen/Qwen2.5-1.5B-Instruct": {"layers": 28, "kv_heads": 2, "head_dim": 128, "dtype_bytes": 2, "weights_gb": 3.1},
    "Qwen/Qwen2.5-14B-Instruct-AWQ": {"layers": 48, "kv_heads": 8, "head_dim": 128, "dtype_bytes": 2,
                                      "weights_gb": 9.98},
}


def kv_bytes_per_token(layers, kv_heads, head_dim, dtype_bytes=2, **_):
    return 2 * layers * kv_heads * head_dim * dtype_bytes          # K and V, every layer


def pool_tokens_estimate(model, gpu_mem_gb=80.0, mem_util=0.30, overhead_gb=1.5):
    """Rough KV pool of one server: its memory share minus weights and activation/graph overhead."""
    m = MODELS[model]
    free_gb = gpu_mem_gb * mem_util - m["weights_gb"] - overhead_gb
    return max(0, int(free_gb * 1e9 // kv_bytes_per_token(**m)))


def conversations_per_server(n_counties, n_servers, sticky, roles=2):
    """Each county has one thread per role. Without affinity any thread can land on any server."""
    per = math.ceil(n_counties / n_servers) if sticky else n_counties
    return per * roles


def auto_marks(pool_tokens, conversations, hard_cap, retention=0.6, in_flight=0, low_frac=0.5, floor=0):
    """High mark: the retained share of one server's pool, split evenly over the conversations whose
    histories should stay cached there plus the requests in flight (each in-flight prompt is at most
    one history plus a turn), capped by the model's context length. Low mark = low_frac of it.

    `floor` (tokens, 0 = off) raises the high mark to at least that much. A chunk of only one or two turns
    folds every cycle or two, so the thread's prefix changes before it can be reused whatever the eviction
    policy does. Under LRU the pool mark is still best (histories larger than the pool thrash), but with
    schedule-aware eviction (runtime/kv) overflow only costs the conversations scheduled last, and a floor
    of about three turns recomputed 27 % fewer tokens at 100 regions (CONTEXT_KV_RESULTS.md §6)."""
    high = int(min(hard_cap, pool_tokens * retention / max(1, conversations + in_flight)))
    high = max(high, 64, min(hard_cap, int(floor)))
    return high, max(32, int(high * low_frac))


def resolve_marks(policy, high, low, pool_tokens, n_regions, n_servers, sticky, max_model_len,
                  retention=0.6, in_flight=1, reply_tokens=160, margin=64, floor=0):
    """--ctx-high/--ctx-low as given ("auto" or an int) -> (high, low) for the chunked and stubbed
    policies; (None, None) for the other policies."""
    if policy not in ("chunked", "stubbed"):
        return None, None
    hard_cap = max_model_len - reply_tokens - margin
    if str(high) == "auto":
        if not pool_tokens:
            raise ValueError("--ctx-high auto needs the KV pool size (--kv-pool-tokens)")
        convs = conversations_per_server(n_regions, n_servers, sticky)
        hi, lo = auto_marks(pool_tokens, convs, hard_cap, retention=retention, in_flight=in_flight, floor=floor)
    else:
        hi, lo = int(high), None
    if str(low) != "auto":
        lo = int(low)
    return hi, lo


def max_concurrency(pool_tokens, longest_prompt, longest_reply):
    """Largest number of in-flight requests whose prompts and replies all fit in the pool at once."""
    return max(1, pool_tokens // max(1, longest_prompt + longest_reply))
