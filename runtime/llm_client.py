"""Minimal client for a local vLLM OpenAI-compatible server (one server per GPU).

`chat(system, user)` is the original stateless call. `chat_messages(messages)` takes a full message list
(system, past user/assistant turns, current user turn) built by runtime.context. Both send the same JSON
body shape, so the stateless path is unchanged.

`cached_tokens` is the server's count of prompt tokens served from its prefix cache. vLLM reports it in
usage.prompt_tokens_details only when started with --enable-prompt-tokens-details; otherwise it is None.

Optional, off by default (the body is then unchanged): `hint` (runtime.kv.hints.Hint) is sent as the
request_id, which the KV plugin on the server reads (runtime/kv/vllm_patch.py); `extra` adds vLLM chat
options such as {"add_generation_prompt": False} for prefix warm-up calls.
"""
import re
import time

import requests


class LLMClient:
    def __init__(self, base_url, model, timeout=300):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(self, system, user, max_tokens=256, temperature=0.0, seed=0):
        return self.chat_messages([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                  max_tokens=max_tokens, temperature=temperature, seed=seed)

    def chat_messages(self, messages, max_tokens=256, temperature=0.0, seed=0, hint=None, extra=None):
        t0 = time.time()
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature, "seed": seed,
        }
        if hint is not None:
            body["request_id"] = hint.encode()
        if extra:
            body.update(extra)
        r = requests.post(f"{self.base_url}/chat/completions", timeout=self.timeout, json=body)
        r.raise_for_status()
        j = r.json()
        u = j.get("usage") or {}
        details = u.get("prompt_tokens_details") or {}
        return {"text": j["choices"][0]["message"]["content"],
                "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                "cached_tokens": details.get("cached_tokens"),
                "llm_s": time.time() - t0}

    def wait_ready(self, max_wait=900):
        t0 = time.time()
        while time.time() - t0 < max_wait:
            try:
                if requests.get(f"{self.base_url}/models", timeout=5).ok:
                    return True
            except requests.RequestException:
                pass
            time.sleep(5)
        raise RuntimeError(f"LLM server {self.base_url} not ready after {max_wait}s")


# Prometheus metric families worth keeping from vLLM's /metrics. Names differ between vLLM versions
# (e.g. prefix_cache_hits vs cache_hit_tokens), so match on substrings and keep whatever is there.
_KEEP = ("prefix_cache", "cache_hit", "cache_usage", "kv_cache", "preempt", "prompt_tokens", "generation_tokens",
         "num_requests", "request_success")
_LINE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(?P<val>[-+0-9.eEinfNa]+)")


def parse_prometheus(text, keep=_KEEP):
    """vLLM /metrics text -> {metric name: value summed over label sets}. Histogram buckets are dropped
    (only _sum and _count are kept)."""
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        name = m.group("name")
        if (not name.startswith("vllm:") or name.endswith(("_bucket", "_created"))   # _created: timestamps
                or not any(k in name for k in keep)):
            continue
        try:
            v = float(m.group("val"))
        except ValueError:
            continue
        out[name] = out.get(name, 0.0) + v
    return out


def reset_prefix_cache(server_url, timeout=30):
    """Empty the server's prefix cache so a measurement starts cold. vLLM serves POST /reset_prefix_cache
    only when started with VLLM_SERVER_DEV_MODE=1. Returns True on success."""
    try:
        return requests.post(f"{server_url.rstrip('/')}/reset_prefix_cache", timeout=timeout).ok
    except requests.RequestException:
        return False


def scrape_metrics(server_url, timeout=5):
    """GET <server>/metrics (server_url without /v1). Returns the parsed dict, or None if unreachable."""
    try:
        r = requests.get(f"{server_url.rstrip('/')}/metrics", timeout=timeout)
        if not r.ok:
            return None
        return parse_prometheus(r.text)
    except requests.RequestException:
        return None
