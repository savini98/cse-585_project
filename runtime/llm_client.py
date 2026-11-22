"""Minimal client for a local vLLM OpenAI-compatible server (one server per GPU)."""
import time

import requests


class LLMClient:
    def __init__(self, base_url, model, timeout=300):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(self, system, user, max_tokens=256, temperature=0.0, seed=0):
        t0 = time.time()
        r = requests.post(f"{self.base_url}/chat/completions", timeout=self.timeout, json={
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens, "temperature": temperature, "seed": seed,
        })
        r.raise_for_status()
        j = r.json()
        u = j.get("usage", {})
        return {"text": j["choices"][0]["message"]["content"],
                "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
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
