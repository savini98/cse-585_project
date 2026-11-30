"""FakeLLM: a stand-in for LLMClient for tests and dry runs without a GPU.

Replies are deterministic and depend only on the current user turn (never on history), so any change
in decisions between context policies under FakeLLM is a bug in the plumbing, not model behaviour:
  government: applies the policy rule to the forecast table ("-> acceptable", fewest closures)
  regional:   reads "schools open/closed" and "workplaces open/closed" from the directive

It also imitates vLLM's automatic prefix caching: the ChatML-rendered prompt is cut into fixed-size
blocks, each identified by a hash chain over all blocks before it; a prompt's cached tokens are its
leading blocks already in the cache. Blocks are evicted least recently used beyond `capacity_tokens`.
Tokens are approximated as characters / 4.
"""
import hashlib
import re
import threading
from collections import OrderedDict

CHARS_PER_TOKEN = 4
BLOCK_TOKENS = 16


def render_chatml(messages):
    """Qwen2.5-style ChatML text of a request, ending with the generation prompt."""
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + \
        "<|im_start|>assistant\n"


class PrefixCacheModel:
    def __init__(self, capacity_tokens=None, block_tokens=BLOCK_TOKENS):
        self.block_chars = block_tokens * CHARS_PER_TOKEN
        self.block_tokens = block_tokens
        self.capacity_blocks = None if capacity_tokens is None else max(1, capacity_tokens // block_tokens)
        self.blocks = OrderedDict()
        self.hits = self.queries = self.evictions = 0

    def _chain(self, text):
        h = b""
        n_full = len(text) // self.block_chars
        for i in range(n_full):
            h = hashlib.blake2b(h + text[i * self.block_chars:(i + 1) * self.block_chars].encode(),
                                digest_size=16).digest()
            yield h

    def lookup_and_insert(self, text):
        """-> number of prompt tokens served from the cache; then caches the prompt's blocks."""
        chain = list(self._chain(text))
        n_hit = 0
        for h in chain:
            if h not in self.blocks:
                break
            n_hit += 1
        for h in chain:                      # insert / refresh recency
            self.blocks[h] = True
            self.blocks.move_to_end(h)
        while self.capacity_blocks is not None and len(self.blocks) > self.capacity_blocks:
            self.blocks.popitem(last=False)
            self.evictions += 1
        prompt_tokens = -(-len(text) // CHARS_PER_TOKEN)
        cached = min(n_hit * self.block_tokens, max(0, prompt_tokens - 1))   # last token is always computed
        self.queries += prompt_tokens
        self.hits += cached
        return prompt_tokens, cached

    def resident_tokens(self):
        return len(self.blocks) * self.block_tokens


def _gov_reply(user):
    rows = re.findall(r"- (.+?) \((\d) closures\): .*?-> (acceptable|not acceptable)", user)
    ok = [(int(n), name) for name, n, verdict in rows if verdict == "acceptable"] or [(0, "all open")]
    _, name = min(ok)
    school = "closed" if name in ("all closed", "school closed, work open") else "open"
    work = "closed" if name in ("all closed", "school open, work closed") else "open"
    m = re.search(r"County: (.+?) \(FIPS", user)
    county = m.group(1) if m else "The county"
    return f"DIRECTIVE: {county} must keep schools {school} and workplaces {work} for the next 7 days."


def _regional_reply(user):
    m = re.search(r'State directive: "(.*)"', user, re.S)
    d = (m.group(1) if m else user).lower()
    school = "schools closed" in d or "close schools" in d
    work = "workplaces closed" in d or "close workplaces" in d
    return '{"school_closed": %s, "work_closed": %s}' % (str(school).lower(), str(work).lower())


class FakeLLM:
    def __init__(self, capacity_tokens=None, prefill_s_per_token=2e-5, decode_s_per_token=1e-3):
        self.cache = PrefixCacheModel(capacity_tokens)
        self.prefill = prefill_s_per_token
        self.decode = decode_s_per_token
        self.calls = []
        self.lock = threading.Lock()          # replay sends concurrent calls

    def chat(self, system, user, max_tokens=256, temperature=0.0, seed=0):
        return self.chat_messages([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                  max_tokens=max_tokens, temperature=temperature, seed=seed)

    def chat_messages(self, messages, max_tokens=256, temperature=0.0, seed=0, hint=None, extra=None):
        system, user = messages[0]["content"], messages[-1]["content"]
        if system.startswith("You are the state government"):
            text = _gov_reply(user)
        elif system.startswith("You are a county health department"):
            text = _regional_reply(user)
        else:
            text = "ok"
        with self.lock:
            prompt_tokens, cached = self.cache.lookup_and_insert(render_chatml(messages))
            self.calls.append({"messages": messages, "prompt_tokens": prompt_tokens, "cached_tokens": cached,
                               "hint": hint})
        completion = min(max_tokens, -(-len(text) // CHARS_PER_TOKEN))
        return {"text": text, "prompt_tokens": prompt_tokens, "completion_tokens": completion,
                "cached_tokens": cached,
                "llm_s": (prompt_tokens - cached) * self.prefill + completion * self.decode}
