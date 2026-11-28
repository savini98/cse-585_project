"""Token estimates for budgeting, without a tokenizer in the orchestrator process.

Tokens ~= characters / ratio. The ratio starts at a default and is learnt from the server's exact
prompt_tokens for prompts whose text we know, so estimates converge after a few calls. Template
overhead follows Qwen2.5's ChatML: `<|im_start|>role\\n ... <|im_end|>\\n` per message (5 tokens) and
`<|im_start|>assistant\\n` (3 tokens) as the generation prompt.
"""
import math

MSG_OVERHEAD = 5
GEN_PROMPT = 3


class TokenCounter:
    def __init__(self, chars_per_token=3.6, min_observed_tokens=500):
        self.default = float(chars_per_token)
        self.min_observed = min_observed_tokens
        self.obs_chars = 0
        self.obs_tokens = 0

    @property
    def ratio(self):
        if self.obs_tokens >= self.min_observed:
            return self.obs_chars / self.obs_tokens
        return self.default

    def count(self, text):
        return math.ceil(len(text) / self.ratio) if text else 0

    def count_messages(self, messages):
        return sum(self.count(m["content"]) + MSG_OVERHEAD for m in messages) + GEN_PROMPT

    def turn_tokens(self, user, assistant):
        return self.count(user) + self.count(assistant) + 2 * MSG_OVERHEAD

    def observe(self, messages, prompt_tokens):
        """Learn the ratio from one call whose exact prompt token count the server reported."""
        if not prompt_tokens:
            return
        content_tokens = prompt_tokens - MSG_OVERHEAD * len(messages) - GEN_PROMPT
        if content_tokens <= 0:
            return
        self.obs_chars += sum(len(m["content"]) for m in messages)
        self.obs_tokens += content_tokens
