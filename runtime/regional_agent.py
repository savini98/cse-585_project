"""RegionalAgent: an LLM reads the government's natural-language directive plus the county's current
state and returns the simulation inputs it controls, as JSON. Validated; one retry; on failure the
previous week's settings are kept (recorded as a fallback).

`interpret` is the original stateless call. `interpret_messages` takes a message list built by
runtime.context (system, past turns, this week's turn); its last user message is exactly what
`regional_user_prompt` returns."""
import json
import re

REG_SYSTEM = (
    "You are a county health department's simulation operator. Convert the state directive into the "
    "settings of the county epidemic simulator for the next 7 days. Reply with JSON only, exactly: "
    '{"school_closed": true|false, "work_closed": true|false}'
)


def regional_user_prompt(fips, directive, stage_counts, last_week_cases, previous):
    stage_counts = {k: int(round(v)) for k, v in stage_counts.items()}
    return (f"County FIPS {fips}. Current agents by state: {stage_counts}. "
            f"Reported cases last 7 days: {last_week_cases:.0f}. "
            f"Current settings: {json.dumps(previous)}.\n"
            f"State directive: \"{directive}\"")


def _parse(text):
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not all(isinstance(d.get(k), bool) for k in ("school_closed", "work_closed")):
        return None
    return {"school_closed": d["school_closed"], "work_closed": d["work_closed"]}


class RegionalAgent:
    def __init__(self, llm):
        self.llm = llm

    def interpret(self, fips, directive, stage_counts, last_week_cases, previous):
        user = regional_user_prompt(fips, directive, stage_counts, last_week_cases, previous)
        return self._run(lambda: self.llm.chat(REG_SYSTEM, user, max_tokens=40), previous)

    def interpret_messages(self, messages, previous, **kw):
        return self._run(lambda: self.llm.chat_messages(messages, max_tokens=40, **kw), previous)

    @staticmethod
    def _run(call, previous):
        tokens_in = tokens_out = 0
        cached = None
        llm_s = 0.0
        for attempt in range(2):
            out = call()
            tokens_in += out["prompt_tokens"] or 0
            tokens_out += out["completion_tokens"] or 0
            if out.get("cached_tokens") is not None:
                cached = (cached or 0) + out["cached_tokens"]
            llm_s += out["llm_s"]
            params = _parse(out["text"])
            if params is not None:
                return {"params": params, "raw": out["text"], "fallback": False, "attempts": attempt + 1,
                        "prompt_tokens": tokens_in, "completion_tokens": tokens_out, "cached_tokens": cached,
                        "llm_s": llm_s}
        return {"params": dict(previous), "raw": out["text"], "fallback": True, "attempts": 2,
                "prompt_tokens": tokens_in, "completion_tokens": tokens_out, "cached_tokens": cached,
                "llm_s": llm_s}
