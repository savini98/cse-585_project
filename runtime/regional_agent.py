"""RegionalAgent: an LLM reads the government's natural-language directive plus the county's current
state and returns the simulation inputs it controls, as JSON. Validated; one retry; on failure the
previous week's settings are kept (recorded as a fallback)."""
import json
import re

REG_SYSTEM = (
    "You are a county health department's simulation operator. Convert the state directive into the "
    "settings of the county epidemic simulator for the next 7 days. Reply with JSON only, exactly: "
    '{"school_closed": true|false, "work_closed": true|false}'
)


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
        stage_counts = {k: int(round(v)) for k, v in stage_counts.items()}
        user = (f"County FIPS {fips}. Current agents by state: {stage_counts}. "
                f"Reported cases last 7 days: {last_week_cases:.0f}. "
                f"Current settings: {json.dumps(previous)}.\n"
                f"State directive: \"{directive}\"")
        tokens_in = tokens_out = 0
        llm_s = 0.0
        for attempt in range(2):
            out = self.llm.chat(REG_SYSTEM, user, max_tokens=40)
            tokens_in += out["prompt_tokens"] or 0
            tokens_out += out["completion_tokens"] or 0
            llm_s += out["llm_s"]
            params = _parse(out["text"])
            if params is not None:
                return {"params": params, "raw": out["text"], "fallback": False, "attempts": attempt + 1,
                        "prompt_tokens": tokens_in, "completion_tokens": tokens_out, "llm_s": llm_s}
        return {"params": dict(previous), "raw": out["text"], "fallback": True, "attempts": 2,
                "prompt_tokens": tokens_in, "completion_tokens": tokens_out, "llm_s": llm_s}
