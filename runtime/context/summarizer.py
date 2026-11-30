"""Summaries of folded turns. The template summarizer is deterministic: it is built only from each
turn's structured meta (day, cases, settings), never from the LLM text, so the same folded turns
always give the same summary, byte for byte.

Turn meta used:
  regional: date, cases_last_week, school_closed, work_closed
  gov:      date, per100k_all_open, ordered=[school_closed, work_closed] (or rule_cf before it is known)

At most `max_detail` weeks are listed one by one; older weeks are aggregated, so the summary stays
bounded however long the run.
"""
from ..cf import CF_LEVERS


def _label(school, work):
    if school and work:
        return "all closed"
    if not school and not work:
        return "all open"
    return "schools closed, workplaces open" if school else "schools open, workplaces closed"


def _runs(labels):
    """['a','a','b'] -> 'weeks 1-2 a; week 3 b' (weeks numbered from 1)."""
    out, i = [], 0
    while i < len(labels):
        j = i
        while j + 1 < len(labels) and labels[j + 1] == labels[i]:
            j += 1
        span = f"week {i + 1}" if i == j else f"weeks {i + 1}-{j + 1}"
        out.append(f"{span} {labels[i]}")
        i = j + 1
    return "; ".join(out)


def _settings(meta):
    if "school_closed" in meta:
        return bool(meta["school_closed"]), bool(meta["work_closed"])
    if meta.get("ordered") is not None:
        s, w = meta["ordered"]
        return bool(s), bool(w)
    s, w = CF_LEVERS.get(meta.get("rule_cf"), (0, 0))
    return bool(s), bool(w)


class TemplateSummarizer:
    name = "template"

    def __init__(self, max_detail=12):
        self.max_detail = max_detail

    def summarize(self, role, turns):
        if not turns:
            return None
        metas = [t.meta for t in turns]
        old, recent = metas[:-self.max_detail], metas[-self.max_detail:]
        head = (f"Summary of the {len(metas)} earlier weeks"
                f"{' for this county' if role == 'gov' else ''} "
                f"({metas[0].get('date', '?')} to {metas[-1].get('date', '?')}).")
        parts = [head]
        if old:
            parts.append(self._aggregate(role, old))
            parts.append(f"The last {len(recent)} of them:")
        parts.append(self._detail(role, recent))
        return " ".join(parts)

    @staticmethod
    def _numbers(role, metas):
        key = "per100k_all_open" if role == "gov" else "cases_last_week"
        return [float(m.get(key, 0.0)) for m in metas]

    def _detail(self, role, metas):
        nums = ", ".join(f"{v:.0f}" for v in self._numbers(role, metas))
        labels = [_label(*_settings(m)) for m in metas]
        if role == "gov":
            return (f"Forecast cases per 100k if all open, by week: {nums}. "
                    f"Directives issued: {_runs(labels)}.")
        return f"Reported cases per week: {nums}. Settings applied: {_runs(labels)}."

    def _aggregate(self, role, metas):
        nums = self._numbers(role, metas)
        sw = [_settings(m) for m in metas]
        what = "forecast cases per 100k if all open" if role == "gov" else "reported cases per week"
        return (f"First {len(metas)} weeks: {what} between {min(nums):.0f} and {max(nums):.0f}; "
                f"schools closed in {sum(s for s, _ in sw)} and workplaces closed in "
                f"{sum(w for _, w in sw)} of those weeks.")


def stub_line(role, meta):
    """One line standing in for a past turn's user message (stubbed policy): date and the number the
    turn was about; the reply, which holds the decision, is kept next to it."""
    if role == "gov":
        return (f"[{meta.get('date', '?')}] forecast {float(meta.get('per100k_all_open', 0.0)):.0f} cases per 100k "
                f"if all open (details dropped).")
    return (f"[{meta.get('date', '?')}] reported cases last 7 days: {float(meta.get('cases_last_week', 0.0)):.0f} "
            f"(details dropped).")


LLM_SUMMARY_SYSTEM = (
    "You keep the memory of an epidemic response conversation. Rewrite the earlier weeks below as one "
    "compact paragraph. Keep, for every week, its date, the case figure and the school and workplace "
    "settings that applied; keep the weeks in order. No advice, no headings.")


class LLMSummarizer:
    """Summary written by the LLM itself (temperature 0). Rolling: the previous summary plus the newly
    folded turns. Each distinct input is summarized once (memoized), and every call's tokens and time are
    counted as compaction overhead."""
    name = "llm"
    costly = True

    def __init__(self, llm, budget_tokens=160):
        self.llm = llm
        self.budget_tokens = budget_tokens
        self.memo = {}
        self.stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}

    def summarize(self, role, turns, previous=None, n_new=None):
        if not turns:
            return None
        new = turns[-n_new:] if n_new else turns
        key = (role, previous, tuple(t.cycle for t in new), tuple(t.user for t in new))
        if key in self.memo:
            return self.memo[key]
        parts = []
        if previous:
            parts.append(f"Summary so far: {previous}")
        for t in new:
            parts.append(f"Week of {t.meta.get('date', '?')}:\nInput: {t.user}\nReply: {t.assistant}")
        msgs = [{"role": "system", "content": LLM_SUMMARY_SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]
        out = self.llm.chat_messages(msgs, max_tokens=self.budget_tokens)
        self.stats["calls"] += 1
        self.stats["prompt_tokens"] += out.get("prompt_tokens") or 0
        self.stats["completion_tokens"] += out.get("completion_tokens") or 0
        self.stats["seconds"] += out.get("llm_s") or 0.0
        text = f"Summary of {len(turns)} earlier weeks: " + out["text"].strip()
        self.memo[key] = text
        return text


def make_summarizer(name="template", llm=None, **kw):
    if name == "template":
        return TemplateSummarizer(**kw)
    if name == "llm":
        if llm is None:
            raise ValueError("the llm summarizer needs an LLM client")
        return LLMSummarizer(llm, **kw)
    raise ValueError(f"unknown summarizer {name!r} (template, llm)")
