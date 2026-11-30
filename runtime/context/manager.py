"""ContextManager: the orchestrator's single entry point to the context layer.

  build(fips, role, system, user, reply_tokens) -> (messages, info)    before an LLM call
  record(fips, role, cycle, messages, reply, meta, prompt_tokens)      after it; may compact
  update_meta(fips, role, cycle, **kv)                                 add facts learnt later

With policy "none" build() returns [system, user], the original stateless request, and record() keeps
nothing, so the runtime behaves exactly as before.

For KV-cache management, build() also returns info["keep_msgs"]: how many leading messages of this
prompt the conversation's next call will start with (-1: all of them and the reply), which the schedule
hints carry to the server (runtime/kv/hints.py). prefix_messages() gives the messages that the next call
will start with, for warming the cache while the LLM is idle.
"""
import copy
import json
import os

from .builder import SUMMARY_SEP, fit, render
from .policies import make_policy
from .store import ContextStore, Turn
from .summarizer import make_summarizer
from .tokens import TokenCounter


class ContextManager:
    def __init__(self, policy="none", window=4, high=None, low=None, summarizer="template",
                 max_model_len=8192, margin=64, chars_per_token=3.6, events_path=None, layout="turns",
                 bulletin="off", summary_llm=None):
        self.policy = make_policy(policy, window=window, high=high, low=low)
        self.summarizer = make_summarizer(summarizer, llm=summary_llm) if summarizer == "llm" else \
            make_summarizer(summarizer)
        self.layout = layout
        self.bulletin_mode = bulletin            # off | first | last | auto (government prompts only)
        self.bulletin, self.bulletin_pos = None, "last"
        self._raw_user = {}
        self.counter = TokenCounter(chars_per_token)
        self.store = ContextStore()
        self.max_model_len = max_model_len
        self.margin = margin
        self.events_path = events_path
        self.stats = {"compactions": 0, "folded_turns": 0, "overflow_calls": 0, "dropped_turns": 0,
                      "max_prompt_tokens_est": 0}

    @property
    def name(self):
        return self.policy.name

    @property
    def active(self):
        return self.policy.name != "none"

    def set_bulletin(self, text, n_regions):
        """The state bulletin for this cycle (identical for every county). With mode "auto" it goes first
        while sharing it across counties saves more than the cached histories it would invalidate:
        (N-1) x bulletin tokens > N x mean cached history tokens (CONTEXT_KV_PLAN.md §5.1)."""
        if self.bulletin_mode == "off":
            return
        self.bulletin = text
        if self.bulletin_mode in ("first", "last"):
            self.bulletin_pos = self.bulletin_mode
            return
        b = self.counter.count(text)
        hist = [sum(t.tokens for t in th.turns) for (f, r), th in self.store.threads.items() if r == "gov"]
        h = sum(hist) / len(hist) if hist else 0
        self.bulletin_pos = "first" if (n_regions - 1) * b > n_regions * h else "last"

    def _bul(self, role):
        return (self.bulletin, self.bulletin_pos) if (self.bulletin and role == "gov") else (None, "last")

    def build(self, fips, role, system, user, reply_tokens):
        if not self.active:
            bul, pos = self._bul(role)
            msgs = render(system, None, [], user, bulletin=bul, bulletin_pos=pos)
            return msgs, {"ctx_turns": 0, "ctx_summary": False, "ctx_tokens_est": self.counter.count_messages(msgs),
                          "ctx_dropped": 0, "keep_msgs": 0 if (bul and pos == "first") else 1}
        th = self.store.thread(fips, role)
        summary, turns = self.policy.view(th, self.summarizer)
        bul, pos = self._bul(role)
        msgs = render(system, summary, turns, user, layout=self.layout, bulletin=bul, bulletin_pos=pos)
        msgs, dropped, est = fit(msgs, self.counter, self.max_model_len - reply_tokens - self.margin)
        if dropped:
            self.stats["overflow_calls"] += 1
            self.stats["dropped_turns"] += dropped
            self._event({"event": "overflow", "fips": fips, "role": role, "dropped": dropped, "tokens_est": est})
        self.stats["max_prompt_tokens_est"] = max(self.stats["max_prompt_tokens_est"], est)
        self._raw_user[(fips, role)] = user
        keep = self._next_keep(th, msgs, user, reply_tokens, dropped, est)
        if (bul and pos == "first") or self.layout == "inline":
            keep = 0                                       # the next prompt differs right after the system text
        return msgs, {"ctx_turns": len(turns) - dropped, "ctx_summary": bool(summary), "ctx_tokens_est": est,
                      "ctx_dropped": dropped, "keep_msgs": keep}

    def _next_keep(self, th, msgs, user, reply_tokens, dropped, est):
        """Dry run of the next cycle: copy the thread, append this turn with an estimated reply, let the
        policy compact, render the next prompt and count the leading messages it shares with `msgs`
        (-1: all of them, followed by this turn's reply). Exact except near a compaction threshold, where
        the real reply length decides."""
        replies = [t.assistant for t in th.turns[-4:]]
        reply_guess = max(replies, key=len) if replies else "x" * int(3.6 * reply_tokens / 2)
        dry = copy.deepcopy(th)
        meta = dict(th.turns[-1].meta) if th.turns else {}
        dry.turns.append(Turn(-1, user, reply_guess, meta, self.counter.turn_tokens(user, reply_guess)))
        summ = _DrySummarizer() if getattr(self.summarizer, "costly", False) else self.summarizer
        self.policy.after_append(dry, summ, self.counter)
        summary, turns = self.policy.view(dry, summ)
        nxt = render(self._system_of(msgs, th), summary, turns, "\x00next")
        nxt, _, _ = fit(nxt, self.counter, self.max_model_len - reply_tokens - self.margin)
        n = 0
        while n < len(msgs) and n < len(nxt) and msgs[n] == nxt[n]:
            n += 1
        if (n == len(msgs) - 1 and msgs[-1]["content"] == user and len(nxt) > n
                and nxt[n] == {"role": "user", "content": user}):
            return -1                                   # the whole prompt (and its reply) is the next prefix
        return n

    def _system_of(self, msgs, th):
        """The role's fixed system text (the system message minus the summary appended to it)."""
        sys_text = msgs[0]["content"]
        if th.summary and sys_text.endswith(SUMMARY_SEP + th.summary):
            sys_text = sys_text[:-len(SUMMARY_SEP + th.summary)]
        return sys_text

    def prefix_messages(self, fips, role, system):
        """The messages the conversation's next prompt starts with (all but its new user turn), or None if
        there is no history to warm. Used for idle-time warm-up calls (add_generation_prompt off)."""
        if not self.active or self.layout == "inline":
            return None
        th = self.store.thread(fips, role)
        summary, turns = self.policy.view(th, self.summarizer)
        bul, pos = self._bul(role)
        if bul and pos == "first":
            return None                                    # next cycle's bulletin is not known yet
        msgs = render(system, summary, turns, "")[:-1]
        return msgs if len(msgs) > 1 else None

    def record(self, fips, role, cycle, messages, reply, meta, prompt_tokens=None):
        if not self.active:
            return None
        if prompt_tokens:
            self.counter.observe(messages, prompt_tokens)
        user = self._raw_user.pop((fips, role), None) or messages[-1]["content"]   # without the bulletin
        th = self.store.thread(fips, role)
        th.turns.append(Turn(cycle, user, reply, dict(meta), self.counter.turn_tokens(user, reply)))
        rec = self.policy.after_append(th, self.summarizer, self.counter)
        if rec:
            self.stats["compactions"] += 1
            self.stats["folded_turns"] += len(rec["folded_cycles"])
            self._event({"event": "compaction", "fips": fips, "role": role, **rec})
        return rec

    def update_meta(self, fips, role, cycle, **kv):
        if not self.active:
            return
        t = self.store.thread(fips, role).find(cycle)
        if t is not None:
            t.meta.update(kv)

    def summary(self):
        return {"policy": self.name, "summarizer": self.summarizer.name, "layout": self.layout,
                "bulletin": self.bulletin_mode,
                "summary_llm": getattr(self.summarizer, "stats", None),
                "high": getattr(self.policy, "high", None), "low": getattr(self.policy, "low", None),
                "window": getattr(self.policy, "window", None), "chars_per_token": round(self.counter.ratio, 3),
                **self.stats}

    def dump(self, outdir):
        if self.active:
            self.store.dump(outdir)

    def _event(self, rec):
        if self.events_path:
            with open(self.events_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")


class _DrySummarizer:
    """Stands in for an LLM summarizer during the keep dry run (only whether the summary changes matters)."""
    name = "dry"
    costly = True
    budget_tokens = 160

    def summarize(self, role, turns, previous=None, n_new=None):
        return f"(summary of {len(turns)} weeks)"


def manager_from_cfg(cfg, outdir, summary_llm=None):
    """Build the manager from the run config (keys default to the stateless behaviour)."""
    return ContextManager(policy=cfg.get("context", "none"), window=cfg.get("ctx_window", 4),
                          high=cfg.get("ctx_high"), low=cfg.get("ctx_low"),
                          summarizer=cfg.get("ctx_summary", "template"),
                          max_model_len=cfg.get("max_model_len", 8192),
                          events_path=os.path.join(outdir, "context_events.jsonl"),
                          layout=cfg.get("ctx_layout", "turns"), bulletin=cfg.get("state_bulletin", "off"),
                          summary_llm=summary_llm)
