"""Context policies: what part of a thread goes into the next prompt, and when to compact.

  none     this week only (the original stateless prompts)
  full     every past turn; never compacts (the builder truncates only at the model's length limit)
  window   the last W turns
  summary  a summary of everything older than the last W turns, rebuilt every cycle, + the last W turns
  chunked  append-only until the thread passes `high` tokens, then fold the oldest turns into the
           summary until it is under `low`. Between compactions the prompt only grows at the end, so
           every earlier token stays a cached prefix.

  stubbed  like chunked, but past the high mark the oldest turns are replaced *in place* by one-line
           stubs (date, cases or forecast; the reply is kept), never restored; when the stubs alone
           pass `stub_cap` the oldest stubs are folded into the summary. Adapted from the
           "context as a rendered view" idea (pi-contextgraph): per-week detail stays in its position.

`window` and `summary` change the start of the history every cycle once they are full, which is what
breaks prefix reuse; `chunked` and `stubbed` change it only at compactions.

next_keep(thread, ...) says how many leading messages of the prompt being built now the next call of the
same conversation will start with (-1: all of them and the reply). It is the input of the KV schedule
hints (runtime/kv/hints.py).
"""
from .store import Turn


class Policy:
    name = "none"

    def view(self, thread, summarizer):
        """-> (summary text or None, list of live turns to include, oldest first)."""
        return None, []

    def after_append(self, thread, summarizer, counter):
        """Called after a turn is appended. Returns a compaction record, or None."""
        return None


    def next_keep(self, thread, n_msgs, grows_past_high):
        """Leading messages of the current prompt that the next prompt starts with (-1 = all + reply)."""
        return 1


class NoContext(Policy):
    name = "none"


class Full(Policy):
    name = "full"

    def view(self, thread, summarizer):
        return None, list(thread.turns)

    def next_keep(self, thread, n_msgs, grows_past_high):
        return -1


class Window(Policy):
    name = "window"

    def __init__(self, window):
        self.window = max(0, int(window))

    def view(self, thread, summarizer):
        return None, (thread.turns[-self.window:] if self.window else [])

    def next_keep(self, thread, n_msgs, grows_past_high):
        return -1 if len(thread.turns) + 1 <= self.window else 1


class RollingSummary(Policy):
    name = "summary"

    def __init__(self, window):
        self.window = max(0, int(window))

    def view(self, thread, summarizer):
        return thread.summary, list(thread.turns)

    def next_keep(self, thread, n_msgs, grows_past_high):
        return -1 if len(thread.turns) + 1 <= self.window else 0

    def after_append(self, thread, summarizer, counter):
        """Fold every turn older than the last W into the summary (one per cycle once full)."""
        n_fold = len(thread.turns) - self.window
        if n_fold <= 0:
            return None
        folded, thread.turns = thread.turns[:n_fold], thread.turns[n_fold:]
        thread.folded.extend(folded)
        if getattr(summarizer, "costly", False):
            thread.summary = summarizer.summarize(thread.role, thread.folded, previous=thread.summary, n_new=n_fold)
        else:
            thread.summary = summarizer.summarize(thread.role, thread.folded)
        return None                       # rewriting the summary every cycle is this policy's normal state


class Chunked(Policy):
    name = "chunked"

    def __init__(self, high, low=None, min_keep=1):
        if not high or high <= 0:
            raise ValueError("chunked needs a positive high mark (tokens)")
        self.high = int(high)
        self.low = int(low) if low else self.high // 2
        if self.low >= self.high:
            raise ValueError(f"low mark {self.low} must be below high mark {self.high}")
        self.min_keep = min_keep

    def view(self, thread, summarizer):
        return thread.summary, list(thread.turns)

    def next_keep(self, thread, n_msgs, grows_past_high):
        return 0 if grows_past_high(self.high) else -1

    def after_append(self, thread, summarizer, counter):
        live = [counter.turn_tokens(t.user, t.assistant) for t in thread.turns]
        before = counter.count(thread.summary or "") + sum(live)
        if before <= self.high:
            return None
        n_fold = 0
        summary = thread.summary
        if getattr(summarizer, "costly", False):         # an LLM summary: size it by its budget, call once
            while len(thread.turns) - n_fold > self.min_keep:
                n_fold += 1
                if summarizer.budget_tokens + sum(live[n_fold:]) <= self.low:
                    break
            if n_fold:
                summary = summarizer.summarize(thread.role, thread.folded + thread.turns[:n_fold],
                                               previous=thread.summary, n_new=n_fold)
        while not getattr(summarizer, "costly", False) and len(thread.turns) - n_fold > self.min_keep:
            n_fold += 1
            summary = summarizer.summarize(thread.role, thread.folded + thread.turns[:n_fold])
            if counter.count(summary) + sum(live[n_fold:]) <= self.low:
                break
        if n_fold == 0:
            return None
        folded, thread.turns = thread.turns[:n_fold], thread.turns[n_fold:]
        thread.folded.extend(folded)
        thread.summary = summary
        after = counter.count(summary) + sum(live[n_fold:])
        rec = {"at_cycle": thread.turns[-1].cycle if thread.turns else folded[-1].cycle,
               "folded_cycles": [t.cycle for t in folded], "tokens_before": before, "tokens_after": after}
        thread.compactions.append(rec)
        return rec


class Stubbed(Chunked):
    name = "stubbed"

    def __init__(self, high, low=None, stub_cap=None, min_keep=1):
        super().__init__(high, low, min_keep)
        self.stub_cap = int(stub_cap) if stub_cap else self.high // 2

    def view(self, thread, summarizer):
        st = thread.stubs
        return thread.summary, [Turn(t.cycle, st[t.cycle], t.assistant, t.meta, t.tokens) if t.cycle in st else t
                                for t in thread.turns]

    def next_keep(self, thread, n_msgs, grows_past_high):
        if not grows_past_high(self.high):
            return -1
        lead = 0                                     # turns already stubbed at the front stay as they are
        while lead < len(thread.turns) and thread.turns[lead].cycle in thread.stubs:
            lead += 1
        return 0 if lead * 12 > self.stub_cap else 1 + 2 * lead     # 0: the summary will change too

    def after_append(self, thread, summarizer, counter):
        from .summarizer import stub_line
        st = thread.stubs

        def cost(t):
            return counter.turn_tokens(st.get(t.cycle, t.user), t.assistant)
        total = counter.count(thread.summary or "") + sum(cost(t) for t in thread.turns)
        if total <= self.high:
            return None
        before, stubbed = total, []
        for t in thread.turns[:max(0, len(thread.turns) - self.min_keep)]:
            if total <= self.low:
                break
            if t.cycle in st:
                continue
            c0 = cost(t)
            st[t.cycle] = stub_line(thread.role, t.meta)
            total += cost(t) - c0
            stubbed.append(t.cycle)
        folded = []
        stub_tok = sum(cost(t) for t in thread.turns if t.cycle in st)
        while stub_tok > self.stub_cap and len(thread.turns) > self.min_keep and thread.turns[0].cycle in st:
            t = thread.turns.pop(0)
            stub_tok -= cost(t)
            st.pop(t.cycle)
            thread.folded.append(t)
            folded.append(t.cycle)
        if folded:
            thread.summary = summarizer.summarize(thread.role, thread.folded)
        after = counter.count(thread.summary or "") + sum(cost(t) for t in thread.turns)
        if not stubbed and not folded:
            return None
        rec = {"at_cycle": thread.turns[-1].cycle if thread.turns else None, "stubbed_cycles": stubbed,
               "folded_cycles": folded, "tokens_before": before, "tokens_after": after}
        thread.compactions.append(rec)
        return rec


def make_policy(name, window=4, high=None, low=None):
    if name == "none":
        return NoContext()
    if name == "full":
        return Full()
    if name == "window":
        return Window(window)
    if name == "summary":
        return RollingSummary(window)
    if name == "chunked":
        return Chunked(high, low)
    if name == "stubbed":
        return Stubbed(high, low)
    raise ValueError(f"unknown context policy {name!r}")


POLICIES = ("none", "full", "window", "summary", "chunked", "stubbed")
