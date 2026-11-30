"""Eviction policies that exist only in the trace-driven simulator (runtime/kv/blockcache.py).

They are approximations of published systems, written from their papers' descriptions, so results are
labelled "approximation" (CONTEXT_KV_PLAN.md §7.5). All use the planned call position (hint.seq) as
their clock, like the schedule queue, except the oracle, which uses the trace index.

  OracleQueue     Belady: evict the block whose next use in the actual future trace is furthest away.
                  Needs the whole trace; an upper bound for eviction (not for prompt layout).
  LearnedQueue    CacheScout-like: learns each conversation's period from its past calls and predicts
                  the next call as last call + learned gap; whole request kept (no classification).
  PinQueue        Continuum-like: after a call, pins its KV for a time-to-live = 1.2 x the
                  conversation's last observed gap, while pinned blocks fit in `retention` of the pool;
                  unpinned blocks are evicted LRU first.
  MortisQueue     Mortis-like bands: transient (the part of the prompt the next call will not reuse,
                  from the component classes) < unclassified (LRU) < planned, ranked by
                  D = P x |prefix| / time-to-use with P and the call time learned online; planned
                  blocks limited to `retention` of the pool. No compaction awareness: a compacted
                  history stays planned until its predicted call passes without using it.
"""
from bisect import bisect_right

from .hints import keep_tokens
from .queues import BucketQueue, GLOBAL_CONVS


def _shared(b, conv):
    seen = getattr(b, "_kv_seen", None) or set()
    seen.add(conv)
    b._kv_seen = seen
    if len(seen) >= GLOBAL_CONVS:
        b._kv_global = True


class SizedQueue(BucketQueue):
    """Keeps a running count of free blocks per bucket (for retention caps)."""

    def __init__(self, blocks=(), pool_blocks=None, retention=0.6):
        self.size = {b: 0 for b in self.ORDER}
        self.cap = int((pool_blocks or 10 ** 12) * retention)
        super().__init__(blocks)

    def _place(self, block):
        super()._place(block)
        self.size[self.where[block.block_id][0]] += 1

    def remove(self, block):
        self.size[self.where[block.block_id][0]] -= 1
        super().remove(block)

    def _take(self, block, bucket):
        self.size[bucket] -= 1
        return super()._take(block, bucket)

    def reset(self):
        self.size = {b: 0 for b in self.ORDER}
        super().reset()


class _Periods:
    """Per-conversation call history on the planned clock: last call and last gap."""

    def __init__(self):
        self.last, self.gap, self.calls, self.repeats = {}, {}, {}, {}

    def see(self, conv, seq):
        if conv in self.last and seq > self.last[conv]:
            g = seq - self.last[conv]
            self.gap[conv] = g if conv not in self.gap else 0.5 * self.gap[conv] + 0.5 * g
            self.repeats[conv] = self.repeats.get(conv, 0) + 1
        self.last[conv] = seq
        self.calls[conv] = self.calls.get(conv, 0) + 1

    def predict(self, conv):
        if conv not in self.gap:
            return None
        return self.last[conv] + self.gap[conv]

    def p_return(self, conv):
        return self.repeats.get(conv, 0) / max(1, self.calls.get(conv, 1) - 0) if conv in self.gap else 0.0


class OracleQueue(BucketQueue):
    """future(hash, after_index) -> index of the next request whose prefix lookup contains the hash."""

    def __init__(self, blocks=(), future=None):
        self.future = future
        super().__init__(blocks)

    def observe(self, hint, request_index=None):
        if request_index is not None:
            self.cur = request_index

    def classify(self, b):
        if b.block_hash is None:
            return "empty", None, None
        nxt = self.future(b.block_hash, self.cur)
        if nxt is None:
            return "dead", None, None
        return self.KEYED, nxt, nxt

    def annotate(self, hint, blocks, prompt_ids, n_tokens, block_size, request_index=None):
        for i, b in enumerate(blocks):
            b._kv_depth = i


class LearnedQueue(BucketQueue):
    def __init__(self, blocks=()):
        self.per = _Periods()
        super().__init__(blocks)

    def observe(self, hint, request_index=None):
        if hint is not None:
            self.cur = max(self.cur, hint.seq)
            self.per.see(hint.conv, hint.seq)

    def classify(self, b):
        if b.block_hash is None:
            return "empty", None, None
        if getattr(b, "_kv_global", None):
            return "global", None, None
        info = getattr(b, "_kv_info", None)            # (conv, freed_at)
        if info is None:
            return "lru", None, None
        conv, freed_at = info
        nxt = self.per.predict(conv)
        if nxt is None or nxt < self.cur or self.per.last.get(conv, -1) > freed_at:
            return "lru", None, None                    # unknown, overdue, or called since without reuse
        return self.KEYED, nxt, nxt

    def annotate(self, hint, blocks, prompt_ids, n_tokens, block_size, request_index=None):
        if hint is None:
            return
        for i, b in enumerate(blocks):
            if b.block_hash is not None:
                b._kv_depth, b._kv_info = i, (hint.conv, self.cur)
                _shared(b, hint.conv)


class PinQueue(SizedQueue):
    def __init__(self, blocks=(), pool_blocks=None, retention=0.6, ttl_factor=1.2):
        self.per = _Periods()
        self.ttl_factor = ttl_factor
        super().__init__(blocks, pool_blocks, retention)

    def observe(self, hint, request_index=None):
        if hint is not None:
            self.cur = max(self.cur, hint.seq)
            self.per.see(hint.conv, hint.seq)

    def classify(self, b):
        if b.block_hash is None:
            return "empty", None, None
        if getattr(b, "_kv_global", None):
            return "global", None, None
        until = getattr(b, "_kv_pin", None)
        if until is not None and until >= self.cur:
            return "pin", None, until
        return "lru", None, None

    def annotate(self, hint, blocks, prompt_ids, n_tokens, block_size, request_index=None):
        if hint is None:
            return
        gap = self.per.gap.get(hint.conv)
        n = sum(1 for b in blocks if b.block_hash is not None and not getattr(b, "_kv_global", None))
        # admission per request (the whole request or none of it), while pinned blocks fit the budget
        until = None if gap is None or self.size["pin"] + n > self.cap else self.cur + self.ttl_factor * gap
        for i, b in enumerate(blocks):
            if b.block_hash is not None:
                b._kv_depth = i
                b._kv_pin = until
                _shared(b, hint.conv)


class MortisQueue(SizedQueue):
    ORDER = ("empty", "dead", "lru", "keyed", "pin", "global")     # dead = retired/transient

    def __init__(self, blocks=(), pool_blocks=None, retention=0.6):
        self.per = _Periods()
        super().__init__(blocks, pool_blocks, retention)

    def observe(self, hint, request_index=None):
        if hint is not None:
            self.cur = max(self.cur, hint.seq)
            self.per.see(hint.conv, hint.seq)

    def classify(self, b):
        if b.block_hash is None:
            return "empty", None, None
        if getattr(b, "_kv_global", None):
            return "global", None, None
        info = getattr(b, "_kv_info", None)   # (conv, transient, prefix_tokens, admitted, freed_at)
        if info is None:
            return "lru", None, None
        conv, transient, prefix, admitted, freed_at = info
        if transient:
            return "dead", None, None
        arrive = self.per.predict(conv)
        p = self.per.p_return(conv)
        if (not admitted or arrive is None or arrive < self.cur or p <= 0
                or self.per.last.get(conv, -1) > freed_at):
            return "lru", None, None
        ttu = max(1.0, arrive - self.cur)
        d = p * prefix / ttu
        return self.KEYED, 1.0 / d, arrive

    def annotate(self, hint, blocks, prompt_ids, n_tokens, block_size, request_index=None):
        if hint is None:
            return
        keep = keep_tokens(prompt_ids, n_tokens, hint.keep)
        n_keep = sum(1 for i, b in enumerate(blocks) if b.block_hash is not None
                     and not getattr(b, "_kv_global", None) and (i + 1) * block_size <= keep)
        admitted = self.size[self.KEYED] + n_keep <= self.cap      # planned set limited to `retention`
        for i, b in enumerate(blocks):
            if b.block_hash is not None:
                b._kv_depth = i
                b._kv_info = (hint.conv, (i + 1) * block_size > keep, keep, admitted, self.cur)
                _shared(b, hint.conv)


def future_index(lookups):
    """lookups: list over requests of their prefix-lookup hashes -> future(hash, after) function."""
    pos = {}
    for idx, hashes in enumerate(lookups):
        for h in hashes:
            pos.setdefault(h, []).append(idx)

    def future(h, after):
        lst = pos.get(h)
        if not lst:
            return None
        j = bisect_right(lst, after)
        return lst[j] if j < len(lst) else None
    return future
