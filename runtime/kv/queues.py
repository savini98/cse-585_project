"""Eviction policies for a paged KV cache with prefix caching, as replacements for vLLM's free-block queue.

vLLM V1 (0.8.5) keeps every free KV block, cached or not, in one `FreeKVCacheBlockQueue` and takes the
block at its front when it needs one (least recently used first; within one request the tail blocks
first, because a request frees its blocks in reverse). Whatever is taken is evicted from the prefix
cache. The classes here have the same interface (popleft, remove, append, num_free_blocks,
get_all_free_blocks), so the same code runs inside vLLM (runtime/kv/vllm_patch.py) and inside the
trace-driven simulator (runtime/kv/blockcache.py).

Every queue sorts free blocks into buckets that are evicted in a fixed order; inside a bucket either in
LRU order or by a key (largest first). A block may also carry an expiry: once the global position passes
it, the block is reclassified (e.g. a predicted reuse that did not happen).

  LRUQueue        stock vLLM order (one LRU list); used to check that the plugin itself changes nothing
  ScheduleQueue   uses the runtime's schedule (runtime/kv/hints.py):
     mode "sched"  exact next call per conversation + which part of the prompt that call reuses
                   (message-level classification, compaction-aware). This is our policy.
     mode "conv"   exact next call per conversation, whole request kept (KVFlow-like
                   steps-to-execution at agent granularity, no component classification)

Blocks used by many conversations (the shared system prompts) are kept longest in both modes.
Simulator-only policies (oracle, learned predictors, TTL pinning, Mortis-style bands) are in
runtime/kv/simqueues.py.
"""
import heapq
import itertools
from collections import OrderedDict

from .hints import keep_tokens

INF = float("inf")
GLOBAL_CONVS = 2          # a block freed by this many conversations was reused across them: shared text
KV_ATTRS = ("_kv_exp", "_kv_global", "_kv_seen", "_kv_depth", "_kv_pin", "_kv_conv", "_kv_info")


class BucketQueue:
    """Base class. Subclasses implement classify(block) -> (bucket, key, expire_at)."""

    ORDER = ("empty", "dead", "lru", "keyed", "pin", "global")   # eviction order
    KEYED = "keyed"

    def __init__(self, blocks=()):
        self.lists = {b: OrderedDict() for b in self.ORDER if b != self.KEYED}
        self.heap = []            # (-key, -depth, token, block)       largest key evicted first
        self.exp = []             # (expire_at, token, block)           earliest expiry first
        self.where = {}           # block_id -> (bucket, token)
        self.tokens = itertools.count()
        self.num_free_blocks = 0
        self.cur = 0              # global position (largest request seq seen)
        self.evicted = {b: 0 for b in self.ORDER}
        for b in blocks:
            self.append(b)

    # -- interface used by vLLM's BlockPool ---------------------------------------------------------
    def append(self, block):
        self.num_free_blocks += 1
        self._place(block)

    def remove(self, block):
        w = self.where.pop(block.block_id)
        if w[0] != self.KEYED:
            del self.lists[w[0]][block.block_id]
        self.num_free_blocks -= 1

    def popleft(self):
        self._expire()
        for name in self.ORDER:
            if name == self.KEYED:
                while self.heap:
                    _, _, tok, b = heapq.heappop(self.heap)
                    if self.where.get(b.block_id) == (self.KEYED, tok):
                        return self._take(b, name)
                continue
            lst = self.lists[name]
            if lst:
                _, b = lst.popitem(last=False)
                return self._take(b, name)
        raise ValueError("No free blocks available")

    # newer vLLM versions take and return several blocks at once
    def popleft_n(self, n):
        return [self.popleft() for _ in range(n)]

    def append_n(self, blocks):
        for b in blocks:
            self.append(b)

    def get_all_free_blocks(self):
        out = [b for lst in self.lists.values() for b in lst.values()]
        out += [b for _, _, tok, b in self.heap if self.where.get(b.block_id) == (self.KEYED, tok)]
        return out

    # -- hooks ----------------------------------------------------------------------------------------
    def classify(self, block):
        return ("empty" if block.block_hash is None else "lru"), None, None

    def observe(self, hint, request_index=None):
        """A request arrived (before its prefix lookup)."""

    def annotate(self, hint, blocks, prompt_ids, n_tokens, block_size, request_index=None):
        """A request is about to free `blocks` (its block table, in order)."""

    def reset(self):
        """The prefix cache was emptied: forget all metadata."""
        blocks = self.get_all_free_blocks()
        BucketQueue.__init__(self, ())
        for b in blocks:
            for a in KV_ATTRS:
                if hasattr(b, a):
                    setattr(b, a, None)
            self.append(b)

    def stats(self):
        return {"cur": self.cur, "free": self.num_free_blocks, "evicted": dict(self.evicted),
                "free_by_bucket": {**{k: len(v) for k, v in self.lists.items()},
                                   self.KEYED: sum(1 for w in self.where.values() if w[0] == self.KEYED)}}

    # -- internals ------------------------------------------------------------------------------------
    def _place(self, block):
        bucket, key, expire_at = self.classify(block)
        tok = next(self.tokens)
        self.where[block.block_id] = (bucket, tok)
        if bucket == self.KEYED:
            heapq.heappush(self.heap, (-key, -(getattr(block, "_kv_depth", 0) or 0), tok, block))
        else:
            self.lists[bucket][block.block_id] = block
        if expire_at is not None:
            heapq.heappush(self.exp, (expire_at, tok, block))
        if len(self.heap) > 4 * self.num_free_blocks + 4096:
            self._compact()

    def _take(self, block, bucket):
        """The block leaves the free queue to hold new content: forget what it held."""
        self.where.pop(block.block_id, None)
        self.num_free_blocks -= 1
        self.evicted[bucket] += 1 if block.block_hash is not None else 0
        for a in KV_ATTRS:
            if getattr(block, a, None) is not None:
                setattr(block, a, None)
        return block

    def _expire(self):
        while self.exp and self.exp[0][0] < self.cur:
            _, tok, b = heapq.heappop(self.exp)
            w = self.where.get(b.block_id)
            if w is None or w[1] != tok:
                continue                      # no longer free, or placed again since
            self.remove(b)
            self.num_free_blocks += 1
            self._place(b)

    def _compact(self):
        self.heap = [e for e in self.heap if self.where.get(e[3].block_id) == (self.KEYED, e[2])]
        heapq.heapify(self.heap)
        self.exp = [e for e in self.exp if self.where.get(e[2].block_id, (None, None))[1] == e[1]]
        heapq.heapify(self.exp)


class LRUQueue(BucketQueue):
    """Stock vLLM order: one list, least recently freed first, cached or not."""

    def classify(self, block):
        return "lru", None, None


class ScheduleQueue(BucketQueue):
    """Evict the block whose next planned use is furthest away (Belady on the planned schedule).

    Each cached block holds {conversation: planned position of its next use}. A request's hint updates
    the entry of its own conversation for the blocks it frees: set for blocks inside the part its next
    call reuses (mode "sched": the first `keep` messages; mode "conv": the whole request), removed for
    the rest. Expectations whose position has passed without the block being reused are dropped. A block
    with no expectation left is dead (evicted first); one shared by >= GLOBAL_CONVS conversations is
    kept longest (the shared system text, even when the summary after it changes). Blocks of requests
    without a hint go to the LRU bucket.

    grace (positions): how far a planned call may arrive behind the largest position seen and still count
    as pending. With several calls in flight, calls arrive out of planned order (scripts/llm_replay.py:
    each worker makes a region's government call, then its regional call), so without it an expectation
    for a call that has not arrived yet is dropped as passed and its blocks are evicted first. Use about
    2 x calls in flight x hints.Planner.SCALE; 0 (the default) is the strict rule."""

    def __init__(self, blocks=(), mode="sched", grace=0):
        if mode not in ("sched", "conv"):
            raise ValueError(mode)
        self.mode = mode
        self.grace = int(grace)
        super().__init__(blocks)

    def classify(self, b):
        if b.block_hash is None:
            return "empty", None, None
        if getattr(b, "_kv_global", None):
            return "global", None, None
        exp = getattr(b, "_kv_exp", None)
        if exp is None:
            return "lru", None, None
        live = {c: s for c, s in exp.items() if s + self.grace >= self.cur}
        b._kv_exp = live
        if not live:
            return "dead", None, None
        key = min(live.values())
        return self.KEYED, key, key + self.grace

    def observe(self, hint, request_index=None):
        if hint is not None and hint.seq > self.cur:
            self.cur = hint.seq

    def annotate(self, hint, blocks, prompt_ids, n_tokens, block_size, request_index=None):
        if hint is None:
            return
        keep = n_tokens if self.mode == "conv" else keep_tokens(prompt_ids, n_tokens, hint.keep)
        for i, b in enumerate(blocks):
            if b.block_hash is None:
                continue
            b._kv_depth = i
            if getattr(b, "_kv_global", None):
                continue
            exp = getattr(b, "_kv_exp", None) or {}
            if (i + 1) * block_size <= keep and hint.next >= 0:
                exp[hint.conv] = hint.next
            else:
                exp.pop(hint.conv, None)
            b._kv_exp = exp
            seen = getattr(b, "_kv_seen", None) or set()
            seen.add(hint.conv)
            b._kv_seen = seen
            if len(seen) >= GLOBAL_CONVS:
                b._kv_global = True


def make_queue(name, blocks=(), grace=0):
    """Queues usable inside vLLM: lru | sched | conv (grace: see ScheduleQueue)."""
    if name == "lru":
        return LRUQueue(blocks)
    if name in ("sched", "conv"):
        return ScheduleQueue(blocks, mode=name, grace=grace)
    raise ValueError(f"unknown KV policy {name!r} (vLLM plugin supports lru, sched, conv)")
