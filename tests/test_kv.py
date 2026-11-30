"""runtime/kv: hints, eviction queues and the vLLM-equivalent block cache (no vLLM needed)."""
import random

import pytest

from runtime.kv import Hint, Planner, decode, keep_tokens
from runtime.kv.blockcache import BlockCache
from runtime.kv.queues import LRUQueue, ScheduleQueue, make_queue
from runtime.kv.simqueues import LearnedQueue, MortisQueue, OracleQueue, PinQueue, future_index

S = 151644          # <|im_start|>


def test_hint_roundtrip_and_keep_tokens():
    h = Hint("01031-2/gov", 40, 120, 1)
    rid = "chatcmpl-" + h.encode()
    assert decode(rid) == h
    assert decode("chatcmpl-abc") is None and decode(None) is None
    prompt = [S, 1, 2, 3, S, 4, 5, S, 6]                # system, user, generation prompt
    assert keep_tokens(prompt, 12, -1) == 12            # everything incl. the reply
    assert keep_tokens(prompt, 12, 1) == 4              # system message only
    assert keep_tokens(prompt, 12, 0) == 0
    assert keep_tokens(prompt, 12, 5) == len(prompt)
    p = Planner(20)
    assert p.seq(1, 0) == 80 and p.idle_seq(0) == 79 < p.seq(1, 0)


def _cyclic_trace(n_conv=12, cycles=8, sys_len=64, turn=48, reply=16, seed=0):
    """n_conv conversations, each called once per cycle in the same order, full history (append-only)."""
    rng = random.Random(seed)
    sys_ids = [S] + [rng.randrange(1000) for _ in range(sys_len - 1)]
    hist = {c: [] for c in range(n_conv)}
    plan = Planner(n_conv)
    trace = []
    for k in range(cycles):
        for c in range(n_conv):
            user = [S] + [rng.randrange(1000, 50000) for _ in range(turn - 1)]
            prompt = sys_ids + hist[c] + user + [S, 7, 8]
            out = [rng.randrange(1000, 50000) for _ in range(reply - 1)] + [151645]
            hint = Hint(f"c{c}", plan.seq(k, c), plan.seq(k + 1, c), -1)
            trace.append((prompt, out, hint))
            hist[c] = prompt[len(sys_ids):] + out + [9]
    return trace


def _run(trace, make, num_blocks):
    bc = BlockCache(num_blocks, make)
    tot = {"prompt": 0, "computed": 0}
    for i, (p, o, h) in enumerate(trace):
        r = bc.run(p, o, h, i)
        tot["prompt"] += r["prompt_tokens"]
        tot["computed"] += r["computed_tokens"]
    return tot


def test_unbounded_cache_recomputes_only_new_turns():
    tr = _cyclic_trace()
    tot = _run(tr, LRUQueue, 100000)
    assert tot["computed"] < 0.25 * tot["prompt"]


def test_lru_thrashes_and_schedule_and_oracle_do_not():
    tr = _cyclic_trace(n_conv=12, cycles=8)
    blocks = 260          # well below the 12 histories at the end (~12 x 40 blocks)
    lookups = [BlockCache(1, LRUQueue).lookup_hashes(p) for p, _, _ in tr]
    fut = future_index(lookups)
    lru = _run(tr, LRUQueue, blocks)["computed"]
    sched = _run(tr, lambda b: ScheduleQueue(b, "sched"), blocks)["computed"]
    conv = _run(tr, lambda b: ScheduleQueue(b, "conv"), blocks)["computed"]
    oracle = _run(tr, lambda b: OracleQueue(b, future=fut), blocks)["computed"]
    learned = _run(tr, LearnedQueue, blocks)["computed"]
    mortis = _run(tr, lambda b: MortisQueue(b, pool_blocks=blocks), blocks)["computed"]
    pin = _run(tr, lambda b: PinQueue(b, pool_blocks=blocks), blocks)["computed"]
    assert sched < 0.8 * lru and conv < 0.8 * lru
    assert oracle <= sched * 1.02
    assert learned < lru and mortis < lru and pin < lru


def test_schedule_keep_classification_frees_volatile_blocks():
    """With keep=1 (next call reuses only the system message) the per-call parts are dead at once, so a
    small cache keeps the shared system prompt and evicts the private parts first."""
    rng = random.Random(1)
    sys_ids = [S] + [rng.randrange(1000) for _ in range(95)]
    plan = Planner(30)
    trace = []
    for k in range(3):
        for c in range(30):
            prompt = sys_ids + [S] + [rng.randrange(1000, 50000) for _ in range(150)] + [S, 7, 8]
            trace.append((prompt, [5, 151645], Hint(f"c{c}", plan.seq(k, c), plan.seq(k + 1, c), 1)))
    sched = _run(trace, lambda b: ScheduleQueue(b, "sched"), 40)
    # every call after the first reuses the 96-token system prompt (6 blocks)
    assert sched["computed"] <= sched["prompt"] - (len(trace) - 1) * 96


def test_lru_queue_matches_stock_order():
    """LRUQueue must behave like vLLM's FreeKVCacheBlockQueue: front = least recently freed."""
    class B:
        def __init__(self, i):
            self.block_id, self.block_hash, self.ref_cnt = i, None, 0
    bl = [B(i) for i in range(5)]
    q = LRUQueue(bl)
    a = q.popleft()
    assert a.block_id == 0 and q.num_free_blocks == 4
    q.remove(bl[2])
    q.append(a)
    assert [q.popleft().block_id for _ in range(4)] == [1, 3, 4, 0]
    with pytest.raises(ValueError):
        q.popleft()


def test_grace_keeps_expectations_of_calls_that_arrive_out_of_order():
    """Calls arrive in swapped pairs (conversation 1 before 0, 3 before 2, ...), as with several calls in
    flight. Without grace, conversation 0's history is dropped as passed when conversation 1 arrives and is
    evicted first; with a grace of two calls it is kept, as when the calls arrive in order."""
    tr = _cyclic_trace(n_conv=12, cycles=8)
    swapped = []
    for k in range(8):
        cyc = tr[12 * k:12 * (k + 1)]
        for j in range(0, 12, 2):
            swapped += [cyc[j + 1], cyc[j]]
    blocks = 260
    in_order = _run(tr, lambda b: ScheduleQueue(b, "sched"), blocks)["computed"]
    strict = _run(swapped, lambda b: ScheduleQueue(b, "sched"), blocks)["computed"]
    grace = _run(swapped, lambda b: ScheduleQueue(b, "sched", grace=2 * Planner.SCALE), blocks)["computed"]
    assert grace < strict
    assert grace <= in_order * 1.05
    assert make_queue("sched", grace=8).grace == 8


def test_calls_in_flight_hold_their_blocks():
    """start()/finish(): a started request's blocks are not evictable; a request that does not fit while
    others are in flight raises PoolFull without changing the cache."""
    from runtime.kv.blockcache import PoolFull
    bc = BlockCache(1 + 10, LRUQueue)                   # 10 usable blocks of 16 tokens
    a_res, a_blocks = bc.start(list(range(64)), [1, 2])  # 4 prompt blocks + 1 for the reply
    assert bc.q.num_free_blocks == 5
    with pytest.raises(PoolFull):
        bc.start(list(range(1000, 1096)), [1, 2])       # needs 7 blocks, 5 free
    assert bc.q.num_free_blocks == 5 and a_res["computed_tokens"] == 64
    bc.finish(a_blocks)
    assert bc.q.num_free_blocks == 10
    res, blocks = bc.start(list(range(1000, 1096)), [1, 2])
    bc.finish(blocks)
    assert res["computed_tokens"] == 96


def test_reset_and_reuse_clear_metadata():
    q = make_queue("sched")
    bc = BlockCache(64, lambda b: ScheduleQueue(b, "sched"))
    tr = _cyclic_trace(n_conv=3, cycles=2)
    for i, (p, o, h) in enumerate(tr):
        bc.run(p, o, h, i)
    bc.q.reset()
    assert bc.q.num_free_blocks == 63
    assert all(getattr(b, "_kv_exp", None) is None for b in bc.blocks)
    assert q.num_free_blocks == 0
