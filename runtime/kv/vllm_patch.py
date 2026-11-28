"""Replace vLLM V1's KV eviction order with a runtime.kv queue (tested on vLLM 0.8.5).

Installed by kvplugin/sitecustomize.py when the server runs with KV_POLICY=<lru|sched|conv> and
PYTHONPATH=<repo>/kvplugin. Three small wraps of vllm.v1.core.kv_cache_manager.KVCacheManager:

  __init__              swap the block pool's FreeKVCacheBlockQueue for the policy queue (same interface)
  get_computed_blocks   read the request's schedule hint (runtime/kv/hints.py) before its prefix lookup
  free                  label the request's blocks with the hint before they return to the free queue
and BlockPool.reset_prefix_cache, which also empties the queue's metadata.

Nothing else in vLLM changes: hits, allocation, the block tables and the metrics are vLLM's own. With
KV_POLICY=lru the order is vLLM's stock order, which checks that the patch itself changes nothing.
If KV_STATS is set, queue statistics are appended to that file (JSON lines) every 50 finished requests.
KV_GRACE (calls, default 0): how many call positions a planned call may arrive late and still count as
pending (set it to 2 x calls in flight; see runtime.kv.queues.ScheduleQueue).
"""
import json
import logging
import os
import time

from .hints import Planner, decode
from .queues import make_queue

log = logging.getLogger("vllm.kvpolicy")


def _blocks_of(mgr, request):
    """The request's block table: vLLM 0.8.x keeps it in req_to_blocks; later versions behind get_blocks()."""
    if hasattr(mgr, "req_to_blocks"):
        return mgr.req_to_blocks.get(request.request_id)
    if hasattr(mgr, "get_blocks"):
        b = mgr.get_blocks(request.request_id)
        b = getattr(b, "blocks", b)
        return b[0] if b and isinstance(b[0], (list, tuple)) else b
    return None


def install(km, policy, stats_path=None):
    KVM = km.KVCacheManager
    BP = getattr(km, "BlockPool", None)
    if BP is None:
        from vllm.v1.core.block_pool import BlockPool as BP
    if getattr(KVM, "_kv_patched", False):
        return
    for need in ("get_computed_blocks", "free"):
        if not hasattr(KVM, need):
            log.error("kvpolicy: this vLLM's KVCacheManager has no %s(); plugin NOT installed", need)
            return
    make_queue(policy)                                   # fail fast on an unknown name
    orig_init, orig_gcb, orig_free = KVM.__init__, KVM.get_computed_blocks, KVM.free
    orig_reset = BP.reset_prefix_cache

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        bp = self.block_pool
        if not hasattr(bp, "free_block_queue"):
            log.error("kvpolicy: block pool without free_block_queue; plugin NOT active")
            return
        grace = int(os.environ.get("KV_GRACE") or 0) * Planner.SCALE
        q = make_queue(policy, bp.free_block_queue.get_all_free_blocks(), grace=grace)
        bp.free_block_queue = q
        bp._kvq = q
        self._kvq, self._kv_seen, self._kv_done = q, set(), 0
        log.warning("kvpolicy: eviction policy %r (grace %d) installed on %d free blocks (pid %d)", policy,
                    grace, q.num_free_blocks, os.getpid())

    def get_computed_blocks(self, request):
        if getattr(self, "_kvq", None) is None:
            return orig_gcb(self, request)
        if request.request_id not in self._kv_seen:
            self._kv_seen.add(request.request_id)
            self._kvq.observe(decode(request.request_id))
        return orig_gcb(self, request)

    def free(self, request):
        if getattr(self, "_kvq", None) is None:
            return orig_free(self, request)
        blocks = _blocks_of(self, request)
        if blocks:
            self._kvq.annotate(decode(request.request_id), blocks, request.prompt_token_ids,
                               request.num_computed_tokens, getattr(self, "block_size", 16))
        self._kv_seen.discard(request.request_id)
        self._kv_done += 1
        if stats_path and self._kv_done % 50 == 0:
            _dump(stats_path, policy, self._kvq)
        return orig_free(self, request)

    def reset_prefix_cache(self):
        ok = orig_reset(self)
        if ok and hasattr(self, "_kvq"):
            if stats_path:
                _dump(stats_path, policy, self._kvq, event="reset")
            self._kvq.reset()
        return ok

    KVM.__init__, KVM.get_computed_blocks, KVM.free = __init__, get_computed_blocks, free
    BP.reset_prefix_cache = reset_prefix_cache
    KVM._kv_patched = True


def _dump(path, policy, q, event="periodic"):
    try:
        with open(path, "a") as fh:
            fh.write(json.dumps({"time": time.time(), "event": event, "policy": policy, **q.stats()}) + "\n")
    except OSError:
        pass
