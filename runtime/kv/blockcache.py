"""Trace-driven model of vLLM V1's paged KV cache with automatic prefix caching (vLLM 0.8.5 semantics),
with a pluggable eviction queue (runtime/kv/queues.py, runtime/kv/simqueues.py) and an optional host
tier (SGLang HiCache-like).

Per request, as in vLLM's KVCacheManager:
  - the prompt is cut into 16-token blocks, each identified by a hash chain over all tokens before it;
  - lookup: the longest run of leading full prompt blocks found in the cache (if the prompt is an exact
    multiple of the block size, the last block is not looked up, so at least one block is computed);
    vLLM's prefix-cache counters count these looked-up blocks (queries) and found blocks (hits);
  - hit blocks are taken out of the free queue; new blocks are taken from its front, evicting what they
    held; every block that becomes full (prompt and generated tokens) is cached;
  - at the end the request frees its blocks in reverse order (tail first).
run() serves one request start to finish, which matches the replays run with one call in flight.
start()/finish() keep several requests' blocks held at once (calls in flight; scripts/kv_sim.py).

Host tier: a block evicted from the GPU is copied to a host pool (LRU, `host_blocks`); a lookup that
continues past the GPU hits into host blocks loads them instead of recomputing them.
"""
from collections import OrderedDict


def cdiv(a, b):
    return -(-a // b)


class PoolFull(RuntimeError):
    """Not enough free blocks for a request (with calls in flight: it has to wait for one to finish)."""


class Block:
    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_cnt = 0
        self.block_hash = None


class BlockCache:
    def __init__(self, num_blocks, make_queue, block_size=16, host_blocks=0):
        """make_queue(blocks) -> queue holding the given free blocks."""
        self.bs = block_size
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.q = make_queue(self.blocks[1:])            # block 0 is vLLM's null block, never free
        self.cached = {}                                # hash -> {block_id: block}
        self.host = OrderedDict() if host_blocks else None
        self.host_cap = host_blocks
        self.evictions = 0

    def hashes(self, ids):
        out, prev, bs = [], 0, self.bs
        for j in range(len(ids) // bs):
            prev = hash((prev, tuple(ids[j * bs:(j + 1) * bs])))
            out.append(prev)
        return out

    def lookup_hashes(self, prompt_ids):
        hs = self.hashes(prompt_ids)
        if hs and len(hs) * self.bs == len(prompt_ids):
            hs = hs[:-1]
        return hs

    def resident_blocks(self):
        return sum(len(d) for d in self.cached.values())

    def run(self, prompt_ids, output_ids, hint=None, index=None, lookup=None, full_hashes=None):
        """Serve one request. Returns token counts: prompt, gpu_hit, host_hit, computed, plus block counts.
        lookup / full_hashes: precomputed block hashes (prompt lookup; all full blocks of prompt+output)."""
        res, blocks = self.start(prompt_ids, output_ids, hint, index, lookup, full_hashes)
        self.finish(blocks)
        return res

    def start(self, prompt_ids, output_ids, hint=None, index=None, lookup=None, full_hashes=None):
        """Admit one request and allocate all its blocks; they stay held until finish(blocks). Several
        started requests model calls in flight together (their blocks cannot be evicted meanwhile)."""
        bs = self.bs
        lk = lookup if lookup is not None else self.lookup_hashes(prompt_ids)
        hit = []
        for h in lk:
            d = self.cached.get(h)
            if not d:
                break
            hit.append(next(iter(d.values())))
        n_comp = len(prompt_ids) + max(0, len(output_ids) - 1)     # tokens whose KV is computed
        n_new = cdiv(n_comp, bs) - len(hit)
        free_after = self.q.num_free_blocks - sum(1 for b in hit if b.ref_cnt == 0)
        if n_new > free_after:                                     # checked before any state changes
            raise PoolFull(f"request needs {n_new} blocks, {free_after} free")
        self.q.observe(hint, index)
        host_hit = 0
        if self.host is not None:
            for h in lk[len(hit):]:
                if h not in self.host:
                    break
                self.host.move_to_end(h)
                host_hit += 1
        for b in hit:
            if b.ref_cnt == 0:
                self.q.remove(b)
            b.ref_cnt += 1
        blocks = hit + [self._alloc() for _ in range(n_new)]
        full = n_comp // bs
        if full > len(hit):
            hs = full_hashes if full_hashes is not None else \
                self.hashes((list(prompt_ids) + list(output_ids))[:full * bs])
            for j in range(len(hit), full):
                b = blocks[j]
                b.block_hash = hs[j]
                self.cached.setdefault(hs[j], {})[b.block_id] = b
        self.q.annotate(hint, blocks, prompt_ids, n_comp, bs, index)
        gpu_tok = len(hit) * bs
        host_tok = host_hit * bs
        return {"prompt_tokens": len(prompt_ids), "gpu_hit_tokens": gpu_tok, "host_hit_tokens": host_tok,
                "computed_tokens": len(prompt_ids) - gpu_tok - host_tok, "output_tokens": len(output_ids),
                "queries": len(lk), "hits": len(hit), "host_hits": host_hit}, blocks

    def finish(self, blocks):
        """Release a started request's blocks, tail first, as vLLM does."""
        for b in reversed(blocks):
            b.ref_cnt -= 1
            if b.ref_cnt == 0:
                self.q.append(b)

    def _alloc(self):
        b = self.q.popleft()
        if b.block_hash is not None:
            d = self.cached.get(b.block_hash)
            if d is not None:
                d.pop(b.block_id, None)
                if not d:
                    del self.cached[b.block_hash]
            if self.host is not None:
                self.host[b.block_hash] = True
                self.host.move_to_end(b.block_hash)
                while len(self.host) > self.host_cap:
                    self.host.popitem(last=False)
            self.evictions += 1
            b.block_hash = None
        b.ref_cnt = 1
        return b
