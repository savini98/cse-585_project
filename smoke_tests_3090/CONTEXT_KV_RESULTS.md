# Context and KV-cache management: results

> Smoke tests and sanity checks on one RTX 3090 (clarity3), made while developing the context and KV-cache
> management. Not the evaluation.

Item 2 of the deck's Approach slide. The plan, design and file list are in `CONTEXT_KV_PLAN.md`. This
document reports what was measured and simulated, and what it means for the runtime. Figures and tables
are in [figures/](figures/) and [tables/](tables/). `scripts/plot_context.py` regenerates them into
`outputs/figures/`, from where they are copied here.

## 1. Summary

- **Hardware and software.** Everything was measured on clarity3:
  - one RTX 3090 (24 GB);
  - vLLM 0.8.5, Qwen2.5-7B-Instruct (bf16), with Qwen2.5-1.5B and Qwen2.5-14B-Instruct-AWQ for model size;
  - the committed baseline's inputs replayed for 10 to 100 regions and 22 weekly or 154 daily cycles.

  No measurement here is from the cluster's A100s or its vLLM 0.34.
- **History is cheap if it is cached and the cache holds it.**
  - At 10 regions, carrying full history costs 3% over stateless prompts (313 s vs 303 s for 22 cycles).
  - Without prefix caching it costs 74% (528 s).
  - Once the histories exceed the KV pool, LRU evicts exactly what the next call needs. At 30 regions the hit rate falls from 88% to 3–4% and full history costs 65% more than stateless prompts.
- **Chunked compaction bounds the history while keeping the cached prefix.** It compacts in chunks sized from the KV pool.
  - At 30 regions it runs within 1% of stateless prompts while carrying history.
  - It computes 65–77% fewer tokens than a sliding window of the same length.
- **Schedule-aware eviction runs inside vLLM.** A plugin replaces vLLM's free-block queue and uses the known order of the next cycle's calls.
  - With the same pool and the same requests it raises the hit rate from 18.5% to 52.6% on the smallest test.
  - It cuts full-history LLM time by 18–21% at 10 regions (32k and 64k pools), 20% at 30 regions, and 42% with the 14B model, whose larger KV fills the pool.
  - In the simulator it is within 0.2% of Belady's optimum for full history and within 1.4–4.4% for chunked.
  - With several calls in flight it needs a grace window, because calls then arrive out of planned order. Without it, 100-region full history at 4 in flight loses most of the gain (simulated: 9% fewer tokens computed than LRU instead of 16%). The fix is `KV_GRACE` (§5.3). On the real server it cut tokens computed by a further 5% (as simulated) and LLM time by 2–4%.
- **The simulator reproduces the server.** On 105 replays the simulated hit rate matches vLLM's counters within 0.12 points with one call in flight and 0.53 points with 4 to 16 in flight. They cover LRU, schedule-aware and KVFlow-like eviction, six pool sizes, prewarm, three call orders, one and two servers, three model sizes, and 10 to 100 regions.

  The published policies were reimplemented in it as approximations:
  - The KVFlow-like and CacheScout-like approximations equal ours on full history, but recompute 4–18% more on chunked.
  - The Continuum-like and Mortis-like approximations recompute up to 87% more than ours (about a third more in most settings).
- **Beyond this workload** (synthetic periodic traces in the simulator, W4). The ranking holds across pool, turn, shared-prefix and region count. With an irregular schedule (a new order each cycle, or only some regions called), a learned-period predictor loses its advantage (1.6–1.9× the optimum) while policies given the schedule stay optimal. With compaction on top, keeping only the reused part of a prompt beats keeping whole requests by 19% (§5.4).
- **Context policy and eviction policy should be tuned together.**
  - With LRU, the best chunk is the one whose histories fit the pool.
  - With schedule-aware eviction the best chunk is about three turns even when that overflows the pool. At 100 regions on the real server that computes 24% fewer tokens and cuts LLM time by 10% (simulated: 27%). With LRU the same chunk size costs 9% more.
- **Memory and scale.**
  - Chunked runs without loss in a 32k-token pool (1.8 GB of KV); full history needs 96k (5.5 GB).
  - With prompt computation held to 10 s per cycle (simulated, one call in flight, 96k pool), the supported region count is:

    | Method | Regions supported |
    |---|---|
    | full history, LRU | 16 |
    | full history, ours | 24 |
    | chunked, LRU | 54 |
    | chunked, ours with idle-time prewarm | 84 |
  - Batching the calls of a cycle is a separate gain: 4.5× with 8 calls in flight, 6× with 16.
- **Horizon.** With daily cycles, full history fills the 8,192-token context by day 27. From then on it is cut from the front every day, nothing is reused, and it costs 37 s per day against 5.4 s for chunked (10 regions). Chunked and stubbed stay flat over 154 days. No eviction policy can fix full history here (oracle: 15% hits); the context policy has to.
- **Model size.** A larger model makes context and KV management matter more (10 regions, LRU).
  - Cached full history costs 9% over stateless prompts at 1.5B, 3% at 7B, and 132% at 14B-AWQ.
  - The 14B model's KV is 3.4× larger per token, so the 24 GB card's pool shrinks to 57k tokens; LRU then keeps only 38% of the prefix.
  - Chunked stays within 5% of stateless at every size.
  - At 14B our eviction cuts full-history LLM time from 545 s to 316 s (−42%; hits 38% → 80%), at the oracle's token count. Chunked with ours and prewarm (226 s) runs 4% faster than stateless prompts while carrying history.
  - Two servers on one GPU: our eviction cuts full-history LLM time by 13%; sticky routing alone barely helps.
- **Decisions.** On history-dependent directives ("same settings as five weeks ago"), the 7B model does not do better than answering with the current setting, whatever context it is given.
  - History-dependent accuracy ranges from 33% to 52% across policies.
  - Always keeping the current setting scores 41%.
  - The no-history agent scores highest because it keeps the current setting 77% of the time.

  Only the 14B model uses the history: 28.5% without it, 45.2% with full history. Chunked and the 4-turn window lose 5–7 points against full there, near the noise floor. Model size fixes "revert to the last settings" (12% → 59% → 94% from 1.5B to 14B), but not "same as N weeks ago", which stays near 35–45% at every size.
- **End to end** (county 01031, 30 worlds, clarity3).
  - With default flags this branch reproduces the epi-abm code's epidemic outputs exactly (E1).
  - Our method cuts the LLM stage by 18% and computes 87% fewer tokens, but the cycle makespan stays at 34 s (E9): at this scale the LLM is 4–5% of a cycle.
  - With history-dependent directives, all context policies made the same decisions (E4). The three misread "same as N weeks ago" directives were all more restrictive than the target. Against a run with the targets stated explicitly they cost one extra closure-week and gave 9% fewer cases.

## 2. Setup

| | |
|---|---|
| GPU | one RTX 3090, 24 GB; vLLM at `--gpu-memory-utilization 0.90` for replays (KV pool 96,496 tokens), `--num-gpu-blocks-override` for smaller pools |
| Model | Qwen2.5-7B-Instruct, bf16, `--max-model-len 8192`, temperature 0, seed 0; Qwen2.5-1.5B-Instruct and Qwen2.5-14B-Instruct-AWQ only where stated (E7, E10, directive suite) |
| Calls | per region and cycle: one government directive and one regional interpretation (two conversations per region) |
| Workload | the committed baseline's states and cases (`baselines/fifo_strict_10cty_w30`), replayed for N regions × C cycles (`scripts/llm_replay.py`); weekly cycles unless stated |
| Timing | sum of the per-cycle LLM stages (first call start to last call end); one call in flight unless stated |
| Hit rate | the server's prefix-cache counters (blocks of 16 tokens), only for the calls of each cycle |
| Repeats | three runs each of the four headline 10-region configurations (LRU and ours, full and chunked, 32k pool): at most 0.27% apart in time, identical hit rates; one run for the other configurations |

KV per token for this model is 57,344 bytes, so 96k tokens are 5.5 GB, 32k tokens 1.8 GB and 16k tokens
0.9 GB.

Where a number comes from the simulator, the text says "simulated". Policies other than LRU and ours are
reimplemented approximations of the published systems (`runtime/kv/simqueues.py`), not their code.

## 3. What was built

| Part | Where | What it does |
|---|---|---|
| Context layer | `runtime/context/` | per-region conversation threads; policies `none`, `full`, `window`, `summary`, `chunked`, `stubbed`; template or LLM summaries; a KV budget that sizes chunks from the pool |
| Schedule hints | `runtime/kv/hints.py` | each request carries its conversation, its position in the cycle's call order, the position of that conversation's next call, and how much of the prompt the next call will reuse |
| Eviction plugin | `runtime/kv/queues.py`, `runtime/kv/vllm_patch.py`, `kvplugin/` | replaces vLLM 0.8.5's free-block queue; frees first the blocks whose conversation is not called again soonest; shared blocks (system prompts) last; `KV_GRACE` for calls that arrive out of order (§5.3) |
| Simulator | `runtime/kv/blockcache.py`, `scripts/kv_sim.py` | vLLM's block-hash prefix cache, fed with the exact token ids of a replay; LRU, ours, oracle, KVFlow-, CacheScout-, Continuum- and Mortis-like approximations, host tier, several servers, calls in flight |
| Prewarm | `--prewarm`, `--ctx-prewarm` | after a cycle's last call, recompute the next cycle's prefixes in idle time, within a token budget |
| Directive suite | `runtime/directives.py`, `scripts/directive_suite.py` | directives that refer to past settings, with ground truth, teacher-forced |
| Runtime hooks | `run_runtime.py`, `runtime/orchestrator.py`, `runtime/resources.py` | all opt-in; default flags send byte-identical requests (golden test) |

The stubbed policy adapts the in-place stub rendering of the ContextRender work
(`~/Documents/repos/pi-contextgraph`). Old turns are replaced by one-line stubs instead of being folded into
a summary. Its relevance scoring was not used: it ranks tool results by later citations, and this workload
has none, so the scores reduce to recency.

## 4. RQ1: does bounding history destroy prefix reuse, and does chunking restore it?

Real server, stock LRU, 22 weekly cycles, 96k-token pool
([fig_context_policies.png](figures/fig_context_policies.png)):

| Policy | 10 regions: LLM time | hit rate | tokens computed | KV to hold all histories | 30 regions: LLM time | hit rate | tokens computed |
|---|---|---|---|---|---|---|---|
| none (stateless) | 303 s | 44.9% | 66k | 6k | 880 s | 44.6% | 201k |
| full | 313 s | 92.7% | 80k | 96k | 1,452 s | 13.3% | 2,884k |
| full, caching off | 528 s | – | 1,105k | – | | | |
| window, 4 turns | 362 s | 20.4% | 360k | 23k | 1,041 s | 20.4% | 1,086k |
| summary (rolling, 4 turns) | 374 s | 18.6% | 409k | 28k | 1,069 s | 18.9% | 1,227k |
| chunked (auto marks) | 318 s | 84.9% | 119k | 56k | 876 s | 67.5% | 379k |

- `window` and `summary` rewrite the start of the history every cycle, so every token after the first
  change is recomputed. Their hit rate is no higher than stateless prompts.
- `chunked` keeps the prefix stable between compactions.
  - At 10 regions it is within 2% of `full`.
  - At 30 regions, where `full` no longer fits, it is within 1% of stateless prompts (876 s against 880 s).
- **The cache cliff** ([fig_cliff_r30.png](figures/fig_cliff_r30.png)). At 30 regions, full histories need 288k tokens against a 96k pool.
  - From cycle 8 the hit rate under LRU drops to 3–4%, and per-cycle time rises from 40 s to 99 s.
  - LRU with the same call order every cycle evicts exactly the conversation that is called next.

## 5. RQ2: does knowing the schedule beat recency and learned policies?

### 5.1 On the real server

Our policy is the plugin with schedule hints. 10 regions × 22 cycles unless stated; LLM time over all
cycles; prewarm runs between cycles and is not counted in the LLM time.

| Setting | Context | LRU (stock vLLM) | Ours | Ours + prewarm |
|---|---|---|---|---|
| 9.6k pool, 6 cycles | full | 94.8 s, 18.5% | 89.3 s, 52.6% | |
| 16k pool | full | 515.1 s, 5.8% | | 457.5 s, 31.4% |
| 16k pool | chunked | 333.8 s, 31.3% | | 301.1 s, 69.1% |
| 32k pool | full | 497.6 s, 13.6% | 408.5 s, 52.7% | 404.2 s, 54.5% |
| 32k pool | chunked | 306.0 s, 66.2% | 306.2 s, 66.2% | 298.5 s, 78.8% |
| 32k pool | stubbed | 343.9 s, 42.9% | 344.0 s, 42.9% | |
| 64k pool | full | 423.3 s, 46.3% | | 333.5 s, 84.5% |
| 64k pool | chunked | 317.6 s, 78.5% | | 307.9 s, 86.7% |
| 30 regions, 96k pool | full | 1,452 s, 13.3% | 1,168 s, 54.4% | 1,163 s, 55.0% |
| 30 regions, 96k pool | chunked | 876 s, 67.5% | 877 s, 67.4% | |
| 100 regions, 96k, 4 in flight | full | 3,058 s, 4.3% | | 2,791 s, 16.5% |
| 100 regions, 96k, 4 in flight | chunked | 1,221 s, 22.3% | 1,220 s, 22.3% | 1,054 s, 51.9% |
| 100 regions, 96k, 4 in flight | chunked, high mark 800 | 1,334 s, 17.1% | 1,099 s, 54.0% | |
| same, ours with `KV_GRACE=8` (§5.3) | full | | | 2,687 s, 21.0% |
| same, ours with `KV_GRACE=8` (§5.3) | chunked, high mark 800 | | 1,081 s, 56.2% | |
| 100 regions, 96k, 4 in flight | none | 862 s, 44.3% | | |
| 10 regions, 154 daily cycles, 96k, 4 in flight | chunked | 831 s, 83.0% | | 731 s, 90.7% |
| 14B-AWQ model, 10 regions, 57k pool | full | 544.5 s, 38.1% | 315.5 s, 79.7% | 311.4 s, 80.3% |
| 14B-AWQ model, 10 regions, 57k pool | chunked | 246.3 s, 77.8% | | 226.4 s, 85.6% |

Rows without `KV_GRACE` at 4 in flight were measured before the fix and understate ours (§5.3).

Other points from the same runs:
- With the plugin loaded in LRU mode, vLLM's counters are identical to stock vLLM (18.46% both), so the plugin itself changes nothing.
- A KVFlow-like whole-request mode (`KV_POLICY=conv`) gives the same result as ours on full history (408.6 s, 52.7%).
- Under LRU, reversing the call order every other cycle (serpentine) recovers most of the gain for full history: 414.4 s and 49.6% at 10 regions, and 1,186 s and 51.3% at 30 regions (ours: 1,168 s). It needs no server change, but the scheduler has to accept the reversed order.
- For chunked at 32k our policy changes nothing. The chunk marks are sized from the pool, so the histories fit and LRU keeps them.

### 5.2 In the simulator, against the optimum and published policies

The simulator replays the exact token ids of a run through a model of vLLM's block cache. Validation
([fig_sim_validation.png](figures/fig_sim_validation.png)) covered 105 replays:
- LRU, ours and the KVFlow-like mode;
- pools of 9.6k, 16k, 32k, 57k, 64k and 96k tokens;
- with and without prewarm;
- FIFO and serpentine order, and the runtime's order (government calls grouped, largest county first; §5.5);
- 10 to 100 regions, weekly and daily cycles;
- 1 to 16 calls in flight;
- one server, and two servers on one GPU with the routing each call actually took;
- Qwen2.5 1.5B, 7B and 14B-AWQ.

Results:
- **84 runs with one call in flight:** the simulated hit rate matches the server within 0.12 points over the run and 2.5 points in the worst single cycle.
- **21 runs with 4 to 16 calls in flight:** within 0.53 points over the run and 4 points per cycle. Here the simulator holds the blocks of every call in flight and issues calls in the order the replay's workers send them (§5.3).
- **One exception per cycle:** daily full history under LRU is off by 44 points on one day. On the day its histories outgrow the pool, the server tips into thrashing a day later than the model. Over the run the error is 0.5 points.
- **LLM-summary runs:** the two runs with LLM-written summaries are off by up to 6 points, because the summarizer's own calls share the server but are not in the trace.

Tokens recomputed, thousands (lower is better):

| Trace | Pool | LRU | Continuum-like | Mortis-like | CacheScout-like | KVFlow-like | Ours | Oracle |
|---|---|---|---|---|---|---|---|---|
| 10 regions, full | 32k | 955 | 697 | 697 | 524 | 524 | 524 | 524 |
| 10 regions, chunked | 32k | 634 | 402 | 342 | 254 | 254 | 215 | 212 |
| 30 regions, full | 96k | 2,886 | 2,061 | 2,059 | 1,522 | 1,522 | 1,524 | 1,522 |
| 30 regions, chunked | 48k | 798 | 638 | 408 | 424 | 424 | 406 | 389 |
| 100 regions, full | 192k | 10,463 | 8,459 | 8,448 | 7,140 | 7,140 | 7,144 | 7,140 |

The 10-region chunked trace here is the one made for the 96k pool (2,757-token marks), so it does not fit
a 32k pool. With marks sized for the pool, all policies coincide.

Figures: [fig_sim_pool_full_r10.png](figures/fig_sim_pool_full_r10.png),
[fig_sim_pool_chunked_r10.png](figures/fig_sim_pool_chunked_r10.png),
[fig_sim_pool_full_r30.png](figures/fig_sim_pool_full_r30.png),
[fig_sim_pool_full_r100.png](figures/fig_sim_pool_full_r100.png).

- **Full history.**
  - Each conversation's prompt is one contiguous block chain. Keeping or dropping whole requests by next use (KVFlow-like, CacheScout-like) is therefore already optimal, and so is ours.
  - Continuum-like pinning and Mortis-like bands hold on to blocks by a fixed retention rule rather than by next use. They recompute 18–35% more than ours on full history and up to 87% more on chunked (the Mortis-like bands matched ours on one chunked trace).
- **Chunked.**
  - Prompts share a summary prefix and differ in a tail.
  - Ours is the only policy that keeps the parts the next call reuses and drops the rest. It is within 1.4% of the oracle at 10 regions and 4.4% at 30; the whole-request policies recompute 4–18% more than ours.
- **A host-memory tier changes the picture** (LRU or ours plus 1M tokens of CPU memory, approximating SGLang's HiCache).
  - With it, every policy recomputes only first-time tokens (100 regions, full: 851k).
  - Eviction order then matters only for the GPU-to-host traffic, which the simulator does not time.
  - vLLM 0.8.5 has no host tier; LMCache would add one.

### 5.3 Calls in flight: a flaw found and fixed

With several calls in flight, calls reach the server out of planned order. Each replay worker takes the
next region and makes its government call, then its regional call. With 4 workers, the government calls
of four regions arrive together, and only then their regional calls.

- **The flaw.** Our policy drops an expectation once the largest position seen passes it, and evicts that block first. Out-of-order arrival moves that position past calls that have not arrived yet. The history the next three regional calls need was then evicted just before they came.
- **How it was found.** The simulator over-predicted our policy on the 4-in-flight runs (100 regions, full history: 21.2% hits against 16.5% measured) but not LRU. Issuing calls in the workers' order reproduced the server (16.5% against 16.5%).
- **The fix.** `KV_GRACE` (calls; default 0, the old rule): an expectation stays live until the position passes it by that many calls. Set it to 2 × calls in flight.

Simulated effect, 100 regions × 22 cycles, 4 in flight, 96k pool (tokens computed, thousands):

| Trace | LRU | Ours, no grace | Ours, grace 8 | Oracle |
|---|---|---|---|---|
| full history | 10,729 | 9,753 | 9,048 | 9,033 |
| full history, with prewarm | 9,670 | 9,363 | 8,859 | 8,856 |
| chunked, high mark 800 | 2,942 | 1,631 | 1,567 | 1,519 |
| chunked, high mark 800, with prewarm | 2,039 | 1,396 | 1,330 | 1,301 |

- With the grace, ours is within 0.2% of the oracle on full history and 3% on chunked, as with one call in flight.

On the real server (same configurations, only `KV_GRACE` changed; queue 6 against queues 1 and 4):

| Trace | Grace | LLM time | Hit rate | Tokens computed (simulated before the run) |
|---|---|---|---|---|
| full history, with prewarm | 0 | 2,791 s | 16.5% | 9,382k |
| full history, with prewarm | 8 | 2,687 s | 21.0% | 8,872k (8,859k) |
| chunked, high mark 800 | 0 | 1,099 s | 54.0% | 1,629k |
| chunked, high mark 800 | 8 | 1,081 s | 56.2% | 1,550k (1,567k) |

- **The grace works as simulated.** Tokens computed fell by 5.4% and 4.8% (simulated 5.4% and 3.9%), and LLM time by 3.7% and 1.7%.
- The simulator then matched both runs within 0.01 points of the server's hit rate.
- The gain is small here because at 100 regions the pool, not the order, is the limit (the oracle itself computes 8,856k on full history).
- Real-server numbers for ours at 4 in flight without the grace (the daily run and the other 100-region rows of §5.1) understate the policy by about this much.
- The tables simulated with one call in flight (§5.2, §6) are not affected. With the grace, the 4-in-flight results match them (chunked at mark 800: 1,567k here, 1,566k one at a time).

### 5.4 Beyond this workload: a synthetic periodic workload (W4)

`scripts/w4_synth.py` generates periodic agent traces with Qwen's chat layout and random token ids, and runs
them through the same simulator. Base: 30 conversations × 22 cycles, the same order every cycle, full
history, 150-token turns, 40-token replies, a 300-token shared system prompt, and a pool half the
largest working set. Each row changes one knob
([fig_w4_synthetic.png](figures/fig_w4_synthetic.png),
[table_w4_synthetic.csv](tables/table_w4_synthetic.csv)).

Tokens computed relative to the oracle (1.00 = optimal):

| Setting | LRU | Continuum-like | Mortis-like | CacheScout-like | KVFlow-like | Ours |
|---|---|---|---|---|---|---|
| base | 2.55 | 1.63 | 1.63 | 1.00 | 1.00 | 1.00 |
| pool 0.25× / 0.75× / 1.0× | 1.56 / 3.75 / 1.00 | 1.22 / 2.13 / 1.00 | 1.22 / 2.13 / 1.00 | 1.00 | 1.00 | 1.00 |
| turn 50 or 500 tokens; shared prefix 0 or 2,000; 10 or 100 regions | 2.33–2.64 | 1.56–1.66 | 1.56–1.66 | 1.00 | 1.00 | 1.00 |
| chunked every 2, 4 or 8 turns | 1.03–1.84 | 1.01–1.38 | 1.00–1.23 | 1.00–1.01 | 1.00–1.01 | 1.00 |
| new random order every cycle | 1.80 | 1.55 | 1.60 | 1.61 | 1.00 | 1.00 |
| 70% of regions called per cycle | 2.67 | 2.06 | 1.92 | 1.72 | 1.00 | 1.00 |
| random order and 70% called | 2.18 | 1.96 | 1.97 | 1.94 | 1.00 | 1.00 |
| same, chunked every 4 turns | 1.61 | 1.56 | 1.07 | 1.49 | 1.19 | 1.00 |

- **The real workload's ranking holds** over pool size, turn size, shared-prefix size and region count: with a fixed order, every next-use policy is optimal on full history, and fixed-retention policies (Continuum- and Mortis-like) compute about 1.6× the optimum.
- **LRU is worst when the pool is almost large enough** (3.75× at 0.75 of the working set): a cyclic scan slightly larger than the cache misses on every call, while the optimum misses on only a few.
- **Knowing the schedule matters when it is irregular.** With a new order every cycle, or only some regions called per cycle (event-driven agents), the CacheScout-like policy, which learns each conversation's period, loses its advantage: 1.6–1.9× the optimum, like the fixed-retention policies. Policies given the schedule stay optimal.
- **Knowing which part of the prompt is reused matters with compaction.** With an irregular schedule and chunked context, whole-request retention (KVFlow-like) computes 19% more than the optimum; ours, which keeps only the part the next call reuses, stays optimal.
- This workload is idealised (random tokens, no replies of varying length, one call in flight), so it shows where the policies differ, not by how much in a real deployment.

### 5.5 Hints in the runtime's real call order

The replay tool sends each region's government call and then its regional call, in county order, and the
hints carry those planned positions. That is why the replay results above hold. The runtime does not call
in that order:
- **Grouped.** Every government call of a cycle becomes ready at once, after the global forecast barrier. So all of them go first, and the regional calls follow.
- **Reordered.** A scheduler may also reorder the regions. The scheduling branch's LRCF serves the region with the longest simulation first, which is roughly the largest county. Estimate noise can swap neighbours from one cycle to the next.

The runtime's hints used the planned positions anyway. So even under plain FIFO they told the cache the
wrong next use.

**The fix (`--kv-hint-order observed`, now the default with `--kv-hints`).**
- Each call's position is where it is actually dispatched.
- Its next use is predicted at the same position in the next cycle.
- No hook into the scheduler is needed: whatever order a scheduler produces, the hints follow it once the order repeats.
- `--kv-hint-order planned` keeps the old hints.
- The idle-time warm-up now runs in the predicted order. Its hints also had the wrong next use (cycle k+2 instead of k+1), which is fixed.

**Simulated** (`scripts/hint_order.py`): recorded traces replayed in each order, one call in flight. Tokens
computed relative to the oracle, current (planned) hints → observed hints:

| Call order | 30 regions, full, 96k | 100 regions, full, 192k | 100 regions, chunked at 800, 96k |
|---|---|---|---|
| replay order (county, interleaved) | 1.00 → 1.00 | 1.00 → 1.00 | 1.03 → 1.03 |
| runtime FIFO (county, grouped) | 1.33 → 1.00 | 1.17 → 1.00 | 1.45 → 1.02 |
| runtime LRCF (largest first, grouped) | 1.58 → 1.00 | 1.35 → 1.00 | 1.57 → 1.03 |
| LRCF with estimate noise (30% neighbour swaps) | 1.56 → 1.04 | 1.35 → 1.03 | 1.57 → 1.03 |
| random order every cycle | 1.59 → 1.52 | 1.36 → 1.33 | 1.56 → 1.16 |
| (LRU, for reference) | 1.81–1.90 | 1.45–1.47 | 1.83–1.94 |

- **In the runtime's real orders the old hints lose most of the gain.** They come to 1.17–1.58× the optimum, against LRU's 1.46–1.90× in the same orders. Observed hints restore the optimum.
- **Order noise costs little.** With 30% of neighbours swapped every cycle, observed hints stay within 4%.
- **Only a random order every cycle breaks the prediction.** Exact knowledge of the next order (an upper bound, `exact` in the CSV) would stay at 1.00–1.04× there.
- With 4 calls in flight and `KV_GRACE` the same holds (observed: 1.00–1.05× except in random order; `outputs/kv_sim/hint_order.csv`).
- The 30-region chunked trace (48k pool) gives the same picture (1.22–1.30 → 1.04–1.05).

**Real server** (queue 8, `smoke_tests_3090/scripts/c3_kv_queue8.sh`: Qwen2.5-7B on the 3090, 30 regions × 22 cycles, full
history, 96k pool, one call in flight). The replay makes its calls in the runtime's LRCF order: grouped,
largest county first (`--call-layout grouped --burst-order size`). Only the eviction and the hints differ.

| Eviction, hints | Tokens computed | × oracle | Server hit rate (simulated) | LLM s/cycle, all | under pressure (cycles 7–21) |
|---|---|---|---|---|---|
| LRU (stock vLLM) | 2,884k | 1.89 | 13.34% (13.34%) | 65.9 | 78.0 |
| ours, planned hints (replay's variant, see below) | 2,020k | 1.32 | 39.30% (39.31%) | 57.8 | 66.1 |
| ours, observed hints | 1,523k | 1.00 | 54.22% (54.23%) | 53.3 | 59.4 |

The oracle (1,525k) is simulated on the same order.

- **Observed hints reach the oracle on the real server.** They compute 47% fewer tokens than LRU, and the LLM stage under cache pressure is 24% shorter (78.0 → 59.4 s per cycle).
- **Against planned hints**, observed hints compute 25% fewer tokens, and the LLM stage under pressure is 10% shorter.
- **Time falls less than tokens.** Decoding and the first 7 cycles, which fit in the pool, cost the same in every run.
- **The simulator matches all three runs** within 0.01 points of hit rate (`outputs/kv_sim/validate_q8_hint_order.csv`).
- **The planned row is milder than the runtime's old hints.** The replay numbers its own call order (largest first) and gets only the layout wrong (interleaved instead of grouped). The runtime's old hints numbered the counties in list order, so they got both wrong.
  - The replay's variant computes 1.32× the oracle. That matches the simulated FIFO row (1.33×), where the order is also right and only the layout is wrong.
  - The runtime's old hints in this order simulate to 2,403k (1.58×). Given the validation above, that number stands without a fourth run.

Earlier real-server numbers are unaffected: they come from the replay tool, whose hints matched its own
order. The runtime's end-to-end runs (E9, E4) had one county and no cache pressure, so the wrong hints
changed nothing there.

## 6. RQ3: memory and scale

**Smallest pool without loss** (real server, 10 regions × 22 cycles, LRU unless stated;
[fig_pool_sweep.png](figures/fig_pool_sweep.png)):

| Context | 16k pool | 32k pool | 64k pool | 96k pool |
|---|---|---|---|---|
| none | 303 s | 303 s | 303 s | 303 s |
| full | 515 s | 498 s | 423 s | 313 s |
| full, ours + prewarm | 458 s | 404 s | 334 s | |
| chunked | 334 s | 306 s | 318 s | 318 s |
| chunked, ours + prewarm | 301 s | 299 s | 308 s | |
| stubbed | 349 s | 344 s | 322 s | |
| window | 367 s | 363 s | 362 s | 362 s |
| summary | 377 s | 374 s | 374 s | 374 s |

- Chunked loses nothing down to a 32k pool, a third of what full history needs (1.8 GB of KV instead of
  5.5 GB). With our policy and prewarm it runs at stateless speed down to 16k.
- Full history needs the 96k pool. Our policy recovers most of the loss at 64k.

**Regions supported** (simulated from recorded replies, 96k pool, one call in flight, fitted time model:
4,578 prefill tokens/s, median error 0.9% over 610 measured cycles;
[fig_regions_supported.png](figures/fig_regions_supported.png)). Largest region count
whose prompt computation stays within the target per cycle:

| Context, eviction | ≤ 5 s | ≤ 10 s | ≤ 20 s |
|---|---|---|---|
| full, LRU | 12 | 16 | 23 |
| full, ours | 17 | 24 | 34 |
| stubbed, LRU | 23 | 39 | 78 |
| chunked, LRU | 34 | 54 | 94 |
| chunked, ours + prewarm | 55 | 84 | > 100 |
| none | 73 | > 100 | > 100 |

With one call in flight, decoding the replies costs about 1.3 s per region per cycle whatever the
context. Batching removes most of it:

**Concurrency** (30 regions × 8 cycles, chunked, real server). LLM time per cycle:
- 40.5 s with 1 call in flight;
- 13.6 s with 4;
- 9.1 s with 8;
- 6.7 s with 16.

The hit rate stays between 62% and 67% ([fig_concurrency.png](figures/fig_concurrency.png)).

Warm-then-fan-out (one call first, so the shared system prefix is cached before the rest go out together)
did not help on vLLM 0.8.5. With 8 in flight over 30 regions × 8 cycles:
- stateless prompts took 70 s against 61 s without the warm-up call;
- chunked took 81 s against 73 s.

The hit rate was the same either way (43.8% and 65.3%): vLLM V1 already reuses a prefix that a concurrent request in the same batch has just computed. The warm-up call only adds a serial step.

**Chunk size at 100 regions** (simulated; `smoke_tests_3090/scripts/sens_chunk_r100.sh`). With 200 conversations the
pool-derived high mark is 283 tokens, about one turn. Each history is then compacted every cycle and
never reused, and chunked computes more than stateless prompts (2.15M against 0.69M tokens). Tokens
computed, thousands, 96k pool:

| High mark | 283 (auto) | 500 | 800 | 1,200 | 1,800 | 4,000 |
|---|---|---|---|---|---|---|
| LRU | 2,149 | 2,298 | 2,942 | 3,882 | 5,364 | 9,193 |
| ours | 2,141 | 1,917 | 1,566 | 2,147 | 3,511 | 7,337 |
| oracle | 2,149 | 1,901 | 1,516 | 2,109 | 3,491 | 7,331 |
| ours + prewarm | 1,341 | 1,302 | 1,329 | 2,048 | 3,490 | 7,307 |

With LRU the pool-derived mark is the best choice: any larger chunk overflows the pool and thrashes.
With our policy, overflow costs only the conversations called last. A mark of about three turns is best,
27% below the best LRU setting and 3% from the oracle. This is now an option, `--ctx-high-floor`
(default off).

The real server confirms it (100 regions × 22 cycles, 4 calls in flight, 96k pool):

| High mark | LRU | Ours |
|---|---|---|
| 283 (auto) | 1,221 s, 22.3%, 2,140k computed | 1,220 s, 22.3%, 2,140k |
| 800 (`--ctx-high-floor 800`) | 1,334 s, 17.1%, 2,932k | 1,099 s, 54.0%, 1,629k |
| 283, with prewarm | | 1,054 s, 51.9%, 1,325k |

- With our policy the floor cuts tokens computed by 24% (simulated: 27%) and LLM time by 10%.
- With LRU the same floor costs 9% more time. The floor is safe only together with schedule-aware eviction.
- At the auto mark our policy alone changes nothing: each history is compacted every cycle, so there is nothing to keep.
- Prewarm at the auto mark does a little better (1,054 s) but needs idle GPU time between cycles. The floor needs none.
- Time falls less than tokens because prefill is only part of the stage. By the fitted time model, the 2,140k tokens take about 470 s of the 1,220 s; the rest is decoding and per-call overhead. The 511k tokens saved predict 112 s; 121 s was measured.

At 10 regions with a 32k pool the pool-derived mark (914) was already in the best range (914–1,500) for
every policy ([fig_chunk_sensitivity.png](figures/fig_chunk_sensitivity.png)).

**Horizon** (E8 extension: daily cycles, 10 regions × 154 days, 96k pool, 4 calls in flight, real server;
[fig_daily_horizon.png](figures/fig_daily_horizon.png)):

| Context, eviction | LLM time, 154 days | per day, days 27–153 | Hit rate | Tokens computed | Longest prompt |
|---|---|---|---|---|---|
| full history, LRU | 4,923 s | 37.3 s | 7.4% | 18,943k | 8,118 |
| stubbed, LRU | 965 s | 6.4 s | 76.6% | 1,553k | 2,886 |
| chunked, LRU | 831 s | 5.4 s | 83.0% | 1,023k | 2,873 |
| chunked, ours + prewarm | 731 s | 4.7 s | 90.7% | 559k | 2,870 |

- **Full history breaks at a daily cadence.**
  - It fills the 8,192-token context at day 27. From then on the oldest turns are dropped to fit, so the start of every prompt changes every day and almost nothing is reused (1–2% hits).
  - Even before that, its hit rate under LRU falls from 96% to 11% between days 21 and 26 as the 20 histories outgrow the 96k pool.
  - From day 27 it costs 37 s per day, 7× chunked.
- **Bounded policies stay flat.** Chunked and stubbed hold the longest prompt near 2,900 tokens and cost the same per day at day 150 as at day 20.
- **Eviction cannot rescue full history here** (simulated on the same trace). The oracle raises its hit rate only from 6.8% to 15.5%, and ours reaches 14.3%: a prompt whose start changes every day has nothing to reuse. This is a context problem, not an eviction problem.
- **For chunked, all eviction policies coincide** (simulated: LRU, ours, KVFlow-like and the oracle all compute 1,045k tokens), because its histories fit the pool. The 12% gain of "ours + prewarm" comes from prewarm alone. Prewarm spent 485k tokens of idle time to save 462k on the critical path (simulated); a daily cycle gives it a new turn to precompute every day.

**Two servers on one GPU** (E7, real server). Setup:
- two vLLM servers sharing the 3090, each with a 64k-token pool;
- Qwen2.5-1.5B, so that two copies fit;
- 30 regions × 22 weekly cycles, one call in flight per server.

Each call goes either to any free server or, with sticky routing, to the same server for a region every time.

| Context | Routing, eviction | LLM time | Hit rate | Tokens computed |
|---|---|---|---|---|
| full history | any free server, LRU | 624 s | 15.0% | 3,156k |
| full history | sticky, LRU | 619 s | 17.2% | 3,076k |
| full history | sticky, ours | 537 s | 58.8% | 1,531k |
| chunked | any free server, LRU | 462 s | 35.9% | 607k |
| chunked | sticky, LRU | 462 s | 71.6% | 387k |
| chunked | sticky, ours | 462 s | 71.6% | 387k |

- **Full history.** Sticky routing alone barely helps: each server still holds 15 regions' growing histories, more than its pool, so LRU evicts them anyway. Our eviction on top halves the tokens computed and cuts LLM time by 13%.
- **Chunked.** The chunk marks come from the pool share of each region.
  - With sticky routing a server holds only its own regions, so the automatic mark doubles (1,238 tokens against 629).
  - The prompts are longer (1,361k against 946k tokens), yet 36% fewer tokens are computed, because the hit rate doubles.
  - Our eviction adds nothing here, because each server's chunked histories fit its pool.
  - The LLM time is the same (462 s): with the 1.5B model, prefill is fast (about 16k tokens/s) and decoding dominates. At the 7B model's prefill rate, the 220k-token difference would be worth about 47 s (estimated, not measured).
- **The simulator matched all six runs** within 0.02 points of the server's hit rate, replaying each call to the server it was sent to.

**Model size** (E10, real server, 10 regions × 22 weekly cycles, one call in flight, LRU;
[fig_model_size.png](figures/fig_model_size.png),
[table_model_size.csv](tables/table_model_size.csv)). Each model runs alone on the 3090; the
14B model is the AWQ 4-bit build, the only one that fits.

| Model | KV per token | KV pool | No history | Full, cached (hit rate) | Full, no cache | Chunked (hit rate) | Prefill rate |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 28 KB | 174k | 139 s | 152 s (91.7%) | 209 s | 151 s (90.1%) | 16.3k tokens/s |
| Qwen2.5-7B | 57 KB | 96k | 303 s | 313 s (92.7%) | 527 s | 318 s (84.9%) | 4.6k tokens/s |
| Qwen2.5-14B-AWQ | 197 KB | 57k | 235 s | 545 s (38.1%) | 746 s | 246 s (77.8%) | 2.0k tokens/s |

The prefill rate is estimated from the uncached full-history run against the stateless run.

- **Cached full history costs more as the model grows:** 9% over stateless prompts at 1.5B, 3% at 7B, and 132% at 14B.
- **Why it jumps at 14B.** The 14B model stores 3.4× more KV per token than the 7B, so the same card holds 57k tokens instead of 96k.
  - 10 regions' full histories no longer fit, and LRU keeps only 38% of the prefix (7B: 93%).
  - Each recomputed token also costs 2.3× more (2.0k against 4.6k tokens/s).
- **Chunked stays within 5% of stateless prompts at every size**, because its marks follow the pool.
- **4-bit weights.** The 14B AWQ model decodes faster than the 7B in bf16 (235 s against 303 s stateless) but prefills slower, so recomputation is what grows.
- **Our eviction at 14B, on the real server** (queue 7; simulated beforehand on the LRU trace).

  | Context, eviction | LLM time | Hit rate | Tokens computed (simulated) |
  |---|---|---|---|
  | full history, LRU | 544.5 s | 38.1% | 680k (681k) |
  | full history, ours | 315.5 s | 79.7% | 223k (226k) |
  | full history, ours + prewarm | 311.4 s | 80.3% | 217k (219k) |
  | chunked, LRU | 246.3 s | 77.8% | 123k (125k) |
  | chunked, ours + prewarm | 226.4 s | 85.6% | 79k (83k) |
  | no history | 235.2 s | 44.9% | 66k |

  - Our eviction cuts full-history LLM time by 42%, the largest gain measured in this study. The oracle would compute 225k, so ours is at the optimum.
  - Chunked with ours and prewarm runs 4% faster than stateless prompts while carrying history. Prewarm spent 471k tokens of idle time on it.
  - So the larger the model, the more the KV manager matters: at 7B the same 10 regions fit the pool and ours had nothing to fix.

## 7. RQ4: what does bounding cost in decisions?

**Directive suite** (`scripts/directive_suite.py`). 20 regions × 22 cycles of regional calls only. The
target settings follow a random walk, and directives are drawn from five styles: explicit, continue,
revert, "same as N weeks ago", and conditional on the case trend. Each has ground truth.
- Each region's past settings are teacher-forced to the truth, so one wrong answer does not change later prompts.
- "Depth" is the number of weeks of history a directive needs.
- Results are in [fig_directive_depth.png](figures/fig_directive_depth.png).

| Context (7B) | All directives | History-dependent (depth ≥ 2) | Answer = current setting (depth ≥ 2) |
|---|---|---|---|
| none | 75.9% | 52.0% | 77.4% |
| full | 73.2% | 46.6% | 56.1% |
| window, 4 turns | 71.8% | 43.9% | 55.7% |
| chunked | 69.3% | 38.9% | 43.0% |
| chunked, LLM summaries | 71.6% | 43.4% | 52.5% |
| stubbed | 69.8% | 39.8% | 45.2% |
| summary | 66.4% | 33.0% | 36.7% |
| summary, LLM summaries | 71.4% | 43.0% | 47.1% |
| keep the current setting (no LLM) | 48.6% | 40.7% | 100% |

- Explicit and "continue" directives are answered correctly every time under every policy.
- On history-dependent directives no policy beats always keeping the current setting by much. The more often a policy's answer is just the current setting, the better it scores.
- With the 7B model, then, the context policy does not decide whether history-dependent directives are answered correctly. Better context alone does not help here; a model that reads the history does.
- LLM-written summaries help a little over template summaries (+2–5 points overall, +5–10 on history-dependent directives) at 1.4–8× the LLM time.

**By model size** (same suite, Qwen2.5-1.5B and 14B-AWQ against the 7B;
[table_directive_suite.csv](tables/table_directive_suite.csv),
[table_directive_by_style.csv](tables/table_directive_by_style.csv)). History-dependent
accuracy (depth ≥ 2, 221 calls per run):

| Context | 1.5B | 7B | 14B-AWQ |
|---|---|---|---|
| none | 30.3% | 52.0% | 28.5% |
| full | 42.5% | 46.6% | 45.2% |
| window, 4 turns | 35.7% | 43.9% | 39.8% |
| chunked | 38.5% | 38.9% | 38.0% |
| answer = current setting, full history | 73.8% | 56.1% | 38.0% |
| keep the current setting (no LLM) | 40.7% | 40.7% | 40.7% |

The same calls by directive style, with full history:

| Style (calls) | Keep current setting | 1.5B | 7B | 14B-AWQ |
|---|---|---|---|---|
| "same as N weeks ago" (150) | 43.3% | 38.7% | 34.7% | 44.7% |
| conditional on the case trend (54) | 46.3% | 63.0% | 75.9% | 31.5% |
| revert to the settings before the last change (17) | 0% | 11.8% | 58.8% | 94.1% |

- **Only the 14B model uses the history.**
  - Without history it scores 28.5% on history-dependent directives, and with full history 45.2% (+17 points).
  - The 7B scores best with no history, because it then mostly keeps the current setting.
- **So the context policy matters for decisions only with a model that reads the history.** At 14B, chunked loses 7 points against full history and the 4-turn window loses 5. These gaps are near the noise floor below (about 6%), so they are indicative.
- **Model size buys revert, not counting back.**
  - Revert accuracy rises from 12% to 59% to 94% with size, and stays at 88–94% under window and chunked at 14B.
  - "Same as N weeks ago" stays near keeping the current setting at every size (35–45%). Counting back through a conversation's weeks is not solved up to 14B.
- **The 14B model changes settings more readily**: its answer equals the current setting 38% of the time, against 56% for the 7B. That costs it on conditionals.
  - For "close workplaces if reported cases rose in each of the last two weeks", 36 of its 37 errors closed workplaces when the condition did not hold.
  - Those errors split evenly: in 13 only the earlier week had risen, in 11 only the latest, and in 12 neither. So it reads the conditional as an instruction to close rather than checking the trend.
  - The 7B's 76% on conditionals comes largely from keeping workplaces open, which the condition asks for in 52 of 54 calls.
- **Without history no model can check the trend.** Their conditional scores show their default instead:
  - the 7B keeps workplaces open (80%);
  - the 1.5B and 14B close them in 51 and 47 of 54 calls (0% and 17%).

**Noise floor** (measured 2026-11-24): with full history, prefix caching on against off changes 79 of
220 government replies (bf16 rounding of reused KV flips near-tie tokens), and 93.6% of decisions agree.
Decision differences between policies smaller than about 6% are within this floor.

**End to end** (E4: county 01031, eight weekly cycles, mixed directive styles). Under full, window,
chunked and no history alike:
- the five explicit and conditional directives were followed;
- the three "same as 2–4 weeks ago" directives were answered wrongly.

So decisions and simulated cases are identical across context policies: the context policy changed no
outcome.

**What the wrong answers cost.** A counterpart run states the same targets explicitly (`--directive-style rule`),
so every decision is correct. Against the mixed run with full history (county 01031, 8 weeks, 30 worlds):

| Run | Decisions correct | School-closed weeks | Work-closed weeks | Reported cases, 8 weeks |
|---|---|---|---|---|
| mixed directives, full history | 5 of 8 | 6 | 4 | 562 |
| same targets stated explicitly | 8 of 8 | 4 | 5 | 618 |

- All three wrong answers were more restrictive than the target. The model closed schools when the target closed workplaces (week 3), and closed both when the target closed only one (weeks 5 and 6).
- The extra closures gave 9% fewer cases. The difference is in weeks 5–8 (60 vs 76, 43 vs 63, 47 vs 59, 35 vs 45 cases).
- By week 7 the two epidemics have diverged enough that the government's recommended option differs too (all open in the mixed run, workplaces closed in the other).
- So the cost of a misread history here was one extra closure-week, not more cases. With one county and one seed this shows the mechanism, not a rate.
- The cycle makespan was the same (34.0 s and 34.1 s).

## 8. Prompt layout, state bulletin, LLM summaries, ablation

Real server ([table_layout_bulletin.csv](tables/table_layout_bulletin.csv)):

| Variant | LLM time | Hit rate |
|---|---|---|
| full history as alternating turns (10 regions, 96k) | 313 s | 92.7% |
| full history inline in one user message | 533 s | 4.8% |
| chunked, template summary | 318 s | 84.9% |
| chunked, LLM summary | 433 s | 78.9% |
| rolling summary, template | 374 s | 18.6% |
| rolling summary, LLM | 1,583 s | 17.3% |
| 30 regions × 8 cycles, chunked, no bulletin | 324 s | 66.6% |
| same, state bulletin first (shared by all regions) | 334 s | 52.1% |
| same, state bulletin last | 354 s | 44.7% |
| same, bulletin position auto | 354 s | 44.7% |

- **Layout decides reuse.** Re-rendering the history into one message changes the prompt start every cycle, which removes almost all reuse.
- **Bulletin position.**
  - The bulletin (one line per region, the same for all) adds tokens under any placement.
  - Placed first, it is computed once per cycle and shared, at the cost of the histories behind it; that was better here.
  - The automatic rule chose "last" because it assumed the cached histories survive between cycles. At 30 regions under LRU many do not.
  - The rule should weigh the history by its measured hit rate. The bulletin stays opt-in.

**Ablation (E11)**, 10 regions × 22 cycles, 32k pool, real server:

| Variant | LLM time | Tokens computed | Hit rate |
|---|---|---|---|
| chunked + ours + prewarm (our method) | 298.5 s | 80k | 78.8% |
| without prewarm | 306.2 s | 128k | 66.2% |
| without schedule-aware eviction | 298.1 s | 80k | 78.8% |
| without both | 306.0 s | 128k | 66.2% |
| without chunking (full history, ours + prewarm) | 404.2 s | 502k | 54.5% |
| without chunking and ours (full history, LRU) | 497.6 s | 955k | 13.6% |
| stubbed instead of chunked | 344.0 s | 242k | 42.9% |
| no history at all | 302.8 s | 66k | 44.9% |

- At this scale chunking carries most of the gain, and prewarm adds 2.5%.
- Schedule-aware eviction adds nothing on top, because the chunk marks already fit the pool. It matters when histories do not fit: full history (−18%), 100 regions (§5.1), or larger chunks (§6).
- **Prewarm cost.** It spent 295k tokens of idle time to save 48k on the critical path. It is worth it only when the GPU is idle between cycles, which in the runtime it is during the CPU simulation stage.

## 9. End to end (E1, E9)

Setup:
- the runtime on clarity3 for county 01031, with 30 worlds and strict FIFO;
- 2 CPU workers × 8 threads;
- one vLLM server at 0.70 of the GPU (an 8k-token KV pool, enough for one county) next to the forecasting worker;
- 4 weekly cycles for E1 and 8 for the rest.

Table: [table_end_to_end.csv](tables/table_end_to_end.csv).

| Run | Mean cycle | LLM stage per cycle | LLM share | Hit rate | Tokens computed |
|---|---|---|---|---|---|
| E1: epi-abm code, default flags | 30.5 s | – | – | – | 2.2k |
| E1: this branch, default flags | 29.9 s | 1.57 s | 5.2% | – | 2.2k |
| E9: full history, caching off | 34.1 s | 1.79 s | 5.2% | – | 16.1k |
| E9: full history, caching on | 34.0 s | 1.47 s | 4.3% | 80.9% | 3.1k |
| E9: chunked + ours + prewarm | 33.9 s | 1.46 s | 4.3% | 86.1% | 2.1k |

- **E1 passes.** With default flags, this branch gives epidemic outputs identical to the epi-abm code (decisions and daily cases), with the same makespan within noise.
- **E9.** Our method cuts the LLM stage by 18% against uncached full history and computes 87% fewer tokens, but the cycle makespan does not move (34.1 s against 33.9 s). At one county the LLM is 4–5% of a cycle, and on the A100 baseline it is about 1%.
- **Identical outputs.** Full history with caching on and off gave identical decisions and cases here. With 10 regions × 22 cycles, the replays found 6% of decisions differ (noise floor, §7).
- The makespan gain appears only where the LLM stage is large: many regions per GPU, daily cycles, or a larger model. With the 14B model, cached full history already takes 25 s per weekly cycle for 10 regions, against 11 s for chunked (§6).

## 10. Limitations

- **Hardware.** One RTX 3090 and vLLM 0.8.5, not the cluster's A100s and vLLM 0.34. Token counts and hit rates carry over; times scale with the GPU.
- **Approximations.** Mortis, KVFlow, CacheScout and Continuum are approximations in the simulator. The Mortis SGLang fork was not available to the project (plan, D2). The approximations follow the papers' descriptions, so a weaker approximation is not evidence against the real system.
- **Repeats.** Three runs of the four headline configurations agreed within 0.27% in time with identical hit rates (temperature 0, cache reset between runs). The other configurations ran once. The plan asked for five repeats.
- **Simulator timing.** The simulator counts tokens, not time. Times are estimated with a model fitted on 610 measured cycles (median error 0.9%).
- **Decision accuracy.** It depends on the model. The 7B model barely uses history; the 14B does, but no model up to 14B resolves "same as N weeks ago". The 14B is a 4-bit build, which may cost it some accuracy against bf16.
- **Not done.**
  - Retrieval-based context.
  - Prompt compression (LLMLingua).
  - The Jac port of the agents.
  - The cluster checks: M0 on vLLM 0.34, and E1 at 10 counties on 2 GPUs.

## 11. How to reproduce

Code on branch `context-kv`. Commands (clarity3; the queues run every configuration above):

```
python -m pytest tests/                                   # 61 tests, no GPU
bash smoke_tests_3090/scripts/c3_kv_queue.sh "A B C D E F G"               # real-server replays (RQ1-RQ4)
bash smoke_tests_3090/scripts/c3_kv_queue2.sh "A2 F2 I"                    # 30-region baselines, fan-out, end to end
bash smoke_tests_3090/scripts/c3_kv_queue3.sh                              # 1.5B model size and directive suite
bash smoke_tests_3090/scripts/c3_kv_queue4.sh                              # daily horizon, chunk floor at 100 regions, E4 rule
bash smoke_tests_3090/scripts/c3_kv_queue5.sh                              # two servers, 14B AWQ (models in /dev/shm)
bash smoke_tests_3090/scripts/c3_kv_queue6.sh                              # KV_GRACE at 100 regions, timing repeats
bash smoke_tests_3090/scripts/c3_kv_queue7.sh                              # schedule-aware eviction with the 14B model
bash smoke_tests_3090/scripts/c3_kv_queue8.sh                              # hints in the runtime's call order (§5.5)
python scripts/hint_order.py --jobs 6                     # the same, simulated over call orders (CPU)
bash smoke_tests_3090/scripts/scale_traces.sh; bash smoke_tests_3090/scripts/sens_chunk_r100.sh     # traces for the simulator (CPU)
python scripts/kv_sim.py "outputs/replay/kv*" --validate --out outputs/kv_sim/validate.csv   # own concurrency
python scripts/kv_sim.py outputs/replay/<run> --policies lru,sched,oracle --concurrency 4 --grace auto
python scripts/kv_sim.py outputs/replay/<run> --policies lru,sched,conv,learned,pin,mortis,oracle \
    --pools 32000,96496 --out outputs/kv_sim/grid.csv
python scripts/w4_synth.py --jobs 6 --plot                # synthetic workload W4 (CPU, seconds)
python scripts/plot_context.py                            # figures and tables
```

One replay by hand (vLLM with the plugin, schedule hints, prewarm):

```
KV_POLICY=sched NUM_BLOCKS=2000 REGIONS=10 CYCLES=22 POLICIES="chunked" EXTRA="--prewarm budget" \
    TAG=mine bash smoke_tests_3090/scripts/replay_local.sh
# with calls in flight, add KV_GRACE=<2 x concurrency>:
KV_POLICY=sched KV_GRACE=8 REGIONS=100 CYCLES=22 POLICIES="chunked" EXTRA="--concurrency 4 --ctx-high-floor 800" \
    TAG=mine bash smoke_tests_3090/scripts/replay_local.sh
```
