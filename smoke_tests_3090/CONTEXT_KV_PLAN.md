# Context and KV-cache management: implementation and evaluation plan

> Smoke tests and sanity checks on one RTX 3090 (clarity3), made while developing the context and KV-cache
> management. Not the evaluation.

Status (2026-11-27): M1–M8 implemented; experiments run on clarity3 (one RTX 3090, vLLM 0.8.5). What
could not be done here, and why, is listed in §6.3 and §10.7. Results: `CONTEXT_KV_RESULTS.md`. Written
2026-11-23. Owner: Savini.
Covers item 2 of the deck's Approach slide ("Context & KV cache management"). Scheduling (item 1) is
covered in `CLAUDE.md` §3b and is referenced here only where the two meet.

Status markers follow `CLAUDE.md`: `[ ]` todo, `[~]` in progress, `[x]` done.

---

## 1. Summary

- The runtime's LLM calls are stateless today, so there is no context to manage. The first job is to
  give each region a context that grows with the simulation, then bound it and reuse its KV cache.
- The main idea is **cache-aware compaction**. A sliding window or a rolling summary rewrites the start
  of the history every cycle, which throws away every cached token after it. Compacting in chunks keeps
  the prompt prefix stable between compactions, so history stays bounded and the cache stays useful.
- The second idea is **using the cycle structure**. In this workload every region's next LLM call is
  known from the task graph and the profiler, so the cache manager does not have to guess what to keep.
- We compare against published cache managers (vLLM and SGLang LRU, KVFlow, CacheScout, Continuum) and
  against **Mortis**, our group's preprint, then show what the cycle-aware additions give on top of it.
- **What was built (2026-11-26).** The schedule-aware eviction policy runs inside vLLM itself, through a
  small plugin that replaces vLLM's free-block queue (`runtime/kv/`, `kvplugin/`). The published
  policies run in a trace-driven simulator of vLLM's prefix cache, which reproduces the server's
  measured hit rates within 0.12 points with one call in flight and 0.53 with up to 16 (§10.6). The Mortis SGLang fork was not available to this project (D2).
- All changes to shared runtime code are opt-in. With default flags the runtime must reproduce the
  committed baseline exactly.
- Expect no visible change in cycle makespan at 10 counties with the 7B model: the LLM stage is 1.2 %
  of a cycle. The measurable results are at the LLM stage, in GPU memory, and in how many regions and
  cycles fit. §7.7 says where makespan can move.

## 2. Where the runtime stands

Measured from the committed run [baselines/fifo_strict_10cty_w30/](../baselines/fifo_strict_10cty_w30/)
(10 counties, 4 weekly cycles, 2 GPUs, FIFO, strict stages).

| Fact | Value | Source |
|---|---|---|
| Mean cycle makespan | 284.2 s | `summary.json` |
| LLM stage per cycle (first LLM call start to last LLM call end) | 3.5 s | computed from `trace.csv` |
| Government directive call | 344 prompt tokens, 50 output tokens, 0.545 s | `trace.csv` means |
| Regional call | 199 prompt tokens, 13 output tokens, 0.153 s | `trace.csv` means |
| History in either prompt | none | [runtime/gov_agent.py](../runtime/gov_agent.py), [runtime/regional_agent.py](../runtime/regional_agent.py) |
| Prefix caching | off (`--no-enable-prefix-caching`) | [scripts/runtime_job.sbatch](../scripts/runtime_job.sbatch) |
| LLM servers | one vLLM per GPU, each with its own cache, `--gpu-memory-utilization 0.30`, `--max-model-len 8192` | same |
| How LLM calls run | one at a time through the GPU worker that the scheduler picks | [runtime/resources.py](../runtime/resources.py) |
| Peak GPU memory of the forecasting worker | 21.0 GB | `summary.json` |
| Simulated days available | 196 (14 burn-in + 182), first decision at day 42 | `README_EPI.md`, `run_runtime.py` |

Consequences:

- At most 22 weekly cycles or 154 daily cycles fit in the data.
- `decision_consistency` in `summary.json` (0.875) compares the policy rule with the agent's choice. It
  is not the deck's "decision consistency after summarization". The new measure gets its own field.

Estimates used in this plan (to be replaced by measurements in M0):

- One cycle adds about 150 tokens to a region's context (one user turn plus one reply).
- KV cache costs about 57 KB per token for Qwen2.5-7B (28 layers, 4 KV heads, head size 128, 16-bit).
- The 0.30 reservation leaves a KV pool of roughly 150k tokens per server. The vLLM startup log gives
  the exact number.
- With those numbers, full history reaches the 8,192-token limit after about 52 cycles. Weekly runs
  never reach it; daily sync does.
- 30 counties with 22 cycles of history need about 54k tokens per server, which fits the pool. Memory
  pressure therefore appears only with more regions, daily cycles, a smaller reservation, or a larger
  model. The experiments create pressure in those ways and say so.

## 3. Research questions

| | Question | What would count as a result |
|---|---|---|
| RQ1 | Does bounding history destroy prefix reuse, and does chunked compaction restore it? | Prefill tokens per cycle and resident KV for each context policy |
| RQ2 | Does knowing the schedule beat recency-based and learned cache policies, and how close does it get to the optimum? | Hit rate and LLM-stage time against KV pool size, with an oracle as the upper bound |
| RQ3 | How much GPU memory does the LLM need, and how many regions and cycles fit in a fixed budget? | Smallest reservation without loss; largest region count and horizon per method |
| RQ4 | What do bounding and prompt re-layout cost in decisions and epidemic outcomes? | Agreement with full history, accuracy on history-dependent directives, change in simulated cases |

## 4. Prior methods and how we use them

### 4.1 Cache management

| Method | Idea | Role here | How we run it (planned → done) |
|---|---|---|---|
| No cache | recompute every prompt | lower bound | vLLM, caching off |
| vLLM automatic prefix caching | reuse identical prompt prefixes, evict least recently used | stock-server baseline | vLLM, caching on; simulator `lru` (validated) |
| SGLang radix cache + HiCache | prefix tree, GPU pool plus host-memory pool, LRU | stock-server baseline with a host tier | ~~Mortis fork~~ → simulator `lru+host` |
| KVFlow (NeurIPS 2025) | keep the caches of agents that run soon, using the workflow graph; prefetch from host | closest published workflow-aware policy | ~~Mortis fork~~ → vLLM plugin `conv` (exact steps-to-execution per conversation) and simulator `conv`, `conv+host` |
| CacheScout (2026) | learns call transitions online | learned-policy baseline | ~~Mortis fork~~ → simulator `learned` (approximation) |
| Continuum (2025) | pins KV across tool gaps with adaptive time limits | time-based baseline; our gaps are the CPU stage | ~~Mortis fork~~ → simulator `pin` (approximation) |
| Static-Adapter | fixed prompt layout, static parts first | layout baseline | our prompts are already static-first; the layout ablation uses `--ctx-layout inline` (no re-layout) instead |
| **Mortis** (our preprint) | compiler classifies each prompt component, re-lays the prompt, and plans retention, eviction and prefetch | strongest baseline and the base we extend | ~~Mortis fork~~ → simulator `mortis` (bands, learned P and time-to-use, 60 % retention; approximation) |
| Mortis + cycle-aware additions | this plan (§5) | our method | vLLM plugin `sched` + idle-time prewarm (real server), simulator `sched` |
| Oracle | evict the entry whose next use is farthest away | upper bound | simulator `oracle` (Belady on the real future trace) |
| PBKV (2026), LMCache | K-step forecast; host/disk offload on vLLM | optional | host tier modelled by `+host` in the simulator; not run on the server |

### 4.2 Context policies

| Policy | Prompt holds | Role |
|---|---|---|
| `none` | this week only | today's behaviour |
| `full` | every past turn | reference for decisions; upper bound on cost |
| `window` | last W turns | standard truncation baseline |
| `summary` | rolling summary + last W turns | standard summarization baseline |
| `chunked` | append-only up to a budget, then compact the oldest chunk | our policy |
| `stubbed` | like `chunked`, but the oldest turns are replaced in place by one-line stubs (reply kept), folded into the summary only when the stubs pass a cap | added 2026-11-26: the "context as a rendered view" idea of the group's ContextRender work (pi-contextgraph), adapted (§5.8) |
| summaries written by the LLM (`--ctx-summary llm`) | instead of the template summary, for `summary` and `chunked` | added: compaction cost and decision quality |
| retrieval (MemGPT-style), prompt compression (LLMLingua) | optional | not done (cut order, §9) |

### 4.3 Routing between the two servers

Free-GPU routing (today) against sticky prefix affinity, as in Preble and the SGLang router.

### 4.4 Mortis and what it leaves open

Mortis targets agent programs written in Jac byLLM. Its compiler labels every prompt component as
CONST, COPY, RESP, EXTEND or VOLATILE and derives its lifetime. At run time it reorders components to
expose longer shared prefixes, and it ranks cached prefixes in bands (planned, unclassified, transient,
retired) using a predicted next call and arrival time. It is built on an SGLang fork
(v0.5.10.post1) with a GPU pool and a host pool. In the paper, re-layout gave most of the gain
(1.30× alone, 1.45× with scheduling, geometric mean of job completion time).

Our prompts map onto its classes directly:

| Prompt part | Class |
|---|---|
| System text, JSON schema, policy rule | CONST |
| County name, FIPS, population | COPY |
| The county's past turns | EXTEND |
| Directive passed from the government call to the regional call | RESP |
| This week's state, forecast table, date | VOLATILE |

What the paper does not cover, and this plan adds:

- **Compaction.** An EXTEND component grows without bound. Mortis has no summarization or bounding.
- **Exact schedules.** Mortis predicts the next call with a learned automaton and a gap distribution.
  Here the task graph gives the next call with certainty and the profiler gives its time.
- **Concurrency and memory shared with non-LLM GPU work.** The paper has no admission control, and
  its main results use one GPU dedicated to the LLM.
- **Several servers.** Affinity routing is outside its scope.

These claims of novelty are provisional. PBKV, Penelope, CacheWise and WAKMan (all 2026) were seen only
as search summaries and must be read before any of this is written up.

## 5. Design

### 5.1 Context model

Each county keeps one conversation per agent role. A cycle adds one user turn (state, directive or
forecast table) and one reply. The prompt for cycle k+1 is the prompt for cycle k, plus its reply, plus
the new turn. That is append-only by construction, and the server has already computed the KV for
everything except the new turn.

Prompt order, most stable first:

1. Global static text (system prompt, schema, rule).
2. County profile.
3. Summary of compacted cycles.
4. Past turns since the last compaction.
5. This week's turn.

An optional weekly **state bulletin** (one line per county, identical for every county in a cycle) gives
the cross-region shared prefix that the deck promises. It conflicts with item 4 for the front position:
the bulletin is shared across counties but changes every cycle, while the history is stable across
cycles but private to a county. A cost rule picks the order each cycle: bulletin first while
`(N-1) × bulletin tokens` exceeds `N × cached history tokens`, history first after that. On the Mortis
fork its re-layout makes this choice.

The context store lives in the orchestrator, because workers are stateless. It is written to
`context_<fips>.jsonl` in the run folder.

### 5.2 Chunked compaction

- Two thresholds per county, in tokens: a high mark and a low mark.
- When the history passes the high mark, the oldest turns are folded into the summary until the history
  is at the low mark. Between compactions nothing before the newest turn changes.
- The summary is a deterministic template first (weeks covered, closures per week, case range and
  trend). An LLM-written summary is a second variant.
- Compaction runs **during the CPU stage**, when the LLM servers are idle. It ends with a one-token
  call that warms the new prefix, so the next cycle starts with a warm cache and the makespan cost is
  zero in strict mode.
- Counties compact in different cycles, so the recompute load per cycle stays flat.
- The marks come from the KV budget (§5.5), not from a hand-picked number.

### 5.3 Making history matter

Today the directive states the answer outright, so every context policy would score 100 % agreement and
RQ4 would be empty. Directives therefore get a style setting:

| Style | Example | History needed |
|---|---|---|
| explicit | "Schools closed, workplaces open." | none |
| continue | "Keep last week's measures." | 1 cycle |
| extend | "Extend the school closure one more week." | 1 cycle |
| revert | "Return to the measures in place before the last change." | variable |
| conditional | "Close workplaces if cases rose in each of the last two weeks." | 2 or more cycles |

A deterministic resolver computes the correct settings from the full log, which gives ground truth
without a human. In the replay suite the directives are generated from templates. In the real runtime
the government prompt receives last week's order and is allowed to refer to it. Default: `explicit`.

### 5.4 Reusing KV

- Turn prefix caching on in the vLLM job (variable in the sbatch script, default off).
- **Affinity:** each county's LLM calls always go to the same server. Tasks get an optional affinity
  field that schedulers may honour.
- **Burst order:** all counties are served in a burst once per cycle. Serving them in the same order
  every cycle is the worst case for LRU when the pool is smaller than the total. Reversing the order on
  alternate cycles lets plain LRU hit whatever is still resident. It costs nothing and is tested as its
  own factor.
- **Warm, then fan out:** when many calls share a cold prefix, send one first and the rest after it,
  since concurrent cold calls cannot share. To be confirmed by measurement.

### 5.5 KV budget and concurrency

- KV bytes per token: `2 × layers × KV heads × head size × bytes per value`.
- Pool tokens: read from the server at start-up.
- Per-conversation high mark: `pool tokens × retention share / (conversations on that server + requests
  in flight)`, capped by the context length. Each in-flight prompt is at most one history plus a turn,
  so it is counted like one more conversation. Low mark: half the high mark.
- The concurrency limit is the largest value that keeps the active reserve inside the pool.
- vLLM has no option to change what it evicts, but its V1 eviction order is one Python object, the
  block pool's free-block queue. The plugin of §5.6 replaces that object, so eviction control runs on
  the stock vLLM server (0.8.5) without the Mortis fork.

### 5.6 Schedule-aware eviction (implemented, `runtime/kv/`)

**Hints.** Every LLM request carries a hint in its OpenAI `request_id` (`kv|conv|seq|next|keep|nonce`):

- `conv`: the conversation, `<county>/<role>`;
- `seq`: its planned position in the call order;
- `next`: the planned position of the conversation's next call;
- `keep`: how many leading chat messages that next call will start with, where -1 means all of them plus
  this reply.

The runtime knows all of this from its task graph, and serpentine order is included. `keep` comes from
a dry run of the next cycle in the context manager: copy the thread, append this turn, let the policy
compact, and compare the two prompts. So a compaction that is about to happen marks the old history as
not reused. A server without the plugin ignores the hint.

**Policy.** The plugin (`kvplugin/sitecustomize.py` → `runtime/kv/vllm_patch.py`) wraps three methods of
vLLM's `KVCacheManager` (`__init__`, `get_computed_blocks`, `free`) and replaces the block pool's
free-block queue with `runtime/kv/queues.ScheduleQueue`.

When a request frees its blocks:
- Each block inside the part its next call reuses records {conversation: planned position of that next
  call}; blocks after that point drop the conversation.
- A block freed by two or more conversations is shared text (the system prompts) and is kept longest.
- An expectation whose position passes without the block being reused is dropped.

Eviction then takes blocks in this order:
1. empty blocks;
2. blocks no conversation will reuse;
3. blocks without a hint (LRU);
4. the block whose next planned use is furthest away (Belady on the planned schedule), deeper blocks
   first;
5. shared blocks.

Mode `conv` keeps a whole request for its conversation, with no classification: KVFlow's
steps-to-execution at agent granularity. Mode `lru` reproduces stock vLLM; it served to check that the
plugin changes nothing (identical counters, §10.6).

**Prewarm.** After a cycle's LLM work, during the CPU stage when the LLM servers are idle, the runtime
(`--ctx-prewarm`) or the replay (`--prewarm`) sends each conversation's next prefix as a one-token call
(`add_generation_prompt` off), in next-call order. `budget` mode stops at 60 % of the pool.

**Mortis-style inputs.** This is the plan's original §5.6 with exact inputs: probability 1 for each
county's next call (task graph), the planned position instead of a learned time, and compaction marking
the old history as not reused. The simulator's `mortis` approximation uses learned values instead (§4.1).

### 5.6b Cycle-aware predictions for the Mortis runtime (original plan; not run, D2)

Mortis ranks a cached prefix by `probability × cached tokens / time until use`. We supply those inputs
from the runtime instead of learning them:

- probability 1 for each county's next directive and regional call, taken from the task graph;
- arrival time from the scheduler's moving-average task times (the profiler in `CLAUDE.md` §2);
- at compaction, the old history tail is marked retired at once and the new prefix is marked planned.

This is the point where the scheduling half and the context half of the project connect.

### 5.7 Two serving backends

| Backend | Why | Used for |
|---|---|---|
| vLLM (current) | keeps the committed baseline comparable | context policies, reuse, affinity, memory sweep, end-to-end runs |
| Mortis SGLang fork | real eviction control, host tier, published baselines already implemented | cache-policy comparison |

Feeding Mortis from this runtime has two routes:

- **Hand-written descriptor** for the two Python prompts. Fast, and it keeps prompts identical across
  backends. This is the default route.
- **Port the two agents to Jac byLLM** so the compiler emits the descriptor. This exercises the paper's
  method on a new workload, but byLLM generates its own prompts, so decisions and baselines change.
  Stretch goal, or the default route if the fork only accepts compiled descriptors.

### 5.8 Stubbed context, from the ContextRender work (added 2026-11-26)

The group's context-rendering project (pi-contextgraph, "Context as a Graph: Rendering the Context
Window as a View") treats the prompt as a rendered view of a history graph. Items that are not selected
stay in their original position as short stubs, and renderings are kept stable so the KV cache survives.

Its scoring signals do not apply here: reuse is measured by identifiers cited in tool results, and this
workload has no tool results. The rendering idea does apply. `stubbed` works like `chunked`, with three
differences:
- Past the high mark, the oldest full turns get their user message replaced in place by a one-line stub
  (date and case figure). The reply, which holds the decision, is kept.
- Stubs are never restored.
- Stubs are folded into the summary only when they pass a cap (half the high mark).

Per-week detail therefore stays in its position longer than with a summary, at the same prefix stability
as `chunked`. The directive suite (§5.3) tests whether that helps on look-back directives.

### 5.9 History-dependent directives (implemented, D1 opt-in)

`runtime/directives.py` phrases a target setting in one of five styles:
- explicit;
- "keep the current settings";
- "return to the settings before the most recent change";
- "same settings as N weeks ago";
- "close workplaces if cases rose in each of the last two weeks".

Only styles that resolve to the target are used, and the module also returns the ground truth and the
look-back depth.

- `scripts/directive_suite.py` runs regional calls only, against a seeded random-walk target per region,
  with teacher forcing: past turns hold the correct settings.
- In the runtime, `--directive-style mixed` rephrases the government's target (the policy rule's choice)
  and logs `directive_correct` per decision.
- The default stays `explicit`, so the government prompt and outputs are unchanged.

## 6. Implementation

### 6.1 Files

Status: [x] done, [ ] planned.

| | File | Change |
|---|---|---|
| [x] | `runtime/context/` (new) | store, builder, six policies (incl. `stubbed`), template and LLM summaries, layouts, state bulletin, token estimates, KV budget, manager with keep dry run and warm-up prefixes |
| [x] | `runtime/directives.py` (new) | history-dependent directive styles, ground truth (the planned `resolver.py`) |
| [x] | `runtime/kv/` (new) | schedule hints, eviction queues (LRU, schedule-aware), simulator-only queues (oracle, KVFlow/CacheScout/Continuum/Mortis-like), vLLM-equivalent block cache with host tier, vLLM patch |
| [x] | `kvplugin/sitecustomize.py` (new) | loads the eviction policy into every vLLM process when `KV_POLICY` is set |
| [x] | [runtime/llm_client.py](../runtime/llm_client.py) | message-list input, cached tokens, `/metrics` scrape, prefix-cache reset, optional hint and chat options |
| [ ] | [runtime/llm_client.py](../runtime/llm_client.py) | SGLang/Mortis backend switch (fork not available, D2) |
| [x] | [runtime/regional_agent.py](../runtime/regional_agent.py), [runtime/gov_agent.py](../runtime/gov_agent.py) | prompt text in plain functions (unchanged strings); message-list entry points |
| [x] | [runtime/orchestrator.py](../runtime/orchestrator.py) | context store, affinity, burst order, LLM input log, metrics snapshots, KV hints, idle-time prewarm thread, directive styles, state bulletin |
| [x] | [runtime/resources.py](../runtime/resources.py), [runtime/tasks.py](../runtime/tasks.py), [runtime/schedulers/fifo.py](../runtime/schedulers/fifo.py) | opt-in `llm` resource: N LLM threads in the orchestrator process (`--llm-concurrency`) |
| [x] | [runtime/metrics.py](../runtime/metrics.py), [scripts/compare_runs.py](../scripts/compare_runs.py) | LLM-stage time, prefill tokens, hit rate, context stats; decision agreement across policies |
| [x] | [run_runtime.py](../run_runtime.py) | flags below |
| [x] | [scripts/runtime_job.sbatch](../scripts/runtime_job.sbatch), [scripts/replay_job.sbatch](../scripts/replay_job.sbatch) | `PREFIX_CACHE`, `GPU_MEM_UTIL`, `MAX_MODEL_LEN`, `LLM_ARGS`, `KV_POLICY`, `NUM_BLOCKS` |
| [x] | `scripts/llm_replay.py` | replay; hints, prewarm, warm-then-fan-out, request trace, recorded backend, new context options |
| [x] | `smoke_tests_3090/scripts/replay_local.sh`, `smoke_tests_3090/scripts/runtime_local.sh`, `smoke_tests_3090/scripts/c3_kv_queue*.sh` | the clarity3 runs (one or more servers on one GPU; end-to-end runtime) |
| [x] | `runtime/llm_fake.py` | fake LLM with a simulated LRU prefix cache |
| [x] | `scripts/kv_sim.py`, `scripts/rebuild_trace.py`, `scripts/fit_time_model.py` | simulator over recorded traces (policies, pools, orders, prewarm, servers), validation, time model |
| [x] | `scripts/directive_suite.py` | E4 suite |
| [x] | `scripts/plot_context.py` | figures and tables |
| [x] | `tests/` | 47 tests: golden requests, prefix stability, compaction, keep prediction, KV queues and block cache, directives, runtime with a fake pool (hints, prewarm, LLM resource), replay, simulator streams |

No change to model code (`abm_nets.py`, `covid_abm/`, `agent_torch/`).

### 6.2 Flags (defaults keep today's behaviour)

| | Flag | Values | Default |
|---|---|---|---|
| [x] | `--context` | `none`, `full`, `window`, `summary`, `chunked`, `stubbed` | `none` |
| [x] | `--ctx-window` | turns | 4 |
| [x] | `--ctx-high`, `--ctx-low` | tokens, or `auto` from the KV budget | `auto` |
| [x] | `--ctx-high-floor` | with `auto`: high mark at least this many tokens (about 3 turns with schedule-aware eviction, §10.6) | 0 (off) |
| [x] | `--ctx-retention` | share of the KV pool for idle histories (auto marks) | 0.6 |
| [x] | `--llm-affinity` | `off`, `sticky` | `off` |
| [x] | `--burst-order` | `fifo`, `serpentine` | `fifo` |
| [x] | `--max-model-len`, `--kv-pool-tokens`, `--gpu-mem-util` | budget inputs (set by the batch script) | 8192, from log, 0.30 |
| [x] | `--no-llm-metrics` | skip `/metrics` scraping | scraping on |
| [x] | `--directive-style` | `explicit`, `mixed`, `rule` (the mixed run's targets stated explicitly) | `explicit` |
| [x] | `--state-bulletin` | `off`, `first`, `last`, `auto` | `off` |
| [x] | `--ctx-layout` | `turns`, `inline` | `turns` |
| [x] | `--ctx-summary` | `template`, `llm` | `template` |
| [x] | `--ctx-prewarm` | `off`, `compacted`, `all` | `off` |
| [x] | `--kv-hints` | send schedule hints (for the plugin; `KV_POLICY` on the server) | off |
| [x] | `KV_GRACE` (server env) | calls a planned call may arrive late with several in flight; use 2 × calls in flight (results §5.3) | 0 |
| [x] | `--kv-hint-order` (runtime) | hint positions: `observed` = dispatch order, next cycle predicted to repeat it; `planned` = the county-order plan (results §5.5) | observed |
| [x] | `--call-layout`, `--hint-order`, `--burst-order size` (replay) | replay the runtime's call order (all government calls, then all regional; largest county first) with observed hints | interleaved, planned, fifo |
| [ ] | `--llm-backend` | `vllm`, `sglang` | `vllm` (fork not available) |
| [x] | `--llm-concurrency` | 0 = through GPU workers as today; N = N LLM threads | 0 |

### 6.3 Milestones

Effort figures were rough estimates in working days. Status as of 2026-11-27.

- [~] **M0 Ground truth.** Done on clarity3's vLLM **0.8.5** (2026-11-24). The cluster checks on vLLM 0.34 were not done: the work moved to clarity3, where the GPU was free.
  - Both flags exist.
  - `/reset_prefix_cache` is served under `VLLM_SERVER_DEV_MODE=1`.
  - The pool size is logged as `GPU KV cache size: N tokens`.
  - The metrics are `vllm:gpu_prefix_cache_hits`/`_queries`, `vllm:gpu_cache_usage_perc` and `vllm:num_preemptions_total`.
  - `cached_tokens` is left out of a response when it is 0.
  - vLLM exposes no eviction control. The plugin (§5.6) replaces the free-block queue instead.
  - The Mortis fork was not available (D2).
- [x] **M1 Instrumentation and reproduction.**
  - Done: cached tokens, `/metrics` per cycle, LLM-stage time, prefill tokens and hit rate in `summary.json`, and `llm_inputs.jsonl`.
  - A golden test pins the stateless request bodies.
  - E1 (default flags against the epi-abm code, end to end): clarity3 run, §10.6.
- [x] **M2 Context layer.** Store, builder, six policies, template and LLM summaries, layouts, state
  bulletin, overflow guard, keep dry run.
- [x] **M3 Replay harness and directive suite.** `scripts/llm_replay.py` (vLLM, fake and recorded
  backends, request traces), `scripts/directive_suite.py`, `runtime/directives.py`.
- [x] **M4 Reuse on vLLM.** Prefix caching, sticky affinity, serpentine order, warm-then-fan-out, idle-time prewarm, and schedule hints with the eviction plugin. The exit check was revised: with history, caching changes outputs (§7.6). The noise floor was measured instead.
- [x] **M5 Cache simulator.** `runtime/kv/blockcache.py`, `scripts/kv_sim.py`.
  - Policies: LRU, ours, oracle, and KVFlow-, CacheScout-, Continuum- and Mortis-like approximations.
  - Also models a host tier and several servers.
  - Models calls in flight (held blocks, the workers' arrival order).
  - Validated against vLLM on 105 replays (§10.6).
- [ ] **M6 Mortis backend.** Not done: the fork was not available (D2). Two parts replace it: the schedule-aware policy runs inside vLLM (§5.6), and a Mortis-like approximation runs in the simulator.
- [x] **M7 Budget and concurrency.** Auto marks from the pool, `--ctx-high-floor`, bounded LLM concurrency (`--llm-concurrency`), pool sweep, and `KV_GRACE` for calls that arrive out of order.
- [x] **M8 Experiments, figures, write-up.** `CONTEXT_KV_RESULTS.md`, `scripts/plot_context.py`.

## 7. Evaluation

### 7.1 Workloads

| | Workload | Purpose |
|---|---|---|
| W1 | 10 counties, 4 weekly cycles, real runtime (the baseline setting) | no regression, correctness |
| W2 | 10 counties, up to 22 weekly cycles, real runtime | history growth; reference trajectory for replay |
| W3 | replay built from W2: 10, 30, 100, 300 regions; 22 weekly or 154 daily cycles | scale and memory pressure |
| W4 | synthetic periodic workload with tunable region count, turn size, shared-prefix size and gap | generality beyond this simulation (stretch); done in the simulator (`scripts/w4_synth.py`), with call order and skipped calls instead of gap |

Replay keeps the burst-then-idle timing. If idle gaps are shortened to save GPU time, the factor is
reported, because Continuum's time limits depend on real time.

### 7.2 Systems compared

| | Backend | Context | Cache policy | Extras |
|---|---|---|---|---|
| A0 | vLLM | `none` | off | committed baseline |
| A1 | vLLM | `full` | off | cost of carrying history |
| A2 | vLLM | `full` | LRU | |
| A3 | vLLM | `window` | LRU | |
| A4 | vLLM | `summary` | LRU | |
| A5 | vLLM | `chunked` | LRU | affinity, serpentine order, idle compaction |
| B0 | fork | `full` and `chunked` | SGLang LRU | |
| B1 | fork | same | KVFlow | |
| B2 | fork | same | CacheScout | |
| B3 | fork | same | Continuum | |
| B4 | fork | same | Static-Adapter | |
| B5 | fork | same | Mortis | |
| B6 | fork | `chunked` | Mortis + cycle-aware | our full method |
| C0 | simulator | all | oracle | upper bound |

The system-level comparison from the deck uses the same history workload on both sides: the team's best
scheduler with A1 ("scheduling alone") against the same scheduler with A5 or B6.

**As run (2026-11-27).**
- The B rows (the fork) were not run (D2).
- On vLLM, the eviction policies ran through the plugin: stock LRU, `lru` (the plugin in LRU mode), `sched` (ours) and `conv` (KVFlow-like).
- The other published policies and the oracle ran in the simulator, which was validated against the server.
- Our full method is `chunked` + `sched` + prewarm, with `--ctx-high-floor` at scale.
- The end-to-end runs used FIFO, the only scheduler on the branch.

### 7.3 Metrics

| Metric | Definition |
|---|---|
| Prefill tokens computed | prompt tokens minus cached tokens, summed per cycle |
| Token hit rate | cached tokens / prompt tokens |
| LLM-stage time | first LLM call start to last LLM call end in a cycle |
| Job completion time | directive start to regional reply for one county in one cycle (Mortis's measure) |
| Resident KV | peak pool use reported by the server (GPU pool, and host pool on the fork) |
| Regions supported | largest region count with LLM-stage time under a fixed target at a fixed pool |
| Horizon supported | cycles completed before a context overflow or fallback |
| Context consistency | share of decisions equal to the `full` reference, under teacher forcing |
| Resolver accuracy | share of decisions equal to the resolver's ground truth, by look-back depth |
| Epidemic deviation | mean absolute difference in cumulative cases per 100k against the `full` run |
| Compaction overhead | tokens and seconds spent on summaries and warm-up calls |
| Cycle makespan, speedup, utilisation | as in `CLAUDE.md` §4 |

### 7.4 Experiments

| | Question | Setup | Output |
|---|---|---|---|
| E1 | Do default flags reproduce the baseline? | W1, A0 on the new branch | fingerprint match; makespan within noise |
| E2 | What does history cost, and what does reuse give back? | W1, W2; A0, A1, A2 | prefill tokens per cycle against cycle index |
| E3 | RQ1: bounding against reuse | W3; A2–A5 | resident KV against prefill tokens per cycle, one point per policy |
| E4 | RQ4: decisions | W3 teacher-forced, W2 end to end; A2–A5 | accuracy against look-back depth; consistency; epidemic deviation |
| E5 | RQ2: cache policies under pressure | W3 at 30, 100, 300 regions; B0–B6, C0 | hit rate and LLM-stage time against pool size |
| E6 | RQ3: scale | W3; best of A and B | regions supported; horizon supported |
| E7 | Routing, order, concurrency | W1/W3 on two servers | affinity on/off; fifo against serpentine; concurrency 1, 4, 8, 16 |
| E8 | RQ3: GPU memory | W2; vLLM reservation swept down from 0.30 | smallest reservation without loss, per policy |
| E9 | System level | W1, W2; FIFO and best scheduler, with and without our method | makespan, speedup, utilisation |
| E10 | Sensitivity | model size (7B against a 32B quantised model), turn size, chunk size, weekly against daily | where the LLM stage becomes a large share of the cycle |
| E11 | Ablation | our method with each part removed | contribution of layout, affinity, chunking, idle compaction, exact predictions |

Must have: E1–E5 and E9. The rest in the cut order of §9.

### 7.5 Method

- Temperature 0, fixed seeds, same counties, model and hardware in every comparison.
- Token counts are deterministic. Timings are repeated five times in replay and three times end to end,
  and reported as mean with spread.
- **Teacher forcing** in replay: every policy sees the recorded states and the reference past
  decisions, so one early disagreement does not change later inputs. End-to-end runs show the
  compounded effect.
- Simulator results are labelled as simulated. Policies reimplemented in the simulator are described as
  approximations of the published systems.
- GPU use follows `CLAUDE.md` §7: at most two GPUs in batch jobs. Replay needs one.

### 7.6 Correctness checks

- Default flags: decisions and epidemic outputs identical to the committed baseline.
- Stateless prompts (`none`), caching on against off: identical outputs (measured on clarity3: 440/440
  replies identical).
- **With history, prefix caching changes outputs** (measured 2026-11-24, clarity3, `full`, 10 × 22: 84 of
  440 government replies differ between cache on and off, from cycle 1). Reusing cached KV instead of
  recomputing it changes bf16 rounding; at temperature 0 a near-tie token flips and the difference
  propagates through the history. So identity cannot be required for history + caching, and it also
  cannot be guaranteed across schedulers once caching is on (the call order decides what is cached).
  Instead: report the **noise floor**, the agreement between cache on and off for the same policy, with
  `--directive own` so decisions see the government text, and judge policy differences (RQ4) against
  it. Check whether the cluster's vLLM has a deterministic (batch-invariant) mode that removes this.
  The project rule in `CLAUDE.md` §2 (identical outputs across strategies) holds for the committed
  configuration (stateless prompts, caching off), not for history + caching.
- Across context policies, across backends, and with Mortis re-layout the prompt differs, so identity
  is not required. Agreement is reported instead.

### 7.7 What to expect

- **Makespan at 10 counties, 7B model:** within noise. The LLM stage is 3.5 s; cycle makespans in the
  baseline run already range from 275 to 299 s.
- **LLM stage:** with `full` history and caching, prefill per cycle should stay near one turn instead
  of growing with the cycle count. `window` and `summary` should bound memory but recompute most of the
  prompt every cycle. `chunked` should sit close to `full` on recompute and close to `window` on memory.
- **Memory pressure:** absent at the project's scale with the 0.30 reservation. It is created by
  scaling regions in replay, by daily cycles, or by shrinking the pool.
- **Where makespan can move:** a larger model. The Mortis paper measured 1,292 prefill tokens per
  second for a 32B quantised model on one A40. At that rate, 30 counties × 2 calls × 3,000 tokens of
  uncached history is about 140 s per cycle, half of today's cycle. The A100 rate is unknown; E10
  measures it.
- **Cache policy:** in the Mortis paper most of the gain came from layout, little from eviction and
  prefetch. The same may hold here, which would make E3 the main result and E5 a smaller one.

## 8. Open decisions and risks

| | Decision | Recommendation | Who has to agree | Status (2026-11-27) |
|---|---|---|---|---|
| D1 | History-dependent directives (§5.3) | yes, behind `--directive-style` | team; it changes the government prompt | implemented, opt-in (default `explicit`) |
| D2 | Use of the Mortis fork and its baseline implementations in a class project | yes if permitted; otherwise simulator only | Mortis co-authors and advisor | fork not available; simulator approximations, and our policy inside vLLM |
| D3 | Hand-written descriptor or Jac port | hand-written first | Savini, after M0 | moot without the fork; schedule hints in `request_id` instead |
| D4 | LLM resource with bounded concurrency, and task affinity | opt-in flags | scheduler owners | implemented, opt-in (`--llm-concurrency`, `--llm-affinity`); scheduler owners to review |
| D5 | Larger model for E10 | one quantised 32B model, sensitivity only | team; needs disk space on Turbo | 14B AWQ and 1.5B on clarity3 (a 32B model does not fit a 24 GB GPU with a useful KV pool) |
| D6 | State bulletin in the prompts | yes, opt-in | team | implemented, opt-in; the automatic placement rule needs the history hit rate (results §8) |
| D7 | New baseline runs with history (A1) | required for a fair comparison | team | done in replay and for county 01031 end to end; the 10-county A100 run is for the team |

Risks:

- The fork may not accept descriptors or predictions from a non-Jac client. Fallback: Jac port, or the
  simulator for the policy comparison.
- vLLM and SGLang share each GPU with a forecasting worker through MPS. SGLang's memory settings under
  MPS are untested here.
- Decisions on vLLM and on SGLang may differ slightly for the same prompt. Comparisons stay within one
  backend.
- A reader may object that the LLM is 1.2 % of the cycle. E10 and the replay scales answer where it
  matters; the write-up should state the 1.2 % figure itself.
- The networks and virtual environments are not in git. End-to-end runs need access to them on Great
  Lakes; the replay harness needs only an LLM server and one GPU.

## 9. Order of work and cut order

Order: M0, M1, M2, M3, M4, then M5 and M6 in parallel, M7, M8.

If time runs short, drop in this order:

1. Jac port of the agents.
2. E10 model-size sensitivity and W4.
3. Optional baselines: PBKV, LMCache, retrieval, prompt compression.
4. LLM-written summaries (keep the template summary).
5. Bounded-concurrency resource (keep affinity and burst order).
6. Fork experiments, leaving the policy comparison in the simulator. This weakens RQ2 most and is the
   last thing to give up.

## 10. Status and how to run

### 10.1 What exists (branch `context-kv`)

The file list is §6.1 and the flags are §6.2. Tests: `python -m pytest tests/` (61 tests; no GPU, torch or LLM
server needed).

Changes to existing runtime files are opt-in. With default flags the request bodies are byte-identical
to the old ones (golden test). The run folder gains `llm_inputs.jsonl` and `llm_metrics.jsonl`, the
trace gains LLM fields, and `summary.json` gains LLM-stage and context fields.

### 10.2 Commands

Local tests (needs pytest, numpy, pandas, requests; no torch):

```
python -m pytest tests/
```

Dry run on a laptop (fake LLM and simulated cache):

```
python scripts/llm_replay.py baselines/fifo_strict_10cty_w30 --backend fake --servers 2 \
    --affinity sticky --fake-capacity 120000 --regions 100 --cycles 22 --context chunked --tag dry
```

Cluster: the evaluation to run is `../CLAUDE-context-kv.md`. The original first jobs (M0, E1, E2):

```
# E1: default flags must reproduce the committed baseline (compare with scripts/compare_runs.py)
COUNTIES=$(paste -sd, counties_10.txt) TAG=ctx_e1 sbatch scripts/runtime_job.sbatch
# E2/E3 on one GPU: every context policy, prefix caching on, then off
RUN=baselines/fifo_strict_10cty_w30 TAG=r10 sbatch scripts/replay_job.sbatch
RUN=baselines/fifo_strict_10cty_w30 PREFIX_CACHE=off POLICIES="none full" TAG=r10 sbatch scripts/replay_job.sbatch
# scale
RUN=baselines/fifo_strict_10cty_w30 REGIONS=100 CYCLES=22 EXTRA="--affinity sticky" TAG=r100 \
    sbatch scripts/replay_job.sbatch
# end to end with history (after E1 passes)
PREFIX_CACHE=on EXTRA="--context chunked --llm-affinity sticky" TAG=ctx_chunked sbatch scripts/runtime_job.sbatch
```

The replay job empties the prefix cache before each policy; if vLLM 0.34 does not serve
`/reset_prefix_cache`, the replay stops with a message rather than measuring a warm cache.

clarity3 (one GPU, no Slurm), as run for `CONTEXT_KV_RESULTS.md`:

```
bash smoke_tests_3090/scripts/c3_kv_queue.sh "A B C D E F G"     # policies, directive suite, pool sweep, 100 regions, daily,
                                                #   concurrency, layout / bulletin / LLM summaries
bash smoke_tests_3090/scripts/c3_kv_queue2.sh "A2 F2 I"          # 30-region LRU baselines, fan-out, end to end (E1, E4, E9)
bash smoke_tests_3090/scripts/c3_kv_queue3.sh                    # two servers (1.5B), model size (1.5B, 14B AWQ)
bash smoke_tests_3090/scripts/c3_kv_queue4.sh                    # daily horizon again, chunk floor at 100 regions, E4 rule
bash smoke_tests_3090/scripts/c3_kv_queue5.sh                    # two servers (1.5B, models in /dev/shm), 14B AWQ
bash smoke_tests_3090/scripts/c3_kv_queue6.sh                    # KV_GRACE at 100 regions, 4 in flight; timing repeats
bash smoke_tests_3090/scripts/c3_kv_queue7.sh                    # schedule-aware eviction with the 14B model (/dev/shm)
bash smoke_tests_3090/scripts/c3_kv_queue8.sh                    # KV hints in the runtime's call order (LRCF, grouped)
bash smoke_tests_3090/scripts/scale_traces.sh; bash smoke_tests_3090/scripts/sens_chunk_r100.sh    # recorded traces for the simulator (CPU)
python scripts/kv_sim.py "outputs/replay/kv*" --validate --out outputs/kv_sim/validate.csv   # own concurrency
python scripts/plot_context.py
```

One replay with the eviction plugin: `KV_POLICY=sched NUM_BLOCKS=2000 REGIONS=10 POLICIES=chunked
EXTRA="--prewarm budget" TAG=mine bash smoke_tests_3090/scripts/replay_local.sh`. On the cluster, `KV_POLICY` and
`NUM_BLOCKS` are passed to `scripts/replay_job.sbatch` the same way.

### 10.3 Dry-run results (simulated, not measurements)

Fake backend on the committed baseline's inputs: 100 regions (clones of the 10 counties) × 22 weekly
cycles, 2 servers with sticky affinity, each with a simulated LRU prefix cache of 120k tokens. Tokens
are characters / 4. These numbers only show that the mechanisms behave as §7.7 expects; the real
numbers come from vLLM.

| Policy | Prompt tokens | Recomputed (prefill) | Hit rate |
|---|---|---|---|
| `none` (no history) | 1.12 M | 0.40 M | 65 % |
| `full` | 8.80 M | 7.56 M | 14 % |
| `full`, serpentine order | 8.80 M | 4.37 M | 50 % |
| `full`, unbounded cache | 8.80 M | 0.76 M | 91 % |
| `window` (4 turns) | 3.72 M | 2.87 M | 23 % |
| `summary` (4 turns) | 3.97 M | 3.12 M | 22 % |
| `chunked`, auto marks (712/356) | 3.01 M | 1.05 M | 65 % |
| `chunked`, no affinity (marks 358/179) | 2.24 M | 1.55 M | 31 % |

Under memory pressure `full` thrashes, `window` and `summary` stay bounded but recompute most of each
prompt, and `chunked` keeps the hit rate of the stateless prompts while carrying history.

### 10.4 First measurements (clarity3, 2026-11-24)

Setup: one RTX 3090 (24 GB), vLLM 0.8.5 (V1), Qwen2.5-7B-Instruct bf16, `--gpu-memory-utilization 0.90`
(KV pool 96,496 tokens), prefix caching on unless stated, one call in flight, replay of the committed
baseline's inputs (rebuilt), weekly cycles. Hit rates are from the server's prefix-cache counters
(0.8.5 returns no per-request cached-token count). One run per configuration; repeated runs of the same
configuration differed by under 0.5 % in time. Not yet the cluster's hardware or vLLM version. Raw files:
`outputs/replay_clarity3/` (copied from clarity3 `~/repos/cse-585_project-context-kv/outputs/`).

10 regions × 22 cycles (no memory pressure):

| Policy | Total | Per cycle | Prompt tokens | Server hit rate | Tokens computed | Longest prompt |
|---|---|---|---|---|---|---|
| `none` | 303 s | 13.8 s | 120k | 44.9 % | 66k | 354 |
| `full` | 313 s | 14.2 s | 1,105k | 92.7 % | 80k | 6,638 |
| `full`, cache off | 528 s | 24.0 s | 1,105k | – | 1,105k | 6,638 |
| `window` 4 turns | 362 s | 16.5 s | 453k | 20.4 % | 360k | 1,550 |
| `window` 8 turns | 399 s | 18.1 s | 717k | 27.9 % | 517k | 2,750 |
| `summary` 4 turns | 374 s | 17.0 s | 503k | 18.6 % | 409k | 1,756 |
| `chunked` auto (2,757/1,378) | 318 s | 14.5 s | 788k | 84.9 % | 119k | 3,203 |
| `chunked` 1,300/650 | 313 s | 14.2 s | 470k | 73.1 % | 127k | 1,715 |

30 regions × 22 cycles (histories exceed the pool from about cycle 8):

| Policy | Total | Per cycle | Prompt tokens | Server hit rate | Tokens computed | Longest prompt |
|---|---|---|---|---|---|---|
| `none` | 880 s | 40.0 s | 362k | 44.6 % | 201k | 358 |
| `full` | 1,446 s | 65.7 s | 3,325k | 13.3 % | 2,881k | 6,635 |
| `window` 4 turns | 1,041 s | 47.3 s | 1,364k | 20.4 % | 1,086k | 1,551 |
| `summary` 4 turns | 1,069 s | 48.6 s | 1,512k | 18.9 % | 1,227k | 1,757 |
| `chunked` auto (949/474) | 888 s | 40.4 s | 1,164k | 67.5 % | 378k | 1,376 |

Findings:

- With caching, carrying full history costs 3 % over stateless prompts at 10 regions (313 s vs 303 s);
  without caching it costs 66 % (528 s vs 318 s, both cache off). Caching cuts `full`'s LLM time by 41 %.
- At 30 regions `full` hits a cache cliff: the hit rate falls from 88 % (cycle 6) to 2–4 % (cycles
  9–21) and per-cycle time rises from 40 s to 99 s. LRU with the same call order every cycle evicts
  exactly what is needed next.
- `chunked` is the fastest bounded policy in both regimes. At about the same longest prompt it beats
  `window` by 13–20 % in time and computes 65–77 % fewer tokens. At 30 regions it runs within 1 % of
  stateless prompts while carrying history, and 39 % faster than `full`.
- Noise floor (with `--directive own`, so decisions follow the government's text): with stateless
  prompts, cache on and off give identical replies (440/440). With `full` history, 79 of 220 government
  replies differ and 206/220 decisions agree (93.6 %); disagreements are scattered (1–2 per cycle), not
  compounding. Policy comparisons of decisions must be judged against this ~6 % floor (§7.6).
- Bug found and fixed in replay: repeated source cycles produced word-for-word repeated prompts
  (inflating `none` and 4-turn `window` hit rates). Tables above use the fixed runs where it mattered;
  `full`, `summary` and `chunked` were unaffected (re-runs within 0.5 %).

### 10.5 Deviations from the design

- **Compaction timing.** Compaction runs in the orchestrator when the reply is recorded, because template summaries cost nothing. With LLM summaries it runs at the same point and its calls are timed.
- **Idle-time work.** The idle-time warm-up of §5.2 became prewarm (§5.6). It covers every conversation, not only compacted ones (`--ctx-prewarm all`, or `compacted`).
- **Rebuilt inputs.** Replays of runs made before this branch rebuild their inputs. Cycle 0's "cases last 7 days" uses the first simulated week instead, so those prompts differ slightly from the original run's.
- **Eviction policy in vLLM.** It runs in vLLM 0.8.5 through a plugin, not in the Mortis fork (D2). It is a reimplementation of the planned policy (§5.6).
- **Model sizes.** E10 used Qwen2.5-1.5B and 14B AWQ instead of a 32B model, because of the 24 GB GPU (D5).
- **Context fit margin.** The replay's context fit uses a 5% margin instead of 64 tokens. The character-based token estimate ran 1–2% short on 8k-token prompts: the first daily run passed the 8,192 limit at day 27. Weekly runs, which peak at 6.8k tokens, are unaffected.
- **Hints in the runtime's call order.** The plan's hint positions follow the county order with each county's government call before its regional call. The replay tool calls in that order, but the runtime does not: all government calls of a cycle become ready together, so they go first, and a scheduler may reorder the counties. The runtime now numbers calls in dispatch order and predicts the next cycle's position from the current one (`--kv-hint-order observed`); its warm-up hints also pointed one cycle too late, which is fixed (results §5.5).
- **Calls in flight.** The plan assumed calls arrive in planned order. With several in flight they do not (each replay worker makes a region's government call, then its regional call), and the strict "expectation passed" rule then evicted history that was about to be used. `KV_GRACE` keeps expectations live for that many calls; the simulator now models the workers' order and the blocks held by calls in flight (results §5.3).
- **Bulletin placement.** The automatic bulletin placement rule assumes cached histories survive between cycles. Measured at 30 regions, "first" was better than the rule's choice ("last"). The rule is kept, but should weigh the history by its hit rate.

### 10.6 Results

Full results: `CONTEXT_KV_RESULTS.md`.

The points that change the design:
- **Simulator validation.** On 105 replays the simulated hit rate equals vLLM's counters within 0.12 points over a run with one call in flight (84 runs) and 0.53 points with 4 to 16 in flight (21 runs). The replays cover LRU, ours, KVFlow-like, prewarm, serpentine and the runtime's grouped largest-first order, pools of 9.6k to 96k tokens, two servers with recorded routing, three model sizes, and 10 to 100 regions. Per cycle the error is under 4 points, except one day of the daily full-history run, where the server tips into thrashing a day later than the model. The two runs with LLM summaries are off by up to 6 points, because their summarizer calls are not traced.
- **Hints in the runtime's call order.** In the runtime's real orders (government calls grouped; LRCF's largest-first) the planned hints computed 1.17–1.58× the optimum (simulated); hints in observed dispatch order restore 1.00–1.05×, without any hook into the scheduler. On the real server (30 regions, full history, LRCF order) observed hints reach the oracle: 47% fewer tokens computed than LRU and a 24% shorter LLM stage under cache pressure. Against planned hints, 25% fewer tokens and 10% shorter. The simulator matches all three runs within 0.01 points of hit rate.
- **Out-of-order arrival.** With 4 calls in flight our policy evicted history that was about to be used (simulated at 100 regions: 9% fewer tokens computed than LRU instead of 16%). `KV_GRACE` fixes it. On the real server it cut tokens computed by 5.4% and 4.8% at 100 regions (simulated 5.4% and 3.9%) and LLM time by 3.7% and 1.7%.
- **The plugin.** Loaded in LRU mode it reproduces stock vLLM's counters exactly. In schedule-aware mode it raised the hit rate from 18.5% to 52.6% at a 9.6k pool. It cut full-history LLM time by 18–21% at 10 regions (32k and 64k pools) and 20% at 30 regions.
- **Context policies.** At 30 regions, chunked runs within 1% of stateless prompts while carrying history. `window` and `summary` recompute most of every prompt.
- **Chunk size and eviction policy.**
  - With LRU, chunks sized to fit the pool are best.
  - With schedule-aware eviction, chunks of about three turns are better even when they overflow the pool. At 100 regions this saved 27% (simulated) and 24% on the real server (10% LLM time), hence `--ctx-high-floor`. With LRU the same floor costs 9% more.
- **Horizon.** At a daily cadence full history fills the 8k context by day 27 and then costs 7× chunked per day; no eviction policy recovers it. Bounded policies stay flat over 154 days.
- **W4 (synthetic, simulator).** The ranking holds over pool, turn, shared-prefix and region count. With an irregular schedule (new order each cycle, or only some regions called), learned-period prediction loses its advantage while schedule-given policies stay optimal; with compaction on top, keeping only the reused part (ours) beats whole-request retention by 19%.
- **Model size (E10).** Cached full history costs 9% over stateless prompts at 1.5B, 3% at 7B and 132% at 14B-AWQ. The 14B KV is 3.4× larger per token, so the pool shrinks to 57k tokens and LRU keeps 38% of the prefix. Chunked stays within 5% of stateless at every size. At 14B, ours cuts full-history LLM time by 42% on the real server (545 s → 316 s, hits 38% → 80%, the oracle's token count); chunked with ours and prewarm runs 4% under stateless prompts.
- **Two servers (E7).** With the 1.5B model, our eviction cuts full-history LLM time by 13% (hits 17% → 59%); sticky routing alone barely helps. For chunked, sticky routing doubles the automatic mark and computes 36% fewer tokens.
- **Directives.** With the 7B model, no context policy beats "keep the current setting" on history-dependent directives by much. Only the 14B model uses the history (28.5% → 45.2% with full history); there chunked and window lose 5–7 points, near the noise floor. No model up to 14B resolves "same as N weeks ago".

### 10.7 Not done, and why

- **M6 / B rows (Mortis fork, SGLang baselines).** The fork was not available to the project (D2). The policy comparison uses simulator approximations validated against vLLM, and our policy runs inside vLLM.
- **Cluster runs (M0 on vLLM 0.34, E1 at 10 counties on 2 A100s, E9 with the team's best scheduler).**
  - The work ran on clarity3, a single RTX 3090.
  - E1, E4 and E9 ran there for county 01031, the only county whose networks are on that machine.
  - The 10-county A100 runs are for the team, with the same flags.
- **Optional baselines.** Retrieval-based context, LLMLingua compression, PBKV and LMCache (§9 cut order, item 3). LMCache would add the host tier that the simulator shows to be decisive.
- **Jac port of the agents** (§9 cut order, item 1).
- **Timing repeats.** Three runs of the four headline 10-region configurations (within 0.27% in time, identical hit rates), one run for the rest, against the planned five.

## 11. References

Read in full or in part for this plan:

- Mortis: Compiler-Guided KV-Cache Management for LLM Agent Programs. arXiv 2611.08638 (our preprint).
- KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows. NeurIPS 2025,
  arXiv 2507.07400 (abstract and summaries).
- Don't Break the Cache: An Evaluation of Prompt Caching for Long-Horizon Agentic Tasks.
  arXiv 2601.06007 (abstract).

Known from Mortis's related work or from search summaries only; read before citing:

- CacheScout, arXiv 2608.14624. Continuum, arXiv 2511.02230. PBKV, arXiv 2605.06472.
- Rethinking KV Cache Eviction for Agentic LLM Serving (Penelope), arXiv 2611.00391.
- CacheWise, arXiv 2606.16824. WAKMan, arXiv 2610.36355.
- Helium, arXiv 2603.16104. KVTether, arXiv 2609.39819. Pythia, arXiv 2604.25899.

Cited from memory; check the reference before use:

- SGLang (RadixAttention), vLLM (PagedAttention), Preble, LMCache, InferCept, MemGPT, LLMLingua.
