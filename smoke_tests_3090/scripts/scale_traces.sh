#!/bin/bash
# Traces for "regions supported" (CONTEXT_KV_PLAN.md E6): rebuild the request stream of N = 10..100 regions
# for each context policy from the replies of the 100-region replays (recorded backend, exact token counts),
# then tokenize them for scripts/kv_sim.py. CPU only. Run from the repository root on a machine with the
# tokenizer (clarity3: .venv-abm).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-.venv-abm/bin/python}"
SRC="${SRC:-outputs/replay/kvD_r100_stock}"
for pol in none full chunked stubbed; do
  ref="${SRC}_${pol}_cacheon"
  [ -d "$ref" ] || ref="${SRC}_full_cacheon"          # policies not replayed at 100 regions reuse full's replies
  for n in 10 20 30 50 75 100; do
    "$PY" scripts/llm_replay.py baselines/fifo_strict_10cty_w30 --backend recorded --recorded "$ref" \
        --recorded-tokenizer Qwen/Qwen2.5-7B-Instruct --context "$pol" --regions "$n" --cycles 22 \
        --kv-pool-tokens 96496 --out outputs/replay_scale --tag "${pol}_n${n}" > /dev/null
  done
done
"$PY" scripts/kv_sim.py "outputs/replay_scale/*" --tokens-only
echo SCALE_DONE
