#!/bin/bash
# Chunk-size sensitivity at 100 regions (96k-token pool): rebuild the request stream for several chunked high
# marks from the replies of the 100-region replay (recorded backend, exact token counts), then tokenize them
# for scripts/kv_sim.py. CPU only; run from the repository root on a machine with the tokenizer.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-.venv-abm/bin/python}"
REF="${REF:-outputs/replay/kvD_r100_stock_chunked_cacheon}"
for h in 283 500 800 1200 1800 2600 4000; do
  "$PY" scripts/llm_replay.py baselines/fifo_strict_10cty_w30 --backend recorded --recorded "$REF" \
      --recorded-tokenizer Qwen/Qwen2.5-7B-Instruct --context chunked --ctx-high "$h" --regions 100 --cycles 22 \
      --concurrency 4 --kv-pool-tokens 96496 --out outputs/replay_sens100 --tag "chunk_h$h" > /dev/null
done
"$PY" scripts/kv_sim.py "outputs/replay_sens100/*" --tokens-only
echo SENS100_DONE
