#!/bin/bash
# Experiment B (context and KV cache). Replays the LLM calls of a finished Cycleplan run (run_scheduling.sh) with the
# four arms: no history, full history, chunked history, and chunked history with our KV-cache management.
# With no arguments: the Cycleplan run of 10 counties, 28 days (4 jobs, one per arm).
#
#   bash scripts/run_context_kv.sh
#
# To run another setting, put any of these in front of the command (the same CYCLES, NCOUNTIES and TAG as in
# run_scheduling.sh, so that its run is found):
#   CYCLES=8                   weekly cycles: 4 = 28 days (default), 8 = 56 days, 12 = 84 days
#   NCOUNTIES=15               county set: 10 (default), 15 or 20
#   TAG=mytest                 the TAG given to run_scheduling.sh, if any
#   RUNS="<run folders>"       replay these run folders instead, e.g. a fifo run
#   NUM_BLOCKS=2000            KV memory per server in blocks of 16 tokens (default 1000 = 16k tokens)
#   OUT=<folder>               results folder (default outputs/replay_2gpu_16k); use a new one with NUM_BLOCKS
#   OVERWRITE=1                replace replays that already exist
#   VLLM_BIN=<path>            vLLM 0.8.5 (default .venv-vllm085/bin/vllm)
set -euo pipefail
cd "$(dirname "$0")/.."
NCOUNTIES=${NCOUNTIES:-10}
CYCLES=${CYCLES:-4}
export OUT=${OUT:-outputs/replay_2gpu_16k}
export VLLM_BIN=${VLLM_BIN:-.venv-vllm085/bin/vllm}
export PY=${PY:-.venv/bin/python}
if [ -z "${TAG:-}" ]; then
  TAG=p$NCOUNTIES
  if [ "$CYCLES" != 4 ]; then TAG=${TAG}h$((CYCLES * 7)); fi
fi
export RUNS=${RUNS:-outputs/runtime/cycleplan_pipelined_$TAG}

[ -x "$VLLM_BIN" ] || { echo "no vLLM at $VLLM_BIN (README.md section 1, or set VLLM_BIN)"; exit 1; }
for r in $RUNS; do
  [ -f "$r/summary.json" ] || { echo "$r is not a finished run; run scripts/run_scheduling.sh first"; exit 1; }
  if [ -e "$OUT/$(basename "$r")_arm1_none_cacheon" ] && [ "${OVERWRITE:-0}" != 1 ]; then
    echo "$OUT already has replays of $r; set OUT=<new folder> or OVERWRITE=1"; exit 1
  fi
done
mkdir -p outputs/logs
bash scripts/context_kv_eval_2gpu_16k.sh | grep -v "^submitted"
echo "results: $OUT/"
