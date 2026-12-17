#!/bin/bash
# Experiment A (scheduling). With no arguments: Cycleplan on 10 counties for 4 weekly cycles (28 days).
#
#   bash scripts/run_scheduling.sh
#
# To run another setting, put any of these in front of the command:
#   CYCLES=8                   weekly cycles: 4 = 28 days (default), 8 = 56 days, 12 = 84 days
#   NCOUNTIES=15               county set: 10 (default), 15 or 20 (counties_<N>.txt)
#   METHODS="fifo cycleplan"   schedulers: cycleplan (default), fifo (the baseline), lrcf, milp
#   TAG=mytest                 name of the runs (default p<counties>, plus h<days> when not 28 days)
#   OVERWRITE=1                replace runs that already exist
#   e.g.  CYCLES=12 METHODS="fifo cycleplan" bash scripts/run_scheduling.sh
#
# Fixed for every run: 2 GPUs, 2 CPU workers x 8 threads, 30 worlds per county, seed 42, cold start.
# Results: outputs/runtime/cycleplan_pipelined_<TAG>/ (lrcf and milp likewise; fifo: fifo_strict_<TAG>/).
# Jobs submitted by this script never overlap, also across several calls (overlap would distort the timings).
set -euo pipefail
cd "$(dirname "$0")/.."
NCOUNTIES=${NCOUNTIES:-10}
CYCLES=${CYCLES:-4}
METHODS=${METHODS:-cycleplan}

[ -f "counties_$NCOUNTIES.txt" ] || { echo "no counties_$NCOUNTIES.txt (use NCOUNTIES=10, 15 or 20)"; exit 1; }
COUNTIES=$(cat "counties_$NCOUNTIES.txt")
DAYS=$((CYCLES * 7))
if [ -z "${TAG:-}" ]; then
  TAG=p$NCOUNTIES
  if [ "$CYCLES" != 4 ]; then TAG=${TAG}h$DAYS; fi
fi

strict=""; pipelined=""; runs=""
for m in $METHODS; do
  case $m in
    fifo)                strict=fifo; run=outputs/runtime/fifo_strict_$TAG;;
    lrcf|milp|cycleplan) pipelined="$pipelined $m"; run=outputs/runtime/${m}_pipelined_$TAG;;
    *) echo "unknown method: $m (use cycleplan fifo lrcf milp)"; exit 1;;
  esac
  if [ -e "$run" ] && [ "${OVERWRITE:-0}" != 1 ]; then
    echo "$run already exists; set TAG=<name> for a new run or OVERWRITE=1 to replace it"; exit 1
  fi
  runs="$runs $run"
done
mkdir -p outputs/logs

submit() {  # submit <mode> <methods>
  local n t j
  n=$(echo "$2" | wc -w)
  t=$((60 + n * NCOUNTIES * CYCLES * 3 / 4))      # job time limit in minutes, about twice what the runs took
  j=$(COUNTIES=$COUNTIES STRATEGIES=$2 MODE=$1 TAG=$TAG EXTRA="--cycles $CYCLES" \
      sbatch --parsable --time="$t" --dependency=singleton scripts/runtime_job.sbatch)
  echo "$2, $NCOUNTIES counties, $DAYS days: job $j, log outputs/logs/runtime_$j.out"
}
if [ -n "$strict" ]; then submit strict fifo; fi
if [ -n "$pipelined" ]; then submit pipelined "${pipelined# }"; fi
echo "results:$runs"
