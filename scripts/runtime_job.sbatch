#!/bin/bash
# Baseline runtime job on lh2200: 2 GPUs + 2 CPU workers x 8 threads (16 cores; budget fixed by the deck). One vLLM server per GPU, then each strategy in turn
# on the same hardware, model and inputs.
#   COUNTIES=01031,13013,17037 STRATEGIES="sequential fifo" TAG=smoke3 sbatch scripts/runtime_job.sbatch
#SBATCH --job-name=cse585_runtime
#SBATCH --account=alrodri
#SBATCH --partition=alrodri-a100
#SBATCH --nodelist=lh2200
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=18
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/logs/runtime_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
module load python/3.11.5
export HF_HOME=/nfs/turbo/coe-alrodri/pkbiswas/cse585/hf_cache
COUNTIES="${COUNTIES:-01031,13013,17037}"
STRATEGIES="${STRATEGIES:-fifo}"
MODE="${MODE:-strict}"
TAG="${TAG:-baseline}"
EXTRA="${EXTRA:-}"

# lh2200 GPUs are Exclusive_Process: one process per GPU. CUDA MPS lets vLLM and the forecasting worker
# share each GPU (the MPS pipe path must be short: unix-socket length limit).
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_${SLURM_JOB_ID}_pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_${SLURM_JOB_ID}_log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d

# GPUs are renumbered 0,1 inside the job
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$i .venv-llm/bin/vllm serve Qwen/Qwen2.5-7B-Instruct --port $((8000 + i)) \
      --gpu-memory-utilization 0.30 --max-model-len 8192 --seed 0 --no-enable-prefix-caching \
      > outputs/logs/vllm_${SLURM_JOB_ID}_gpu$i.log 2>&1 &
done
trap 'kill $(jobs -p) 2>/dev/null || true; echo quit | nvidia-cuda-mps-control || true' EXIT
for p in 8000 8001; do
  until curl -s localhost:$p/v1/models >/dev/null; do sleep 10; done
done
echo "[job] vLLM ready $(date)"

for s in $STRATEGIES; do
  .venv/bin/python run_runtime.py --strategy "$s" --mode "$MODE" --counties "$COUNTIES" \
      --gpus 0,1 --llm-ports 8000,8001 --cpu-workers 2 --cpu-threads 8 --tag "$TAG" $EXTRA
done
.venv/bin/python scripts/compare_runs.py outputs/runtime/*_${MODE}_${TAG}
