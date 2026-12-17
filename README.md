# Cycleplan: scheduling and memory for LLM-agent epidemic simulation

CSE 585 project. A government agent and one regional agent per county (LLMs) steer an epidemic simulation of many
counties. Each weekly cycle, the government forecasts every county on the GPU and writes a directive, each
regional agent turns it into school and workplace closures, and the county's simulation advances one week on the CPU.

- **Experiment A, scheduling:** Cycleplan, our scheduler, plans each week's simulations and the next week's forecasts
  together.
- **Experiment B, context and KV cache:** how much history each LLM prompt carries, and our KV-cache management in
  vLLM, tested on the LLM calls of the Cycleplan run.

The steps below run **Cycleplan on 10 counties for 28 days** (4 weekly cycles). Section 5 shows how to run the other
settings. Results and claims: [`REPORT.md`](REPORT.md). The epidemic simulator itself: [`README_EPI.md`](README_EPI.md).

## 1. Setup

You need Linux, Python 3.11, Slurm, 16 CPU cores and two NVIDIA GPUs on one node. We used two A100-80GB.

```bash
git clone https://github.com/savini98/cse-585_project.git
cd cse-585_project
module load python/3.11.5                   # Great Lakes only

# simulator and runtime
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# vLLM for experiment A
python3.11 -m venv .venv-llm
.venv-llm/bin/pip install vllm==0.34.0

# vLLM for experiment B: our cache plugin needs 0.8.5, and transformers 5.x breaks the Qwen tokenizer there
python3.11 -m venv .venv-vllm085
.venv-vllm085/bin/pip install vllm==0.8.5 transformers==4.57.6
```

Then edit `scripts/runtime_job.sbatch` and `scripts/replay_job.sbatch` for your cluster:
- `#SBATCH --account`, `--partition` and `--nodelist`: your account and a node with two GPUs;
- `module load python/3.11.5`: your cluster's Python 3.11, or delete the line;
- `HF_HOME`: a folder with about 20 GB free. vLLM downloads Qwen2.5-7B-Instruct there on first use.

## 2. Data

Download the `data/` and `populations/` folders from the
[shared Drive folder](https://drive.google.com/drive/folders/1vmXwl4rpoJAlKw28CjxH-S86orXroU2Y) and put them in the
main folder of this repository, merged with the `data/` and `populations/` already there:

```
cse-585_project/
  data/
  populations/
```

## 3. Experiment A: run Cycleplan

10 counties, 4 weekly cycles (28 days):

```bash
NCOUNTIES=10 CYCLES=4 METHODS=cycleplan bash scripts/run_scheduling.sh
```

| argument | meaning |
|---|---|
| `NCOUNTIES=10` | number of counties; the list is in `counties_10.txt` |
| `CYCLES=4` | number of weekly cycles |
| `METHODS=cycleplan` | the scheduler |

This submits one job, about 30 minutes. Follow it in `outputs/logs/runtime_<job id>.out`. Keep the node free of other
work; it distorts the timings.

## 4. Experiment B: run the context and KV-cache arms

When experiment A is done, replay the LLM calls of that Cycleplan run:

```bash
NCOUNTIES=10 CYCLES=4 NUM_BLOCKS=1000 OUT=outputs/replay_2gpu_16k bash scripts/run_context_kv.sh
```

| argument | meaning |
|---|---|
| `NCOUNTIES=10`, `CYCLES=4` | which Cycleplan run to replay; the same values as in experiment A |
| `NUM_BLOCKS=1000` | KV memory per vLLM server, in blocks of 16 tokens (1000 = 16k tokens) |
| `OUT=outputs/replay_2gpu_16k` | results folder |

This submits four jobs of a few minutes each, one per arm:

| arm | history in each prompt | KV cache |
|---|---|---|
| 1 | none | stock vLLM |
| 2 | full | stock vLLM |
| 3 | chunked (old weeks folded into a summary) | stock vLLM |
| 4 | chunked | **ours**: evicts what is needed furthest in the future |

## 5. Other settings

Change the arguments of the same two commands:

| argument | other values | used by |
|---|---|---|
| `CYCLES` | `8` (56 days), `12` (84 days) | A and B, same value in both |
| `NCOUNTIES` | `15`, `20` (their extra counties' data is not in the Drive folder) | A and B, same value in both |
| `METHODS` | `fifo`, `lrcf`, `milp`, or several: `"fifo lrcf milp cycleplan"` | A |
| `NUM_BLOCKS` | e.g. `2000` (32k tokens), with a new `OUT` folder | B |

For example, Cycleplan and the FIFO baseline for 84 days, then experiment B on that Cycleplan run:

```bash
NCOUNTIES=10 CYCLES=12 METHODS="fifo cycleplan" bash scripts/run_scheduling.sh
NCOUNTIES=10 CYCLES=12 NUM_BLOCKS=1000 OUT=outputs/replay_2gpu_16k bash scripts/run_context_kv.sh
```

## 6. Results and plots

**Where the results are**

| folder | contents |
|---|---|
| `outputs/runtime/cycleplan_pipelined_p10/` | experiment A: `summary.json` (total time, utilisation), `cycles.csv` (time per week), `trace.csv` (every task), decisions and cases per county |
| `outputs/replay_2gpu_16k/cycleplan_pipelined_p10_arm<1-4>_.../` | experiment B, one folder per arm: `summary.json`, `cycles.csv`, `calls.csv` (every LLM call) |

Other settings change the name: `p<counties>`, plus `h<days>` when not 28 days, e.g. `cycleplan_pipelined_p10h84`.
FIFO runs are named `fifo_strict_...`.

**Experiment A plots**

```bash
# the Cycleplan run on its own -> outputs/runtime/cycleplan_pipelined_p10/results/
.venv/bin/python scripts/plot_results.py outputs/runtime/cycleplan_pipelined_p10

# Cycleplan against our saved FIFO baseline -> outputs/runtime/compare_p10/
.venv/bin/python scripts/plot_results.py --compare baselines/fifo_strict_10cty_w30 \
    outputs/runtime/cycleplan_pipelined_p10 --out outputs/runtime/compare_p10
```

We measured 852 s in total for Cycleplan and 1137 s for FIFO (25 % less). The saved baseline is for 10 counties and
28 days on our hardware. For another setting or machine, also run experiment A with `METHODS=fifo` and compare against that run. To
compare several settings, list all their runs, and add `--by counties` to group them by county count.

**Experiment B plots**

```bash
.venv/bin/python scripts/context_kv_metrics.py outputs/replay_2gpu_16k
.venv/bin/python scripts/plot_context_kv.py outputs/replay_2gpu_16k outputs/replay_2gpu_16k/figures
```

The first writes `context_kv_metrics.csv`; the second draws LLM time, cache hit rate, KV memory needed and arm 4's
warm-up time. At 28 days we measured a hit rate of 41 % for arm 1 and 69 % for arms 2–4. The arms separate at longer
horizons. Metric definitions: [`CLAUDE-context-kv.md`](CLAUDE-context-kv.md).

The figures from our own runs are in `plots/`.
