# Smoke tests on one RTX 3090

Not the evaluation. These are the results we took while developing and checking the context and KV-cache
management on one RTX 3090 (clarity3: 24 GB, vLLM 0.8.5, Qwen2.5-7B-Instruct). The evaluation to run is
`../CLAUDE-context-kv.md`.

| | |
|---|---|
| `CONTEXT_KV_RESULTS.md` | what was measured and simulated on the 3090, with the numbers |
| `CONTEXT_KV_PLAN.md` | the design, the experiment plan and the list of code changes |
| `figures/`, `tables/` | the figures and tables of `CONTEXT_KV_RESULTS.md` |
| `scripts/` | the shell scripts that ran these tests on clarity3 (run them from the repository root) |
