# hsa

`spec_accept.py` is an offline speculative decoding study. The 7B target greedy-generates 128 tokens for the b1/512 decode prompt, the 4 short correctness prompts and the last 2048 tokens of the long prompt. Then OLMo-2 1B scores the same text teacher-forced, and we simulate greedy acceptance for gamma 1-8 with both the 1B draft and a prompt-lookup (3/2-gram) drafter. It also times target forwards of 1-9 tokens and a 1-token draft forward (512 context) to estimate the speedup. Output goes to `results/spec_accept_<job>.json/.csv`.

`energy.py` measures energy per token with the NVML energy counter for `baseline` and `fused,static,graph` on prefill b1/2048 and decode b1 and b8 (512 + 128). Each trial repeats the run for at least 5 s, with 3 trials per config. Idle power is taken from 2 s of idle before the runs. Decode J/token counts generated tokens and includes the 512-token prefill. Output goes to `results/energy_<job>.json`.

On Delta: `cd ~/classes/598/598-HSA/hsa && sbatch hsa.sbatch` (needs `nvidia-ml-py` and the OLMo-2 1B in the HF cache). Local CPU test: `python -m pytest -q test_hsa.py` (tiny random models, `--fake-energy`).

## Speculative decoding characterization
Claim: a draft model's speed on the GPU matters as much as how often it guesses right. Results and plain-language findings are in `SPEC_STUDY.md`; figures in `figs/` (`spec_analyze.py`, `spec_batch_sim.py`, `spec_deep_analyze.py` rebuild them on CPU from `results/`).
- `spec_tune.py`, `spec_accept.py`, `spec_cost.py`, `spec_bench.py`, `spec_prof.py`: the GPU experiments (draft efficiency ladder, acceptance by domain, per-step cost and energy, end-to-end runs, ncu/nsys)
- `spec_deep.py` with `olmo_bench/draft_variants.py`: cut-down and self drafts, sampling acceptance, confidence logging, adaptive gamma
- `data/spec_prompts.jsonl`: 120 prompts over 8 domains (`make_prompts.py` rebuilds it)
- Jobs and their order: `RUNS.md` (J1-J9) and `RUNS_DEEP.md` (J10-J13)
