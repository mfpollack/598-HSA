# hsa

Speculative decoding characterization for OLMo 3 7B (target) with OLMo 2 1B drafts, on one A40 (and one A100 run). Results are in `SPEC_STUDY.md`. Figures are in `figs/`; the `*_analyze.py` scripts and `spec_batch_sim.py` rebuild them on CPU from `results/`.

## Scripts
- `spec_tune.py`, `spec_accept.py`, `spec_cost.py`, `spec_bench.py`, `spec_prof.py`: tune the new GEMM shapes, measure acceptance per domain, time each step (with energy), run speculative decoding end to end, and profile (ncu/nsys).
- `spec_deep.py` with `../olmo_bench/draft_variants.py`: cut-down and self drafts, sampling acceptance, confidence logging, adaptive gamma.
- `spec_align.py`: base vs Instruct draft. `spec_distill.py` and `spec_distill2.py`: distillation on 7B outputs and on natural text. `distill_data.py` builds the natural-text shards (sources in `data/distill_data.json`).
- `spec_recipe.py` with `../olmo_bench/spec_sampling.py`: real speculative sampling and the best-recipe runs. `../olmo_bench/student.py` loads distilled checkpoints.
- `stats.py`: bootstrap CIs over prompts.
- Earlier midpoint work: `chunked_bench.py` (chunked prefill), `xtrace_*.py` (Xtrace/gwatch tracing), `energy.py`, `draft_graph.py`.

## Jobs
`spec_j<N>.sbatch` on Delta (account bikd-delta-gpu), submitted from `598-HSA/hsa`. J8-J22 ran on the interactive partitions one at a time through `run_interactive.sh`.

| job | what |
|---|---|
| J1 | GPU tests, TunableOp for new shapes, smoke runs |
| J2 | acceptance on 120 prompts, 8 domains |
| J3 | step cost and energy over batch 1-8 × context 512-4096 |
| J4, J7 | draft ladder (eager/fused/graph/full) × gamma 1-4 × 48 prompts |
| J5 | prompt lookup, oracle draft, lockstep batch, 4096-token prompt |
| J6, J8 | ncu and nsys per draft level |
| J9 | logit margins at output divergences |
| J10 | acceptance and confidence for cut and self drafts |
| J11 | cost and end to end for cut and self drafts |
| J12 | sampling acceptance at T 0.7 / 1.0 |
| J13 | adaptive gamma |
| J14, J22 | base vs Instruct draft |
| J15, J17 | distill the 8-layer cut on 7B outputs (400 / 1600 steps) |
| J16, J21 | A100 ladder (8 / 24 prompts) |
| J18a-d | distill 4/8/12/16 layers on natural text (J18e written, not run) |
| J19a-b | 8 layers, code-only / fiction-only |
| J20 | recipe: adaptive gamma + real speculative sampling |

Outputs go to `results/` named by job id. Distilled checkpoints are on Delta in `/work/nvme/bikd/$USER/598/distill/<job>/`.

## Known issue
`bytes_per_step` counts the merged qkv/gate_up weights twice at the `full` level. `spec_deep_analyze.py` corrects it at load, so the figures are right.

Local CPU tests: `python -m pytest -q tests profiling` from the repo root.
