# Speculative decoding characterization runs

Six A40 jobs (and the follow-ups J7-J9), submitted one at a time in this order from `~/classes/598/598-HSA/hsa`. Each one writes `results/slurm-spec_jN-<job>.out`, and its data goes to `results/` named by job id.

| # | script | what it runs | expected min | `--time` |
|---|---|---|---|---|
| J1 | `spec_j1.sbatch` | GPU pytest, TunableOp for the new shapes, 16-token smoke runs of every new path | ~15 | 25 |
| J2 | `spec_j2.sbatch` | acceptance on all 120 prompts (`spec_accept.py --prompts`) | ~8 | 14 |
| J3 | `spec_j3.sbatch` | per-step cost over batch 1/2/4/8 × context 512/2048/4096, energy per phase (`spec_cost.py`) | ~12 | 20 |
| J4 | `spec_j4.sbatch` | draft ladder (eager/fused/graph/full) × γ 1-4 × 24 prompts (3 per domain) | ~28 | 35 |
| J5 | `spec_j5.sbatch` | prompt lookup, oracle draft (α 0-1), lockstep batch 1-8, 4096-token prompt | ~14 | 25 |
| J6 | `spec_j6.sbatch` | ncu on one layer + lm_head per level and of the target step / verify, nsys of the spec loop | ~10 | 25 |
|   | **total** | | **~87** | |
| J7 | `spec_j7.sbatch` | J4 again on the next 3 prompts of each domain (`--prompt-offset 3`), so J4 + J7 = 48 prompts | ~25 | 32 |
| J8 | `spec_j8.sbatch` | the J6 nsys step with `--cuda-graph-trace=node`, so graph replays show their kernels | ~4 | 12 |
| J9 | `spec_j9.sbatch` | top-2 target logits (`--log-margins`) on the 7 J4 prompts that split plus Sherlock, full and oracle draft, γ 2 and 4 | ~7 | 15 |

These numbers are estimates: about 1 min per model load (7B + 1B), 3.3 s per 128-token decode, and the step costs measured so far (draft 18.8 ms eager / 7.3 ms graphed, verify ~27 ms). The least certain ones are the TunableOp step in J1 (2-8 min, depending on how many candidate kernels each shape has) and J4. To cut J4 to ~19 min, change `--per-domain 3` to `2`.

Submit one at a time and check each log first, or chain them:
```
j=$(sbatch --parsable spec_j1.sbatch)
for n in 2 3 4 5 6; do j=$(sbatch --parsable --dependency=afterok:$j spec_j$n.sbatch); done
```

## Outputs
- J1: `results/smoke_<job>/` (throwaway), and `../results/tunable/tunableop_a40_spec.csv`, which J2-J6 read through `OLMO_TUNABLE_CSV`. The APE csv is only copied, never written. With `OLMO_TUNABLE_CSV` unset, everything reads `tunableop_a40.csv` as before.
- J2: `spec_accept_<job>.json`. It has, per prompt, the continuation and the teacher-forced match vector. Per domain (and "all") it has α, tokens per round E(γ) for γ 1-8 (1B draft and n-gram), and the acceptance by position. It also has a lockstep table for batches of 2/4/8 (same-domain and mixed batches).
- J3: `spec_cost_<job>.json`. `timing` has median ms per step for the target step, verify k = 1..8 and the draft at each level, for every batch × context, with trial medians. `energy` has J per call, dynamic J (above idle) and average W for each phase at b1/512, plus idle W in `meta`.
- J4/J5: `spec_bench_<job>_<tag>.json`. There is one row per prompt (or batch) × level × γ (× α), with: ms/token, speedup over plain APE decode of the same prompt, tokens per round, acceptance, catch-up steps, host sync wait and idle per round, decode-only J/token, prefill J, the cost model with and without catch-up steps, and tokens_match against plain decode.
- J6: `results/spec_prof_<job>/`. `spec_ncu_ranges.csv` and `spec_ncu_kernels.csv` have duration, DRAM / SM / tensor pipe % of peak and the launch grid. `spec_nsys_rounds.csv` has the median draft step, verify and verify-to-next-work gap per level. `nsys_steps*.csv` comes from `profiling.nsys_gaps`. The raw reports go in `$RUNS/spec_prof/<job>`.

- J7: `spec_bench_<job>_ladder_more.json`, same settings and columns as J4. `spec_analyze.py` merges it with J4.
- J8: `results/spec_nsys_<job>/`. `nsys_steps_summary.csv` now has real GPU busy time for the graph and full draft steps. `spec_nsys_rounds.csv` adds per-round medians (draft, verify, gap, round time, GPU busy %), and `spec_nsys_round_detail.csv` has every round.
- J9: `spec_bench_<job>_ties_{full,oracle,full_text,oracle_text}.json`. Each row has `margins`: the top-1 minus top-2 logit at every position for the plain step and the verify, and at the first divergence both top-2 pairs, both gaps and whether the top-1 swapped. The hook adds a topk to every target forward, so J9 timings are not comparable to the other runs.

`spec_analyze.py` picks up J7-J9 by file name when they exist and prints the same as before when they don't.

## Draft levels (`olmo_bench/speculative.py`, `DRAFT_LEVELS`)
| level | opts | notes |
|---|---|---|
| eager | static | HF forward, no graph. A static cache is needed for rollback. |
| fused | fused, static | the Triton kernels, patched per module on the OLMo 2 draft (`kernels.enable_draft`) |
| graph | fused, static, graph | |
| full | + mask, slots, qkv, gateup, tunable, cudnn | `band` is left out: it only changes sliding-window prefill, and OLMo 2 has no sliding layers |

- The target always runs the full APE stack.
- TunableOp is process wide. Only the `full` draft has it on; the lower levels turn it off around their own forward.
- ncu runs every level without CUDA graphs, because ncu replays each kernel on its own. The `graph` kernels are therefore the `fused` ones; the launch gaps a graph removes show up in nsys and J3 instead.

## Things to keep in mind when reading results
- In bf16 the spec output can differ from plain decode at a near-tie (`tokens_match`, `first_divergence`), so it is not claimed to be identical.
- The oracle draft takes its "true" continuation from plain decode. Its realized acceptance can be a bit below α after such a divergence; use the measured `accept_rate`, not α.
- Prompt lookup pads short proposals with token 0. Its n-gram search runs in Python on the host, and that time is counted.
- Lockstep batches cut every prompt to the shortest one in the batch, keeping the end. The Sherlock rows (J5 batch) are all 512 tokens.
- The draft has 4096 positions, so at a 4096-token prompt it sees only the last `4096 - new - γ - 1` tokens (`draft_ctx` in each row).
- The sweep baseline syncs once per decode, like the spec loop. The original `spec_bench.py` run without the new flags still uses the per-step-sync baseline.

## Files to put on Delta first
`olmo_bench/{benchmark,kernels,speculative}.py`, `tests/test_speculative.py`, `tests/test_spec_study.py`, `hsa/{spec_accept,spec_bench,spec_cost,spec_tune,spec_prof}.py`, `hsa/spec_j{1..6}.sbatch`, `hsa/RUNS.md`, `hsa/data/spec_prompts.jsonl`.

For J7-J9: `hsa/{spec_accept,spec_bench,spec_prof}.py`, `hsa/spec_j{7,8,9}.sbatch`, `hsa/RUNS.md`, `tests/test_spec_study.py`.
