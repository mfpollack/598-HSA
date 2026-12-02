# Follow-up speculative decoding runs (D1-D5)

These runs come after J1-J9 (`RUNS.md`). The code is in `spec_deep.py` (GPU), `spec_deep_analyze.py` (CPU, figures `figs/d1_*` to `figs/d5_*`) and `../olmo_bench/draft_variants.py`.

| exp | question |
|---|---|
| D1 | Does a smaller draft cost proportionally less? The 1B cut to its first 4/8/12/16 layers. |
| D2 | Self-speculation: the 7B's own first 4/8/12/16 layers + its final norm + lm_head as the draft. |
| D4 | Acceptance under sampling (T = 0.7, 1.0) vs greedy, and the predicted speedup. |
| D5 | Which guesses fail, and can the draft's confidence predict it? Adaptive γ. |

## Jobs
Submit from `~/classes/598/598-HSA/hsa`. J10-J12 don't depend on each other. Run J13 after J10: first run `python spec_deep_analyze.py` on the Mac with the J10 file, then set `--adaptive` in `spec_j13.sbatch` from the "D5 adaptive gamma" table (its global setting, plus one or two settings near it).

| # | script | what it runs | expected min | `--time` |
|---|---|---|---|---|
| J10 | `spec_j10.sbatch` | `tests/test_spec_deep.py` (incl. 1 GPU test), then `spec_deep.py accept`: teacher forcing of 8 drafts + the target on J2's 120 continuations | ~4 | 10 |
| J11 | `spec_j11.sbatch` | `spec_deep.py cost`: draft step at ctx 512 (1B cuts at graph + full, self drafts), target step, verify k 2-5; then end to end, 8 drafts × γ 1-4 × 8 prompts (1 per domain) | ~19 | 28 |
| J12 | `spec_j12.sbatch` | `spec_deep.py sample`: 48 prompts (6 per domain) × T 0.7 / 1.0, a 128-token sample each, then β for all 8 drafts | ~8 | 14 |
| J13 | `spec_j13.sbatch` | `spec_deep.py adaptive`: full 1B, fixed γ 3/4 vs 4 adaptive settings, 8 prompts | ~5 | 10 |
|   | **total** | | **~36** | |

How these were estimated: about 1.5 min to load both models; about 3.3 s per 128-token plain decode; about 2-5 s per spec decode (self_16 at γ = 4 is the slowest); teacher forcing is about 0.3 s per prompt for all 9 forwards. J11 is the least certain. If it runs long, add `--e2e-drafts 1b_4,1b_8,1b_12,1b_16,self_4,self_8` to cut it to about 13 min.

```
j10=$(sbatch --parsable spec_j10.sbatch)
sbatch spec_j11.sbatch; sbatch spec_j12.sbatch
# J13 after reading the J10 analysis
```

## Files to put on Delta
New: `olmo_bench/draft_variants.py`, `hsa/spec_deep.py`, `tests/test_spec_deep.py`, `hsa/spec_j10.sbatch`, `hsa/spec_j11.sbatch`, `hsa/spec_j12.sbatch`, `hsa/spec_j13.sbatch`.

Already there and used as is:
- `olmo_bench/{speculative,benchmark,fast_decode,kernels,merge}.py`, `hsa/{spec_accept,spec_cost,spec_bench,energy}.py`, `tests/{conftest,test_speculative}.py`, `hsa/data/spec_prompts.jsonl`;
- `hsa/results/spec_accept_24795768.json` (J2; checked, it's there);
- `results/tunable/tunableop_a40_spec.csv` (J1; checked, it's there).

If the other agent's newer `speculative.py` / `spec_bench.py` get copied at the same time, `tests/test_spec_deep.py` in J10 checks that the parts used here still work. What `spec_deep.py` needs from `speculative.py`:
- `DRAFT_LEVELS`, `DraftDecoder`, `SpecDecoder`, `Verifier`, `apply_draft_opts`, `draft_args`;
- `speculative_decode(target, draft, token, n, propose, stats)` with `stats["catchups"]`.

## Outputs (`results/`, named by job id)
- `spec_deep_accept_<job>.json`:
  - per prompt: the continuation, the token type, the target's entropy / top-1 prob / top-1 minus top-2 prob / agreement with the continuation, and for each draft the match and top-1 prob at each position;
  - per domain: α and simulated tokens per round for γ 1-8 for every draft.
- `spec_deep_cost_<job>.json`:
  - `cost`: step ms, c and estimated bytes per step (layers / kv / lm_head / other) for each draft × level;
  - `target_ms`, `verify_ms` and `target_bytes`;
  - `rows`: the end-to-end runs (speedup, tokens per round, catch-ups, cost model, tokens_match).
- `spec_deep_sample_<job>.json`:
  - per prompt and T: the sample and β per position for each draft;
  - `summary`: mean β, E(γ) and P(all γ accepted) per T × domain × draft.
- `spec_deep_adaptive_<job>.json`: per prompt × setting, speedup, guesses and draft steps per round, catch-ups, tokens_match.

## Design choices that affect the results
- **Layer counts.** The OLMo 2 1B has 16 layers (Delta config), so the cuts are N = 4/8/12/16, and `1b_16` is the whole 1B, the J2-J4 draft. The 7B has 32 layers, so the self drafts use K = 4/8/12/16. Nothing is retrained; each cut keeps the final norm and lm_head. A cut model was never trained to exit early, so expect a low α for small N/K. That's the point of D1: does cost fall as fast as size?
- **Weights are shared, not copied.** `first_layers` builds a new module tree that points at the same layer, norm and lm_head modules. The draft patches (fused, qkv/gateup merge) are applied to the full 1B and so carry over to every cut.
- **Self-draft cache.** The self draft keeps its own static cache for its K layers, and the verifier recomputes those layers. Sharing the K/V would need the verifier to skip rewriting those layers, which means changing `Verifier`. So the self draft pays for its own prefill, and its cache memory is duplicated, but the step cost is the same as with sharing.
  - OLMo 3's sliding layers have a 4096-slot ring. Rewinding a wrapped ring would lose keys, so `SelfDraft` asserts that the whole decode fits in the window. Our longest prompt + 128 is about 1440 tokens.
- **Levels.** The 1B cuts are timed at graph and full. End-to-end runs use only full, because the draft patches can't be undone within a process (graph-level speedups come from the cost model, which fit within 1% in J4). The self drafts always run at the target's full APE stack, since the target's kernels are patched per class.
- **TunableOp: no new tuning.** The cuts run the same GEMM shapes as the 1B (M = 1), and the self drafts the same ones as the 7B step, so J1's csv already covers them. All jobs read it with tuning off. The teacher-forced forwards (M = sequence length) are untuned shapes and use the default kernels, as in J2.
- **J10 reuses J2's continuations.** It doesn't regenerate them, which saves about 7 min. The target's greedy text is exactly the one J2 scored, so `1b_16` should reproduce J2's α (0.796). That's a sanity check.
  - The target is teacher forced too (for entropy / margin). `target.agree` records where its teacher-forced argmax differs from the APE decode (bf16 near-ties).
- **Sampling (D4).** It runs offline, with no speculative-sampling loop. The target samples 128 tokens at T through its CUDA graph: a forward hook on lm_head copies the logits out of the graph.
  - β_t = Σ min(p_T, q_T), both teacher forced on the sample.
  - E(γ) is the mean over round starts of Σ_j Π β, and the greedy column uses the same estimator on the 0/1 matches. This is fairer than comparing with J2's simulated rounds, which start right after a rejection and are a bit lower.
  - The predicted speedup uses J3 full-draft costs. The cost of the sampling ops is not counted.
- **Adaptive γ (D5).**
  - Rule: the draft always makes one guess, then keeps guessing while the top-1 prob of its last guess is ≥ the threshold, up to γmax. That last guess is kept, because it was already paid for.
  - Offline, the confidences after the first wrong guess are the teacher-forced ones (true prefix), not the ones the draft would see on its own wrong prefix. This is an approximation.
  - The offline cost uses the round model with J3 costs, a verify of γmax + 1 rows, and a catch-up step when all guesses were right. γmax ≤ 7, because J3 has verify only up to k = 8.
  - The real run uses the existing `propose` hook (`AdaptiveProposer`), so `speculative.py` didn't need a change. The verify block stays γmax + 1 wide, and unused slots are padded with token 100277 (pad, which the target never predicts). Each guess needs a host sync to read the prob.
  - Threshold 0 runs the same hook path but always makes γmax guesses. Comparing it with the fixed-γ row of the same γ gives the overhead of the hook path itself.
- **Bytes per step.** This is an estimate: every weight read once, plus K/V at the context (sliding layers capped at the window), plus the embedding row, final norm and logits write. The floor uses the A40 peak of 696 GB/s.
  - `bytes_per_step` counts the merged qkv / gate_up weight and its q,k,v / gate,up views twice (they are separate Parameters on one storage), so the stored `bytes` of full-level drafts, self drafts and `target_bytes` in J11 are too high. `spec_deep_analyze.py` subtracts the merged weights; the table below is already right.

Predicted bytes at 512 context (from the configs):

| draft | GB/step | lm_head share | vs 7B step | floor ms |
|---|---|---|---|---|
| 1b_4 | 0.96 | 0.43 | 0.07 | 1.4 |
| 1b_8 | 1.52 | 0.27 | 0.11 | 2.2 |
| 1b_12 | 2.07 | 0.20 | 0.15 | 3.0 |
| 1b_16 | 2.63 | 0.16 | 0.19 | 3.8 |
| self_4 | 2.47 | 0.33 | 0.18 | 3.6 |
| self_8 | 4.13 | 0.20 | 0.29 | 5.9 |
| self_12 | 5.78 | 0.14 | 0.41 | 8.3 |
| self_16 | 7.43 | 0.11 | 0.53 | 10.7 |

The 1B's lm_head (100k × 2048) is a fixed 0.41 GB. Cutting to 4 layers removes 64% of the bytes, and the lm_head becomes 43% of what's left. If the per-step overhead floor seen in J6 also stays, c will fall much less than 4x.

## Patches needed in shared files
None. Everything runs through the existing hooks (`propose`, `stats`) and the existing classes.

## Things to keep in mind when reading results
- J11 has 1 prompt per domain, so the per-domain speedups are rough. Use the pooled median, and the cost model for the levels and γ that weren't run.
- The teacher-forced α of a cut draft is the greedy α. Self drafts at small K may sit near 0, in which case spec decoding is just slower and the e2e rows show < 1x.
- J12's T = 1.0 samples from base models can drift into odd text, which raises β (both models are uncertain, so p and q are flat and overlap). Read β alongside the target's sample quality, not as "sampling is easier".

## What makes a draft accurate? (D7, D8: J14, J15)
| exp | question |
|---|---|
| D7 | Training match: OLMo 2 1B **Instruct** (`allenai/OLMo-2-0425-1B-Instruct`) as the draft instead of the base 1B. Same size, cost and tokenizer (checked: identical vocab, merges and added tokens; vocab_size 100352, 16 layers). Raw text prompts, no chat template. |
| D8 | Small distillation: train the 1B cut to its first 8 layers (`1b_8`, c ≈ 0.12, α ≈ 0 untrained) to imitate the 7B, and measure how much α it gets back at the same cost. |

Code: `spec_align.py` (D7), `spec_distill.py` (D8), `spec_align_analyze.py` (CPU, tables + `figs/d7_alignment`, `figs/d8_distill`; skips whatever is missing), `tests/test_spec_align.py` (CPU only).

| # | script | what it runs | expected min | `--time` |
|---|---|---|---|---|
| J14 | `spec_j14.sbatch` | `spec_align.py`: teacher forcing of base + instruct on J2's 120 continuations; step cost at full; target + verify k 3/5; end to end γ 2/4 × 8 prompts (1 per domain) for both drafts | ~6 | 12 |
| J15 | `spec_j15.sbatch` | `spec_distill.py train`: 7B generates 192 tokens for 368 training prompts (46 batches of 8); 400 KL steps with α on the 120 eval prompts every 50 steps; checkpoint; cost at full + end to end γ 1-4 × 8 prompts | ~18-22 | 32 |

J14 and J15 don't depend on each other or on J10-J13 (they only read J2 and J1's csv). `--time` assumes ~2 min of model loading (the Instruct weights are read for the first time).

J15 time budget: load ~1.5 min; generation 46 × 192 steps at batch 8 (J3: 29.5 ms/step) ≈ 4.5 min; training at an estimated 0.7-1.5 s/step (7B forward + 8-layer forward/backward on 8 × ≤512 tokens) ≈ 5-10 min; 9 evals × ~10 s; cost + end to end ≈ 3.5 min. The training step time is the least certain number; the log prints s/step every 10 steps. If it runs long, lower `--steps`.

```
sbatch spec_j14.sbatch; sbatch spec_j15.sbatch
# then on the Mac, after copying results/spec_align_<job>.json and spec_distill_<job>.json back:
python spec_align_analyze.py
```

### Files to put on Delta
New: `hsa/spec_align.py`, `hsa/spec_distill.py`, `hsa/spec_j14.sbatch`, `hsa/spec_j15.sbatch`, `hsa/data/distill_prompts.jsonl`. Optional: `tests/test_spec_align.py` (the jobs don't run it; it imports matplotlib, which the Delta venv doesn't have). `spec_align_analyze.py` only runs on the Mac.

Already there and used as is: `hsa/{spec_deep,spec_accept,spec_cost,make_prompts}.py`, `olmo_bench/{draft_variants,speculative,benchmark,fast_decode,kernels,merge}.py`, `hsa/data/spec_prompts.jsonl`, `hsa/results/spec_accept_24795768.json`, `results/tunable/tunableop_a40_spec.csv`. `make_prompts.py` is only imported by `spec_distill.py prompts`, which runs on the Mac; the job itself needs no internet.

Model cache: `allenai/OLMo-2-0425-1B-Instruct` (rev 48d788ec, one 2.97 GB bf16 safetensors) is downloaded in `$HF_HOME`; the base 1B cache was checked unchanged after the download.

### Outputs (`results/`)
- `spec_align_<job>.json`: `accept` has the same layout as `spec_deep_accept` with drafts `base` and `instruct` (per prompt: match + top-1 prob per position, target entropy / margin; per domain: α and simulated E(γ) for γ 1-8). `cost` has the same layout as `spec_deep_cost` (step ms and c of both drafts, target / verify ms, end-to-end rows).
- `spec_distill_<job>.json`: `train` (what was trained on: prompt file, batches, sequence lengths, tokens, timing, lr), `loss` and `grad_norm` per step, `evals` (α and E(γ) per domain at every eval step), `matches` (per-prompt match vectors at step 0 and the end), `cost` (as `spec_deep_cost`, draft `1b_8_kd`), `checkpoint`.
- Checkpoint: `/work/nvme/bikd/$USER/598/distill/<job>/kd_8layers.pt`, the 8 trained layers + final norm in bf16 (~1.1 GB; embeddings and lm_head are the stock 1B's).

### Design choices (D7, D8)
- **D7 reuses J2's continuations** like J10, so `base` should reproduce J2's α (0.796) exactly; that's the sanity check. Both drafts are patched to the full level before the cost runs (patches are per module, so each model gets its own).
- **Training data (D8), strictly disjoint from the eval set.** `data/distill_prompts.jsonl` (built by `python spec_distill.py prompts` on the Mac from the make_prompts cache) has 48 prompts each of conversation (MT-bench), translation, summarization, qa, math, rag (Spec-Bench, same templates as `make_prompts.py`, in file order, skipping every prompt that is in `spec_prompts.jsonl` and any over 1,100 words), 48 HumanEval prompts (HumanEval/15 onwards; the eval set has 0-14), and 32 evenly spaced 250-word windows of `olmo_bench/data/long_prompt.txt` (a textbook chapter, "prose"). Nothing comes from the Sherlock story: the 15 eval fiction windows cover all of it, so **fiction is a domain the draft never trained on**. The job asserts there is no shared prompt; the test also checks no eval prompt's text appears inside a training prompt.
  - The training text is prompt + the 7B's own greedy continuation (192 tokens, APE decoder at batch 8). Prompts are grouped by domain and length, and each batch of 8 is cut from the left to its shortest prompt (≤ 320 tokens, keeping the template's ending), so a batch is one rectangle with no padding. Sequences are ≤ 512 tokens. 46 batches, about 9 passes over the data in 400 steps.
- **Loss:** KL(p_target ‖ q_draft) at T = 1, averaged over every position of the sequence (prompt and continuation), over the target's 100278-token vocab (the draft's padded rows are ignored, as in `DraftDecoder`). Target logits are computed on the fly (`no_grad`, APE-patched 7B).
- **What trains:** the 8 kept layers and the final norm (~0.54 B params); embeddings and lm_head stay frozen. Because `first_layers` shares modules, these are the full 1B's own layers 0-7 and norm: after training, the whole 1B in that process is no longer the stock model, so J15 compares against J2/J11 for the untrained `1b_8` and `1b_16`, and measures the untrained cut's α itself at step 0.
- **Precision:** the model weights stay bf16 (so evals and timing see exactly what's deployed); AdamW (lr 1e-4, no weight decay, 20 warmup steps, cosine to 1e-5, grad clip 1.0) updates an fp32 master copy that is copied back each step. Plain bf16 AdamW would round most updates away at this lr.
- **Eval:** α is teacher-forced greedy agreement with J2's 7B continuations on all 120 prompts, the same as J10. The cost and end-to-end runs reuse `spec_deep.cost_main` unchanged, so the numbers line up with J11's `1b_8` and `1b_16`.

### Things to keep in mind (D7, D8)
- D7's end-to-end check is 8 prompts; use it to confirm the cost and the direction, not to rank domains.
- D8 trains on a few hundred thousand tokens; the result is a lower bound on what distillation can do at this cost, not a tuned number. Watch the α curve for a plateau or a drop (overfitting the 368 sequences) and the fiction curve for transfer to an unseen domain.
- The step-0 α of the cut should match J10's `1b_8` (once J10 has run).

## J16 and J17

| job | script | what it runs | took |
|---|---|---|---|
| J16 | `spec_j16.sbatch` (gpuA100x4-interactive) | A100: tunes the decode/verify/draft shapes into `results/tunable/tunableop_a100_spec.csv`, `spec_cost.py` at b1/b8 × ctx 512/2048, then the draft ladder × γ 2/4 on 8 prompts | 10 min |
| J17 | `spec_j17.sbatch` (gpuA40x4-interactive) | J15 again with 1600 steps, eval every 200 | 27 min |

## How J8-J17 were run
The normal A40 queue was days deep, so J8-J15 and J13 were resubmitted to `gpuA40x4-interactive`. That partition allows one job per user at a time and caps jobs at 1 hour. `run_interactive.sh` submits a list of jobs one after another. The sbatch files still name their original partition; the runner overrides it with `--partition`. J16 names `gpuA100x4-interactive` itself, so it was submitted directly. Interactive and A100 partitions are billed at a higher rate than `gpuA40x4`.

## Fixes after the runs
- `spec_deep.py` printed the "median" speedup as the upper middle value (`sorted(x)[n // 2]`). It now uses `statistics.median`. This only affects the log lines: SPEC_STUDY.md takes every number from the json files.
- `bytes_per_step` (`olmo_bench/draft_variants.py`) counts the merged qkv/gate_up weights twice at the `full` level, because the old q/k/v and gate/up Parameters are views of the merged weight. `spec_deep_analyze.py` removes the duplicate at load (`unmerge_bytes`), so the figures are right. Timings were never affected.
