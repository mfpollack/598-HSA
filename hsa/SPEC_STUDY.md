# What makes a good draft model? (speculative decoding study)

Whether speculative decoding pays off comes down to two things you can measure: the draft's real GPU cost c (how well it runs, not how many parameters it has) and its acceptance α on the real workload. A smaller model is not automatically a cheaper draft, and a simple round-cost model predicts the speedup.
Setup: OLMo 3 7B base target with the full APE stack, OLMo 2 1B drafts (same tokenizer), bf16, one A40 plus one A100 run, greedy and 128 new tokens unless noted. c = draft step / target step. [a, b] is a 95% bootstrap CI over prompts. "est." means calculated, not measured. Jobs, scripts and prompt sets are in `README.md`.

## Summary of findings
- **The draft's engineering decides the result.** The same 1B draft, with the same guesses, goes from 0.80x [0.77, 0.83] (eager) to 1.66x [1.49, 1.74] (full stack, γ = 4) on the A40 (J4). On the A100: 0.46x [0.44, 0.47] to 1.51x [1.33, 1.62] (J21), because a launch-bound draft does not get faster with the GPU (eager c goes from 0.72 to 1.54).
- **The round-cost model predicts the speed.** Round = γ draft steps + one verify (+ a catch-up step). Its ms/token is within about 1-2% of measured over every job.
- **Acceptance depends on the text.** α is 0.91 for code and 0.67 for fiction (0.80 overall), mostly because of how uncertain the 7B itself is.
- **Train the draft the way the target was trained.** The Instruct 1B has α 0.73 vs 0.80 and gets 1.38x [1.30, 1.51] vs 1.65x [1.49, 1.75] at γ = 4 (J22); paired, 0.90x [0.85, 0.96] of the base 1B's speedup.
- **Cutting layers alone gives α ≈ 0.** Distilled on 2M tokens of natural text, the 4 / 8 / 12-layer cuts reach α 0.29 / 0.39 / 0.55 and 1.14x / 1.17x / 1.27x (J18). Distilling the whole 1B does not improve it (α 0.796 → 0.787; paired 0.99x [0.94, 1.06]).
- **The target's own outputs are better training data (confounded).** The 8-layer cut on 122k tokens of 7B continuations (J17) reaches α 0.53 vs 0.39 [0.37, 0.40] on 16x more natural text (J18b); 1.29x vs 1.20x on the same 8 prompts.
- **Domain-matched data helps that domain and hurts the rest.** Code-only: code α 0.59 and 1.44x on code, but 0.29 overall and 1.05x (J19).
- **Real speculative sampling matches the offline estimate.** 1.45x [1.34, 1.54] at T = 0.7 and 1.43x [1.34, 1.48] at T = 1.0, vs 1.64x greedy (J20). Measured per-guess acceptance 0.70 [0.66, 0.75] vs offline β 0.72 [0.68, 0.76].
- **Best recipe: the whole 1B at the full level with adaptive γ, greedy, 1.77x [1.61, 1.89]**, +10% [7, 12%] over γ = 4 (J20). It does not help with sampling.
- **Lockstep batching kills the gain by batch 2-4.** Per-row batching keeps about 1.4-1.5x up to batch 8 (simulated).
- **Energy:** the full draft at γ = 4 uses 34-39% less energy per token than plain decode on both GPUs.
- **Output** matches plain decode except at bf16 near-ties; we do not claim it is identical.

## Draft efficiency ladder (J3, J4+J7, J6, J8; A100 J16, J21)
Same 1B at four levels: eager (HF), fused (our Triton kernels), graph (+ CUDA graph), full (+ merged qkv/gateup, cuDNN attention, TunableOp). Tokens per round are 1.76 / 2.34 / 2.75 / 3.08 at γ = 1-4 at every level, so only cost changes.

| level | draft step (J3) | c | kernels / step (J8) | GPU busy | best median (J4+J7, 48 prompts) | A40, 24 prompts (J4) | A100, 24 prompts (J21) |
|---|---|---|---|---|---|---|---|
| eager | 18.5 ms | 0.72 | 1049 | 27% | 0.81x (γ=2) | 0.80x [0.77, 0.83] | 0.46x [0.44, 0.47] |
| fused | 11.9 ms | 0.46 | 338 | 37% | 1.07x (γ=3) | 1.05x [1.00, 1.08] | 0.64x [0.61, 0.66] |
| graph | 5.8 ms | 0.23 | 338 (1 replay) | 98% | 1.56x (γ=4) | 1.55x [1.41, 1.64] | 1.29x [1.13, 1.38] |
| full | 5.3 ms | 0.21 | 226 (1 replay) | 98% | 1.66x (γ=4) | 1.66x [1.49, 1.74] | 1.51x [1.33, 1.62] |

- Eager and fused are launch-bound; graph and full are bandwidth-bound (DRAM 74-82% of peak vs 91% for the 7B). Even the full draft is only 4.8x cheaper than the 7B step (25.7 ms).
- With graph/full a round is 99% GPU busy; the host gap after verify is 0.17 ms.
- On the A100 the 7B step is 2.19x faster (11.76 ms), eager/fused not at all (c 1.54 / 0.99), full 1.94x (c 0.23). A100 / A40 paired speedup ratios: 0.57 / 0.61 / 0.83 / 0.92. Tokens per round are the same on both GPUs.
- Speedup moves about as much with c as with α: at α ≈ 0.75, c 0.72 → 0.21 gives 0.81x → 1.66x; at c = 0.21, fiction → code (α 0.67 → 0.91) gives 1.08x → 2.04x.
- Long context (4096, b1): graph 1.28x, full 1.50x (γ = 3). The graph draft's c grows to 0.31, full stays at 0.21; verify rises to 1.14 target steps.

## Cost model check
- Mean error 1.3% over all 768 ladder runs (graph/full within 1%, eager/fused 2-2.5% too fast). Without the catch-up step the error is 11.5%.
- Also fits J11 (1.7% over 256 runs), J14 (1.4%), J15 (1.6%), J17 (1.7%), J18/J19 (1.5-2.1%) and the A100 (within 1.3%).
- Oracle draft (c = 0.23, α set by hand, J5): break-even α 0.32 / 0.36 / 0.45 / 0.50 measured vs 0.33 / 0.38 / 0.45 / 0.51 model at γ = 1-4.
- The catch-up step is 11.8% of decode time for the full draft at γ = 1.

| draft cost c | α to break even | α for 1.5x | best γ at α = 0.75 |
|---|---|---|---|
| 0.1 | 0.14 | 0.55 | 5 |
| 0.2 | 0.28 | 0.70 | 4 |
| 0.3 | 0.46 | 0.83 | 3 |
| 0.45 | 0.68 | 0.95 | 3 |
| 0.6 | 0.85 | >0.99 | 2 |

## Acceptance (J2, J10, J12, J13, J20)

| code | translation | summarization | math | conversation | rag | qa | fiction |
|---|---|---|---|---|---|---|---|
| α 0.91 | 0.85 | 0.84 | 0.83 | 0.81 | 0.74 | 0.73 | 0.67 |
| speedup 2.04x | 1.72x | 1.87x | 1.68x | 1.65x | 1.49x | 1.44x | 1.08x |

(α from J2, 120 prompts; speedup full draft γ = 4, J4+J7.)
- **Entropy (J10).** Target entropy < 0.5 nats: draft right 94% of the time; > 2 nats: 50%. Code has 77% low-entropy positions, fiction 26%. Fiction is low because the 7B has many reasonable next words.
- The first guess of a round is right only 72% of the time (it follows a miss). Word starts are rejected at 0.24, word continuations at 0.14. The draft is underconfident: acceptance 0.99 when its top-1 prob > 0.9.
- **Sampling.** Offline β (J12) is 0.72 at T = 0.7 and 0.69 at T = 1.0; real speculative sampling (J20) costs 12-13% of the speedup at γ = 4, and the measured per-guess rate is within 0.03 of β.
- **Adaptive γ** (keep guessing while top-1 prob ≥ 0.45, up to 7): J13 median 1.63x vs 1.55x (8 prompts); J20 1.77x [1.61, 1.89] greedy, +10% [7, 12%] over γ = 4. With sampling: +4% [-3, +12%] at T = 0.7 and +2% [-3, +7%] at T = 1.0.
- Prompt lookup (J5): median 1.06x / 1.10x / 1.12x at γ = 1/2/4; 2.05x on summarization, ≈1.0x on conversation, math and fiction.

## Draft size, self drafts, Instruct (J11, J14, J22)

| draft | c | α (J10) | best measured speedup |
|---|---|---|---|
| 1B, first 4 / 8 / 12 layers | 0.075 / 0.120 / 0.164 | 0.001 / 0.006 / 0.093 | 0.90x / 0.87x / 0.90x |
| whole 1B | 0.208 | 0.796 | 1.57x (γ=4, 8 prompts) |
| 7B's first 4 / 16 layers (self) | 0.18 / 0.53 | 0.015 / 0.097 | 0.84x / 0.67x |
| 1B Instruct (J22, 24 prompts) | 0.208 | 0.728 | 1.38x [1.30, 1.51] (γ=4) |

- Cost is 0.285 ms per layer plus a fixed 0.79 ms (c = 0.031), mostly the lm_head. Keeping 1/4 of the layers gives 2.8x lower c, not 4x.
- 4 of the 7B's layers cost almost as much as the whole 1B (4.5 vs 5.3 ms). Untrained cuts and self drafts are slower than plain decode at every γ.
- Instruct loses α in every domain (up to -0.12) and is slower on 18 of 24 prompts at γ = 4.

## Distillation (J15, J17, J18, J19)

| 8-layer cut (c = 0.120) | data | α | best median speedup |
|---|---|---|---|
| J15 | 7B continuations, 122k tokens, 400 steps | 0.51 | 1.21x (8 prompts) |
| J17 | same, 1600 steps | 0.53 | 1.29x [1.05, 1.55] (8 prompts) |
| J18b | natural text, 2.05M tokens, 500 steps | 0.39 [0.37, 0.40] | 1.17x [1.14, 1.25] (24) / 1.20x (same 8) |
| J19a | code only, 2.05M tokens | 0.29 (code 0.59) | 1.05x (code prompts 1.44x) |
| J19b | fiction only, 2.05M tokens | 0.26 (fiction 0.49) | 1.06x (fiction prompts 1.28x) |

- **Frontier (J18, natural text).** 4 / 8 / 12-layer cuts: α 0.29 / 0.39 / 0.55, 1.14x / 1.17x / 1.27x; distilled whole 1B 1.55x [1.46, 1.68] vs stock 1.65x. More layers win: a cut at c = 0.12 would need α ≈ 0.61 to match the whole 1B.
- **J17 plateaus at α ≈ 0.53 from step 1000**; the training loss keeps falling (0.12 nats/token), so more steps on the same data don't help.
- **Target outputs vs natural text.** J17 leads where the task format matters (translation 0.70 vs 0.27, qa 0.74 vs 0.39, math 0.70 vs 0.36); J18b leads on fiction (0.45 vs 0.27). Confounds: task match (J17's prompts come from the same templates as the eval), J18b also trains the lm_head, different lr schedule, about 2x the token presentations in J17, different sequence lengths, one seed each.
- **Domain-matched.** Code-only beats the mix on code by +0.14 α; other domains lose 0.09-0.32 α.

## Batching (simulated, `spec_batch_sim.py`; measured lockstep J5)
- Measured lockstep (graph draft, Sherlock): 1.19x / 0.96x / 0.83x / 0.80x at B = 1 / 2 / 4 / 8. All rows must accept, so batch acceptance drops from 0.60 to 0.06 at B 8.
- The simulation replays J2 match vectors with J3 costs; it is 11.7% too high on average vs J5, because the fiction stand-in accepts more than Sherlock.

| B | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| full, lockstep | 1.70x | 1.33x | 1.06x | 0.91x |
| full, per-row (continuous) | 1.64x | 1.63x | 1.55x | 1.48x |
| full, static per-row | 1.70x | 1.48x | 1.34x | 1.12x |

- Per-row with the graph draft: 1.40x at B 8. Extrapolated (est.) per-row full: 1.44x / 1.36x / 1.29x at B = 16 / 32 / 64.

## Energy (J4+J7 NVML, J16, J21)
- A40 plain decode 7.15 J/token. Full γ = 4: 4.61 (-35%); graph 4.85 (-32%); fused 5.29 (-25%); eager 5.93 (-17%), even though eager is 19% slower.
- A100: full saves 35% at γ = 4, but eager uses 29-45% more energy than plain decode (the A100's 7B step is only 3.5 J vs 7.7 J).

## Output exactness (J4, J7, J9, J11)
- 30 of 48 prompts are identical to plain decode at every level and γ; mean `tokens_match` 0.79. The split point is the same for every draft (0.81 for all 8 J11 drafts).
- All 13 splits in J9 are at bf16 near-ties (top-1 minus top-2 gap 0 to 0.0625 logits). The k-row verify computes slightly different logits than the 1-row step. Where a tie can flip is set by the prompt; whether it flips varies between jobs.
- `tokens_match` is 0.74 for every greedy config in J20. We do not claim the speculative output is identical to plain decode.

## Rules of thumb
1. Measure c on your GPU; don't guess it from parameter count (eager 1B: c 0.72 on the A40, 1.54 on the A100).
2. Fix launch overhead first (CUDA graphs), more so on a faster GPU.
3. Expect a cost floor from the lm_head (c ≈ 0.03 with a 100k vocab); cutting layers below it saves little.
4. Measure α on your workload and decoding mode. Offline β = Σ min(p, q) predicts sampled acceptance to within about 0.03.
5. Start from a base model pretrained like the target. Never use an untrained cut or self draft. If distilling, use the target's outputs on workload-like prompts; match the domain only for a narrow workload.
6. Pick γ from c and α: 3-4 at c ≈ 0.2, α ≈ 0.75; 1-2 for slow or low-α drafts. Adaptive γ adds about 10% for greedy, nothing for sampling.
7. Batch per row with continuous batching, not in lockstep. Prompt lookup is worth trying on copy-heavy tasks.

## Limitations
- One model pair, bf16, mostly one A40. The A100 is two short runs (8 and 24 prompts, γ 2/4, no profiling, batching, sampling or cut drafts).
- Small samples: 8 prompts (1 per domain) for J11 and J14-J17 end to end, 24 for J18-J22, 1 repeat. Per-domain speedups in J19 come from 3 prompts each.
- Acceptance is mostly teacher forced; the "after a miss" effect was checked only for the whole 1B.
- Speculative sampling: batch 1, one seed, untuned adaptive threshold; T = 1.0 samples not checked for drift.
- Distillation is small and untuned (one lr, one seed). J17 vs J18b is confounded, J18e (frozen lm_head) was not run, and J20 used the weaker J18b checkpoint.
- Batching beyond lockstep is simulated, and B > 8 is extrapolated.
- Job logs print an upper median; the numbers here use the real median from the json files.
- ncu ran without CUDA graphs, nsys inflates eager/fused step times, and J9's top-k hook makes its timings incomparable.
- Bytes per step are estimates (the merged-weight double count is corrected in the analysis).

Figures (`figs/`): f1-f6, d9 from `spec_analyze.py`; d1, d2, d4, d5 from `spec_deep_analyze.py`; d7, d8 from `spec_align_analyze.py`; d6 from `spec_batch_sim.py`; d10, d11 from `spec_distill2_analyze.py`; d12 from `spec_recipe_analyze.py`.
