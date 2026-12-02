# What makes a good draft model? (speculative decoding study)

The tables come from four CPU scripts (run from `hsa/` with `PYTHONPATH=..`), which also write the figures to `figs/`:

| script | jobs | figures |
|---|---|---|
| `spec_analyze.py` | J2-J9, J16 | f1-f6, d9 |
| `spec_deep_analyze.py` | J10-J13 | d1, d2, d4, d5 |
| `spec_align_analyze.py` | J14, J15, J17 | d7, d8 |
| `spec_batch_sim.py` | J2 + J3 (no GPU) | d6 |

Job ids: J2 = 24795768, J3 = 24795769, J4 = 24803176, J5 = 24803177, J6 = 24803178, J7 = 24808721, J8 = 24845517, J9 = 24845562, J10 = 24845490, J11 = 24811046, J12 = 24845712, J14 = 24845530, J15 = 24845936, J13 = 24846416, J16 = 24847565 (A100), J17 = 24848634. "est." means calculated, not measured.

**Main claim.** Whether speculative decoding pays off comes down to two things you can measure: what the draft really costs on the GPU (how well it runs, not how many parameters it has), and how often its guesses are accepted on the real workload (the kind of text, greedy vs sampled, how requests are batched). A smaller model is not automatically a cheaper draft. A simple round-cost model predicts when speculation helps.

## Setup
- **Target:** OLMo 3 7B base with the full APE stack. **Draft:** OLMo 2 1B base (same tokenizer). Both run on one A40, in bf16. J16 repeats the cost ladder on one A100 (Part 4).
- **Decoding:** greedy, 128 new tokens unless noted. "Speedup" is plain APE decode ms/token divided by speculative ms/token on the same prompt.
- **Draft levels:** the same 1B model at 4 efficiency levels.

| level | what it adds |
|---|---|
| eager | HF forward with a static cache |
| fused | our Triton kernels |
| graph | fused + static cache + CUDA graph |
| full | graph + mask, slots, qkv, gateup, tunable, cudnn |

- **Prompts:** 120 prompts in 8 domains (15 each) for acceptance (J2, J10, J14, J15, J17 evals). The ladder runs use 48 of them, 6 per domain (J4 has the first 3, J7 the next 3). J11/J14-J17 end-to-end runs use 8 prompts (1 per domain, the first of each, so they are also in J4).
- **c** is the draft step time divided by the target step time. **α** is how often a guess is right.

## Headline result
The draft model and its guesses stay the same at every level. Tokens per round are 1.76 / 2.34 / 2.75 / 3.08 at γ = 1-4 for all four levels (J4+J7, 48 prompts). Only the draft's speed changes, and that alone takes speculation from a 19% slowdown to a 1.66x speedup (`figs/f1_draft_cost`).

| level | draft step (J3) | c | best median speedup (J4+J7) | p25-p75 |
|---|---|---|---|---|
| eager | 18.5 ms | 0.72 | 0.81x (γ=2) | 0.76-0.85 |
| fused | 11.9 ms | 0.46 | 1.07x (γ=3) | 0.97-1.15 |
| graph | 5.8 ms | 0.23 | 1.56x (γ=4) | 1.35-1.74 |
| full | 5.3 ms | 0.21 | 1.66x (γ=4) | 1.44-1.81 |
| 7B target step | 25.7 ms | 1 | | |

Speedup moves about as much with c as with α:
- **Changing c (fixed α):** at a fixed α ≈ 0.75, going from c = 0.72 to c = 0.21 moves the median speedup from 0.81x to 1.66x.
- **Changing α (fixed c):** at the full draft's c = 0.21, going across domains from α = 0.67 (fiction) to α = 0.91 (code) moves it from 1.08x to 2.04x.

The new experiments refine both halves:
- **On cost:** cutting the draft's layers lowers c, but not in proportion, because the lm_head is a fixed cost (J11). On a faster GPU (A100, J16) the launch-bound drafts don't speed up at all while the 7B gets 2.2x faster, so their c doubles and the efficient drafts matter even more.
- **On acceptance:** α depends on how well the draft was trained to match the target (J14, J15), on how uncertain the target is (J10), and on sampling (J12).

## Part 1: what the draft costs

**1. Draft ladder (J3, J4+J7).** The fused kernels cut the draft step by 36%, and the CUDA graph cuts it by another 51%. These two steps make almost all of the difference. The rest of the full stack adds only 9% more (5.8 → 5.3 ms), and the speedup goes from 1.56x to 1.66x. For graph/full, speedup grows with γ up to γ = 3-4. For eager it peaks at γ = 2 and for fused at γ = 3, because each extra guess costs too much (`figs/f4_speedup`).

**2. Why each level costs what it does (J6 ncu + nsys, J8 nsys with graph nodes traced, J3 power).**

| | eager | fused | graph | full | 7B step |
|---|---|---|---|---|---|
| host kernel launches per draft step (nsys) | 1049 | 338 | 1 graph replay | 1 graph replay | |
| kernels per draft step (J8) | 1049 | 338 | 338 | 226 | |
| kernels per decoder layer (ncu) | 63 | 19 | 19 | 12 | 12 |
| GPU busy, % of the step (J8) | 27% (42% of the J3 step) | 37% (50%) | 98% | 98% | |
| DRAM % of peak (ncu, time weighted) | 53 | 74 | 74 | 82 | 91 |
| average power (J3) | 139 W | 161 W | 241 W | 261 W | 299 W (power cap) |

- **Eager and fused are launch-bound.** The GPU sits idle for more than half of each step while the CPU launches small kernels. That's the same problem the APE work fixed for the 7B.
- **Graph and full keep the GPU busy (98%, now measured in J8), and then the draft is limited by memory bandwidth.** Full gets closer to the 7B's DRAM use (82% vs 91%) with fewer, merged kernels.
- **Even the best draft is only 4.8x cheaper than the 7B step.** Its kernels use the memory bandwidth less well, and the lm_head (100k vocab) is a bigger share of a small model (item 3).

**3. The measured round timeline (J8, nsys with `--cuda-graph-trace=node`, γ = 2, 64 tokens, 36 rounds).**

| | eager | fused | graph | full |
|---|---|---|---|---|
| draft step under nsys | 29.2 ms | 16.4 ms | 6.0 ms | 5.4 ms |
| draft step without profiler (J3) | 18.5 ms | 11.9 ms | 5.8 ms | 5.3 ms |
| GPU busy in the draft step | 7.7 ms | 6.0 ms | 5.9 ms | 5.3 ms |
| verify | 26.5 ms | 26.5 ms | 26.5 ms | 26.5 ms |
| GPU gap after verify | 0.17 ms | 0.18 ms | 0.17 ms | 0.17 ms |
| GPU busy, % of round | 49% | 64% | 99% | 99% |

- **nsys inflates the eager and fused steps** (+58% and +38%): tracing makes each of their 1049/338 host launches slower. The GPU busy time is not inflated: eager's 7.7 ms matches J6's 42% of the 18.5 ms J3 step. Graph and full are only 2% slower under nsys. So take step times from J3, and the busy/idle split from J8.
- **Verify is 26.5 ms at every level, 445 kernels, and essentially always busy.**
- **The host overhead per round is small.** After each verify the GPU waits 0.17 ms (the sync, the host reading the accepted count, and launching the next draft). That's 0.5% of a full-level round. J4 measured 0.006 ms of host time after the sync, so most of the 0.17 ms is the sync and copy itself.
- With graph/full the round is 99% GPU busy, so the cost model's "draft steps + verify" is the whole story there.

**4. Draft size: cutting the 1B's layers (J11, `figs/d1_size`, `figs/d1_bytes`).** The 1B was cut to its first 4/8/12/16 layers (keeping its final norm and lm_head, no retraining).

| draft | step, graph | step, full | c (full) | GB/step (est.) | lm_head share | α (J10) | tok/round γ=1 (J11) | best measured speedup |
|---|---|---|---|---|---|---|---|---|
| 1b_4 | 2.06 ms | 1.93 ms | 0.075 | 0.97 | 43% | 0.001 | 1.00 | 0.90x (γ=1) |
| 1b_8 | 3.32 ms | 3.07 ms | 0.120 | 1.52 | 27% | 0.006 | 1.01 | 0.87x (γ=1) |
| 1b_12 | 4.58 ms | 4.21 ms | 0.164 | 2.07 | 20% | 0.093 | 1.10 | 0.90x (γ=1) |
| 1b_16 (whole 1B) | 5.84 ms | 5.35 ms | 0.208 | 2.63 | 16% | 0.796 | 1.73 | 1.57x (γ=4) |

- **Cost falls linearly with layers, but there is a fixed floor.** A straight line fits all four points to within 0.001 ms: 0.285 ms per layer (full; 0.316 for graph) plus a fixed 0.79 ms (c = 0.031). The fixed part is mostly the lm_head: 0.41 GB, about 0.59 ms at the A40's peak bandwidth. So keeping 1/4 of the layers gives 2.8x lower c, not 4x.
- **At the full level the cut drafts reach about 490-500 GB/s (70-72% of the 696 GB/s peak).** The 7B step reaches 547 GB/s (79%).
- **An untrained cut is useless.** α is about 0 up to 8 layers and 0.09 at 12, and only the whole 1B (0.80) is usable. Every cut gives about one token per round and is 10-35% slower than plain decode at every γ (`figs/d2_self_spec` b).
- **The cost model predicts these runs.** Over all 256 J11 runs, the model's ms/token is within 1.7% on average (2.0% at worst). The J10 acceptance plus the measured cost predict 1.65x for the whole 1B vs 1.57x measured (8 prompts).
- **The bytes estimate had a double-counting bug, now corrected in the analysis.** `bytes_per_step` (`olmo_bench/draft_variants.py`) counts parameters with `parameters()`. After the qkv/gateup merge, q/k/v and gate/up are views of the merged weight but are separate Parameters, so their bytes were counted twice. This affected the full-level cuts, the self drafts and the target (for example, 4.10 vs 2.63 GB for the whole 1B, and 23.0 GB for the 7B step, which would mean 897 GB/s, above the A40's peak). `spec_deep_analyze.py` now subtracts the merged weights. After that, the full-level cuts have exactly the graph-level bytes, and the 7B step is 14.0 GB. No timing was affected.

**5. Self-speculation (J11).** The draft is the 7B's own first 4/8/12/16 layers, plus its final norm and lm_head, with no early-exit training.

| draft | step | c | GB/step (est.) | α (J10) | tok/round γ=1 | best measured speedup |
|---|---|---|---|---|---|---|
| self_4 | 4.51 ms | 0.18 | 2.47 | 0.015 | 1.02 | 0.84x (γ=1) |
| self_8 | 7.54 ms | 0.29 | 4.13 | 0.027 | 1.02 | 0.77x |
| self_12 | 10.56 ms | 0.41 | 5.78 | 0.043 | 1.04 | 0.71x |
| self_16 | 13.59 ms | 0.53 | 7.43 | 0.097 | 1.11 | 0.67x |

- **4 of the 7B's layers cost almost as much as the whole 1B** (4.5 vs 5.3 ms). Each 7B layer reads 405 MB vs 134 MB for a 1B layer, so it costs 0.76 ms vs 0.29 ms. The 7B's lm_head (0.82 GB) also makes the fixed part 1.49 ms (c = 0.058), twice the 1B's.
- **Without early-exit training, α stays below 0.1** even at half the model (16 layers). Self-speculation is slower than plain decode at every depth and γ.
- So a "free" self draft is neither cheap nor accurate here. Even at the 1B's α it would sit at about the 1B's c. It would need early-exit training (as in LayerSkip) and shared K/V to make sense.

## Part 2: how often the guesses are accepted

**6. Acceptance across domains (J2, 120 prompts, teacher forced).** α is 0.80 overall:

| code | translation | summarization | math | conversation | rag | qa | fiction |
|---|---|---|---|---|---|---|---|
| 0.91 | 0.85 | 0.84 | 0.83 | 0.81 | 0.74 | 0.73 | 0.67 |

- **A guess right after a correction is harder.** The first guess of a round is right only 72% of the time, and later guesses 77%, 78%, 83%... This happens because each round starts right after the draft was wrong. So using α = 0.80 with the usual "independent guesses" formula overestimates tokens per round. The figures use an "iid-equivalent" α (0.755 for the 48 ladder prompts) fitted to the measured tokens per round.
- **The n-gram draft does much worse.** It gets 1.32 tokens per round at γ = 3, vs 2.83 for the 1B.
- J10 and J14 reproduce J2's α (0.796) exactly for the stock 1B, which is a sanity check on the teacher-forcing code.

**7. What fails and why (J10, whole 1B, 15,240 positions; `figs/d5_calibration`, `figs/d5_token_type`).**
- **The draft's confidence predicts acceptance, but it's underconfident.** Acceptance is 0.33-0.35 when its top-1 prob is below 0.2, 0.69 at 0.5-0.6 and 0.99 above 0.9. Every bin is above the diagonal. 44% of positions have a top-1 prob above 0.9.
- **Word starts fail, word endings don't.** The rejection rate is 0.24 for the first token of a word (61% of all positions), 0.25 for newlines, 0.19 for digits, and only 0.14 for word continuations and punctuation and 0.04 for spaces. Once a word has started, the draft usually finishes it. The hard choice is which word comes next.
- **Fiction vs code is mostly about how uncertain the target is.** When the target's entropy is below 0.5 nats, the draft is right 94% of the time. Above 2 nats it is right 50% of the time. Within the same entropy band the domains look alike (low: 0.90-0.99, high: 0.41-0.63). What differs is how often each band comes up:

| | code | math | conversation | translation | fiction |
|---|---|---|---|---|---|
| α | 0.91 | 0.83 | 0.81 | 0.85 | 0.67 |
| mean target entropy (nats) | 0.46 | 0.44 | 0.56 | 1.35 | 1.69 |
| positions with entropy < 0.5 | 77% | 75% | 63% | 51% | 26% |
| positions with entropy > 2 | 7% | 5% | 7% | 26% | 37% |
| α at entropy > 2 | 0.52 | 0.44 | 0.41 | 0.63 | 0.45 |

  Fiction is low because the 7B itself has many reasonable next words, not because the 1B is bad at stories. Translation is the exception: it is uncertain often, but the 1B and 7B tend to agree even then (0.63).

**8. Training match: base vs Instruct 1B (J14, `figs/d7_alignment`).** OLMo 2 1B Instruct as the draft has the same size, cost (5.35 ms, c = 0.208) and tokenizer as the base 1B.
- **α drops from 0.796 to 0.728, and it drops in every domain.** The biggest drops are translation (-0.12), math (-0.12), fiction (-0.12) and qa (-0.09). Conversation, rag, code and summarization drop by only 0.02-0.03.
- **End to end (8 prompts):** 1.39x vs 1.57x at γ = 4 (2.85 vs 3.03 tokens per round), and 1.39x vs 1.47x at γ = 2.
- Instruction tuning moved the 1B away from what the base 7B would say. The same family and tokenizer is not enough: the draft should be trained the same way as the target.

**9. Distillation (J15, `figs/d8_distill`).** We trained the 8-layer cut (c = 0.12, α ≈ 0 untrained) to imitate the 7B: KL on the 7B's own continuations of 368 training prompts (122k tokens), 400 steps. That took 4.4 min of generation and 4.9 min of training. Fiction was never in the training data.

| step | 0 | 50 | 100 | 200 | 300 | 400 | whole 1B |
|---|---|---|---|---|---|---|---|
| α (eval, all) | 0.006 | 0.38 | 0.45 | 0.48 | 0.51 | 0.51 | 0.80 |

- **α at step 400 by domain:** qa 0.72, math 0.69, translation 0.68, code 0.54, summarization 0.45, rag 0.41, conversation 0.38, fiction 0.26. qa almost matches the whole 1B (0.73), while code stays far below it (0.54 vs 0.91). Fiction gains the least but still goes from 0.01 to 0.26 without any fiction training.
- **Most of the gain comes in the first 50 steps.** The KL loss falls from 10.0 to 0.44 nats/token. α was still rising slowly at the end (+0.003 per 50 steps), so J17 trained longer.
- **The cost doesn't change (c = 0.120), and the draft now pays off.** Median speedup is 1.17 / 1.21 / 1.20 / 1.12x at γ = 1-4 (8 prompts), vs 0.87x untrained and 1.57x for the whole 1B. Like any low-α draft, it wants a small γ.
- **Break-even placement (est., the round-cost model at c = 0.12, verify 1.03).** At this cost the draft breaks even at α ≈ 0.17, so even a modest distillation clears it. To match the whole 1B's 1.57x it would need α ≈ 0.61, and α ≈ 0.65 to match the whole 1B's model value.
  - The model puts α = 0.51 at 1.37x, but 1.21x was measured. End to end the draft gets only 1.46 tokens per round at γ = 1 (iid α ≈ 0.46), and α varies a lot between the 8 prompts (0.94-2.28x at γ = 4).
  - With the measured accept counts, the model's ms/token is within 1.6% (J15) and 1.4% (J14).
- **On the (c, α) map** (`figs/d8_distill` c), distillation moves the cut straight up from the "loses" region to the 1.2x line. The whole 1B is still better.

**9b. Longer distillation (J17, `figs/d8_distill` b).** Same setup and the same 122k training tokens, but 1600 steps (19 min of training), eval every 200. Each step trains on one group of 8 continuations, so 1600 steps is about 35 passes over the data.

| step | 0 | 200 | 400 | 600 | 800 | 1000 | 1200 | 1600 | J15 (400) | whole 1B |
|---|---|---|---|---|---|---|---|---|---|---|
| α (eval, all) | 0.006 | 0.475 | 0.491 | 0.510 | 0.513 | 0.524 | 0.527 | 0.527 | 0.514 | 0.80 |

- **α plateaus at about 0.53 from step 1000 (about 22 passes).** The training loss keeps falling (mean of the last 50 steps: 0.45 nats/token at the end of J15, 0.12 at the end of J17), so after step 1000 the draft is fitting the 122k training tokens better without getting better on the eval prompts. More steps on the same data won't close the gap; more (or more varied) data might, but we did not test that.
- J17 at step 400 (0.491) is below J15's step 400 (0.514). The learning rate decays over the run's total length, so at step 400 J17 is still at a high learning rate. The 4x longer run buys only +0.013 α over J15.
- **By domain at step 1600:** qa 0.74, translation 0.70, math 0.70, code 0.56, summarization 0.45, rag 0.41, conversation 0.39, fiction 0.27. qa is now slightly above the whole 1B (0.73). The other domains are still far below it.
- **End to end (8 prompts, c = 0.120 unchanged):**

| γ | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| J17 median | 1.21x | 1.29x | 1.27x | 1.20x |
| J15 median | 1.17x | 1.21x | 1.20x | 1.12x |
| J17 mean | 1.22x | 1.34x | 1.37x | 1.35x |
| J15 mean | 1.22x | 1.32x | 1.34x | 1.31x |
| J17 / J15 tokens per round | 1.46 / 1.46 | 1.67 / 1.66 | 1.79 / 1.77 | 1.84 / 1.81 |

- **Most of the J15 → J17 difference in the median is from the 8 prompts, not the draft.**
  - At γ = 3 the 8 prompts form two groups. conversation, translation, rag and fiction (teacher-forced α 0.27-0.35 on that prompt) sit at 0.97-1.08x. summarization, qa, math and code (α 0.62-0.87) sit at 1.45-2.20x. The median of 8 is the midpoint between the two groups, so it moves a lot when one prompt near the edge changes.
  - The prompt that changed most is code-00: α 0.54 → 0.62, 1.35x → 1.48x at γ = 3. qa-00 went up (2.10 → 2.20x), math-00 went down (1.83 → 1.75x), and the low group moved by less than ±0.04x.
  - The mean speedup (+2%), the pooled speedup (total plain time / total spec time, 1.25 → 1.26x at γ = 3) and the tokens per round (+1%) all moved by about as much as α did (+0.013). Timing is not the cause: plain decode (25.89 ms) and the draft step (3.07 ms) are the same in both runs.
  - So the longer run is slightly better, but by about 1-2% overall, not the 5-7% the medians suggest. With 1 prompt per domain we can't separate this from prompt-to-prompt variation.
- **The job log overstates the speedup.** `spec_distill.py` (and `spec_deep.py`) print `sorted(speedups)[len // 2]`, which for 8 prompts is the 5th value, not the median. The J17 log says 1.28 / 1.42 / 1.45 / 1.42x; the log for J15 says 1.23 / 1.29 / 1.35 / 1.28x. All the tables here use the real median from the json files.
- **The cost model still fits.** The model's ms/token is within 1.7% of measured. The teacher-forced α of 0.527 predicts 1.39x (γ = 3). End to end the draft gets an iid α of only 0.46-0.47 from its tokens per round (rounds start after a miss), and at that α the model predicts 1.29-1.31x, close to the pooled 1.26-1.28x.
- **Compared with the whole 1B (c = 0.21, 1.57x median at γ = 4, J11 on the same 8 prompts):** the distilled 8-layer cut is 0.09 cheaper in c but 0.27 lower in α, and its best median is 1.29x (γ = 2). The model says it would need α ≈ 0.61 to match the whole 1B. The plateau at 0.53 means it won't get there with this data, so here the whole 1B is the better draft.

**10. Sampling (J12, 48 prompts, `figs/d4_sampling`).** With sampling, a guess is accepted with probability β = Σ min(p, q) (both models teacher forced on a 128-token sample at temperature T).

| | greedy α | β, T = 0.7 | β, T = 1.0 |
|---|---|---|---|
| all | 0.80 | 0.72 | 0.69 |
| code | 0.91 | 0.82 | 0.73 |
| translation | 0.85 | 0.75 | 0.68 |
| fiction | 0.67 | 0.55 | 0.56 |
| best speedup (est., J3 full costs) | 1.81x | 1.57x | 1.48x |

- **Sampling costs 13% (T = 0.7) to 18% (T = 1.0) of the predicted speedup.** Low-entropy domains like code lose the most, because greedy agreement there was near-certain.
- This estimator ignores the "round starts after a miss" effect, so its greedy 1.81x is above the measured 1.66x. Compare the columns with each other, not with the measured runs. The cost of the sampling ops is not counted either.
- qa goes up from T 0.7 to 1.0 (0.63 → 0.67). With base models at T = 1.0 the samples can drift into odd text, where both models are unsure and overlap more. The sample text was not checked.
- The cut and self drafts stay at β ≤ 0.08 at any T.

## Part 3: putting it together

**11. End-to-end runs and the cost model (J4+J7).** By domain (full draft, γ = 4, median of 6 prompts):

| code | summarization | translation | math | conversation | rag | qa | fiction |
|---|---|---|---|---|---|---|---|
| 2.04x | 1.87x | 1.72x | 1.68x | 1.65x | 1.49x | 1.44x | 1.08x |

The cost model is: round = γ draft steps + one verify (+ one "catch-up" draft step when all γ guesses are right). With the measured costs, it predicts ms/token with a mean error of 1.3% over all 768 runs:
- graph/full are within 1% at every γ;
- for eager/fused the model is 2-2.5% too fast;
- without the catch-up step, the error is 11.5% (up to 25% for eager at γ = 1).
- The same model fits the new drafts: the mean error is 1.7% over J11's 256 runs (cuts and self drafts), 1.4% for J14 and 1.6% for J15.

So the catch-up step is a real cost: 11.8% of decode time for the full draft at γ = 1. It could be folded into the next round's first draft step. The model (est.) says this would help slow drafts the most: fused at α = 0.75 would go from 1.07x to 1.20x.

**12. The extremes (J5).**
- **Prompt lookup (c ≈ 0, 16 prompts).** The median is 1.06x / 1.10x / 1.12x at γ = 1/2/4, but it ranges from 0.97x to 3.0x by prompt.
  - It's strong when the answer copies the prompt (median of 2 prompts per domain): summarization 2.05x, which beats the 1B draft's 1.87x, code 1.82x, rag 1.61x.
  - It's useless on conversation, math and fiction (≈1.0x).
- **Oracle draft (real graphed draft cost, c = 0.23, α set by hand).**

| γ | measured break-even α | model break-even α |
|---|---|---|
| 1 | 0.32 | 0.33 |
| 2 | 0.36 | 0.38 |
| 3 | 0.45 | 0.45 |
| 4 | 0.50 | 0.51 |

  - The model's ms/token is within ±7% of measured at all 24 (α, γ) points, and mostly within ±3%.
  - The α here is the iid rate fitted from tokens per round. The logged `accept_rate` (accepted / proposed) is a different, lower number.

**13. Adaptive γ (D5, `figs/d5_adaptive`).** Rule: always make one guess, then keep guessing while the draft's top-1 prob is ≥ a threshold, up to γmax.
- **Offline estimate (J10 match vectors + J3 full costs):** one global setting (γmax 7, threshold 0.45) gives 1.77x vs 1.65x for the best fixed γ (4), +7%. It helps every domain by 0.03-0.15x. Tuning the setting per domain adds at most 0.03x more. The best fixed γ per domain ranges from 3 (qa, rag, fiction) to 6 (code).
- The offline number is an estimate: after a wrong guess it uses the draft's confidence on the true prefix, and it doesn't charge for the host sync each guess needs.
- **Measured (J13, full draft, 8 prompts, 1 per domain).** The median speedup is 1.63x with γmax 7 and threshold 0.45, against 1.55x for fixed γ=4 and 1.52x for fixed γ=3.
  - The adaptive rule beats fixed γ=4 on 7 of the 8 prompts, by about 7% on average. That matches the offline estimate of +7%.
  - It makes fewer guesses per round (3.3 vs 4.0) but gets more tokens per round (3.21 vs 3.02), because its acceptance is higher (0.66 vs 0.51).
  - Threshold 0.35 and γmax 6 are within 2% of the best setting, so the rule isn't sensitive to the exact threshold.

**14. Energy (J4+J7 NVML, decode only; J3 per-phase power).** Plain decode uses 7.15 J/token.

| | full γ=4 | graph γ=4 | fused γ=3 | eager γ=2 |
|---|---|---|---|---|
| J/token | 4.61 | 4.85 | 5.29 | 5.93 |
| vs plain | -35% | -32% | -25% | -17% |

- **Surprising: the eager draft saves 17% energy even though it's 19% slower.** The draft phase draws only 139-261 W, compared with 275 W for verify and 299 W for a target step. A verify of 2-5 tokens costs about one target step of energy (7.25 vs 7.68 J).
- An estimate from J3's per-phase energies comes out 1-14% below the measurement. It doesn't count the time between phases.

**15. Where the gain disappears (J5, J3).**

*Lockstep batching (graph draft, 512-token Sherlock chunks).*

| batch | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| best speedup | 1.19x | 0.96x | 0.83x | 0.80x |

- **The cause is acceptance, not cost.** All rows must accept, so at γ = 1 the batch acceptance drops from 0.60 to 0.26 / 0.09 / 0.06, while each row alone stays at 0.56-0.70.
- **The costs barely move with batch.** The graph draft's c stays 0.23-0.25 at ctx 512. Verify of 4 rows costs 1.02-1.09 target steps (J3).

*4096-token prompt (b1).* Graph gets 1.28x and full 1.50x (γ = 3).
- **The two drafts diverge at long context.** The graph draft's step grows from 5.8 to 8.8 ms (c 0.23 → 0.31). The full draft (cuDNN attention) only grows from 5.3 to 6.1 ms (c stays 0.21).
- **Verify gets relatively more expensive.** At 4096, verify costs 1.14 target steps at batch 1, vs 1.03 at 512. The verify path uses the default SDPA backend instead of cuDNN, so this is probably fixable.

*Per-row batching* keeps most of the gain (simulated, see Experiment 6 below): 1.40x (graph) / 1.48x (full) at B 8, where lockstep is below 1.

## Part 4: A100 (J16, `figs/d9_gpu_compare`)
J16 reran the cost measurements and a small ladder on one NVIDIA A100-SXM4-40GB, with TunableOp re-tuned for the A100 (`results/tunable/tunableop_a100_spec.csv`). It has timing and NVML energy only (no ncu or nsys). End to end it ran 4 levels × γ 2/4 × 8 prompts (1 per domain), so the A40 column below uses the same 8 prompts and γ from J4. A100 nodes and the interactive queues are billed at a higher rate per minute than the A40 batch queue, so this was one short job (about 10 min).

| b1, ctx 512 | A40 (J3) | A100 (J16) | A40 / A100 |
|---|---|---|---|
| 7B target step | 25.70 ms | 11.76 ms | 2.19x faster |
| verify k = 5 | 1.03 target steps | 1.07 target steps | |
| draft eager | 18.5 ms (c 0.72) | 18.1 ms (c 1.54) | 1.02x |
| draft fused | 11.9 ms (c 0.46) | 11.7 ms (c 0.99) | 1.01x |
| draft graph | 5.8 ms (c 0.23) | 3.5 ms (c 0.30) | 1.67x |
| draft full | 5.3 ms (c 0.21) | 2.75 ms (c 0.23) | 1.94x |
| best median speedup, same 8 prompts: eager / fused / graph / full | 0.78 / 1.01 / 1.46 / 1.57x | 0.45 / 0.62 / 1.21 / 1.41x | |

- **The 7B got 2.2x faster, about the same as the bandwidth ratio** (1555 vs 696 GB/s on the datasheets). It reads about 1190 GB/s on the A100 (77% of peak, est.) vs 547 GB/s (79%) on the A40.
- **The eager and fused drafts did not get faster at all.** They are launch-bound (Part 1, item 2), so the host CPU sets their speed, not the GPU. Their c doubled: eager 0.72 → 1.54 and fused 0.46 → 0.99, so a draft step costs as much as or more than a 7B step. Both lose badly: 0.45x and 0.62x.
- **The graphed drafts mostly kept up.** Full got 1.94x faster and its c only went from 0.21 to 0.23. Graph got only 1.67x faster (c 0.23 → 0.30); at ctx 2048 it is at c 0.39 vs 0.24 for full, so the cuDNN attention and merged kernels matter more on the A100. The full draft reaches about 960 GB/s (61% of peak, est.) vs 72% on the A40, so its fixed per-step overhead is a bigger share on the faster GPU.
- **Verify is also relatively more expensive on the A100:** 1.07 target steps at ctx 512 (1.09 measured in the end-to-end run) and 1.23 at ctx 2048, vs 1.03 and 1.08 on the A40. With the slightly higher c, this is why the full draft gets 1.41x instead of 1.57x.
- **The gap between the levels got wider.** On the A40, going from eager to full doubled the speedup (0.78x → 1.57x on these 8 prompts). On the A100 it tripled it (0.45x → 1.41x). This supports the main claim: what a draft costs depends on how well it runs on that GPU, and the faster the GPU, the more a launch-bound draft is behind.
- **Acceptance doesn't change with the GPU.** Tokens per round are 2.29 / 2.99 (γ 2 / 4) on the A100 and 2.30 / 3.02 on the A40.
- **The cost model holds on the A100.** Its ms/token is within 1.3% on average at every level (0.4-1.2% too fast), slightly better than on the A40 for eager/fused (2-3%).
- **Energy (NVML, decode only).** The full draft saves 35% energy per token at γ = 4 (31% on the A40 for these prompts). But the eager draft now costs 29-45% *more* energy than plain decode, while on the A40 it saved 9-11% on these prompts. The A100's 7B step is cheap (3.5 J vs 7.7 J), and a slow eager round mostly draws power while the GPU waits on the CPU.
- **Not checked on the A100:** batching (only the J16 step costs at b8), long prompts, adaptive γ, the cut/distilled drafts, and ncu/nsys profiles. The A100's break-even contours differ from the A40's (higher verify cost), and eager/fused sit at c ≥ 1, so the A100 points are not added to `figs/f3_break_even`.

## What this means for picking a draft
These numbers come from the cost model checked above, with verify ≈ 1.03 target steps (A40), batch 1, and the best γ ≤ 7. On the A100 verify is about 1.07-1.09 target steps, which raises every threshold a little.

| draft cost c | α needed to break even | α needed for 1.5x | best γ at α = 0.75 |
|---|---|---|---|
| 0.1 | 0.14 | 0.55 | 5 |
| 0.2 | 0.28 | 0.70 | 4 |
| 0.3 | 0.46 | 0.83 | 3 |
| 0.45 | 0.68 | 0.95 | 3 |
| 0.6 | 0.85 | >0.99 | 2 |

Rules of thumb:
1. **Measure c on your GPU. Don't guess it from parameter count.** Our 1B was at c = 0.72 out of the box and 0.21 after engineering. 4 of the 7B's 32 layers cost c = 0.18, almost as much as the whole 1B. The same eager draft is at c = 0.72 on the A40 and 1.54 on the A100, so c from one GPU doesn't carry over.
2. **Fix launch overhead first, and more so on a faster GPU.** CUDA graphs (or a compiled draft) were worth more than anything else here. A launch-bound draft does not speed up with the GPU while the target does: on the A100 the eager draft goes from 0.78x to 0.45x, and the gap from eager to full grows from 2x to 3x.
3. **Expect a cost floor.** A draft always pays for its lm_head and per-step overhead: c ≈ 0.03 here with a 100k vocab. Cutting layers below that floor saves little.
4. **Measure α on your workload, the way you'll run it.**
   - Low-entropy text (code, math) gets α ≈ 0.9; open-ended text (fiction) about 0.67.
   - Sampling at T = 0.7-1.0 costs 0.07-0.10 of α.
   - A draft trained differently from the target (Instruct vs base) loses 0.07.
5. **A draft has to be trained to match the target.**
   - A cut or self draft with no training has α ≈ 0 and always loses.
   - A short distillation (5 min) lifts an 8-layer cut from α 0.01 to 0.51 and from 0.87x to 1.21x.
   - Training 4x longer on the same 122k tokens (J17) only reaches α 0.53 (plateau from about 22 passes) and 1.29x.
   - At c = 0.12 it needs α ≈ 0.61 to beat the whole 1B (1.57x), so with this little data the whole 1B is still the better draft.
6. **Pick γ from c and α.** Use γ = 3-4 for a draft at c ≈ 0.2 with α ≈ 0.75, and γ = 1-2 for slow or low-α drafts. Confidence-based adaptive γ (keep guessing while the draft's top-1 prob ≥ 0.45, up to 7) adds about 7%, measured in J13.
7. **Check c at your real context length.** A draft with poor attention kernels gets relatively more expensive at long context.
8. **Prompt lookup is nearly free.** It's worth trying on copy-heavy tasks like summarization, RAG and code edits.
9. **Batch per row, not in lockstep.** With lockstep batching the gain is gone by batch 2-4. Per-row with continuous batching keeps about 1.4-1.5x up to B 8 (sim).
10. **Energy savings follow the speedup more on a fast GPU.** On the A40 even the eager draft saved 17% energy while being 19% slower. On the A100 the eager draft uses 29-45% more energy than plain decode; the graphed drafts still save about a third on both GPUs.

## Output match (`tokens_match`, J4, J7, J9)
**What it measures.** `tokens_match` is the fraction of the 128 positions where the speculative token equals the plain-decode token at the same position (averaged over rows for batches). It is not a yes/no flag. Once the two outputs split, the text shifts and most later positions differ, so one early split gives a low score. `first_divergence` is the first position that differs.

**What we see (J4+J7).**
- 30 of 48 prompts are identical to plain decode at every level and γ. The other 18 split, which gives a mean of 0.79.
- For each prompt, the split point is the same for all 4 levels and all 4 γ, even though the levels' guesses differ in 69 of 192 prompt × γ cases.
- The split doesn't depend on the draft at all. In J11, the mean `tokens_match` is 0.81 for every one of the 8 drafts, including cuts that get almost nothing right. It is also one value per job in J14 (0.73) and J15 (0.75).

**Near ties (J9).** J9 reran the 7 J4 prompts that split, plus the Sherlock text, with the full and the oracle draft (γ 2 and 4). It logged the target's top-2 logits at every position, for both the plain step and the verify.
- **Every split is at a bf16 near-tie.** At all 13 splits, the plain step's top-1 minus top-2 gap is 0 to 0.0625 logits. That's an exact tie or one bf16 step at that logit size. The verify's logits for the same tokens differ by about one step, which is enough to flip the argmax. Before the split, the plain and verify top-1 logits differ by a median of 0-0.05.
- **Near-ties are common, and most don't flip.** Each 128-token decode has 2-11 positions with a gap ≤ 0.0625.
- **The positions are fixed, but whether they flip is not reproducible.**
  - With the full draft, 5 of the 7 prompts split again at exactly their J4 positions (12, 16, 30, 31, 60). math-00 and fiction-01 did not split this time. The mean match is 0.48 for the full draft and 0.46 for the oracle.
  - On Sherlock it's the reverse of J5. In J5 the oracle matched and the graph draft split at token 92. In J9 the full draft matched 1.000 and the oracle split at 92 (0.719), with a 0.0625 gap and the top-2 swapped. Token 92 is also where the APE stack splits from the original model.
- **So the divergences are bf16 near-ties.** They come from the k-row verify computing slightly different logits than the 1-row step, not from the acceptance logic. Where a tie can flip is set by the prompt. Whether it flips in a given run is not. We don't know why that changes between jobs. Two possible reasons, neither tested: which row of the verify block the position falls in, and the top-k hook J9 adds to every target forward.
- **We do not claim the speculative output is identical to plain decode.** It matches up to bf16 near-ties.

## Experiment 6: batching
`spec_batch_sim.py` (CPU only, run with `PYTHONPATH=..`) writes `results/spec_batch_sim.json` and `figs/d6_batching.png`.

**What is simulated and what is measured.** Nothing here ran on a GPU. The simulation replays the J2 teacher-forced match vectors (which guesses the 1B draft gets right on each of the 120 prompts) and prices every round with the J3 step costs for the same batch size and context. The only measured speedups are J5's lockstep batch runs (graph draft, Sherlock text), used to check the simulation.

- **Policies.** *Lockstep* is our `speculative_decode`: every row moves by the shortest accepted prefix. *Per-row* is what vLLM-style servers do: the round still costs γ batched draft steps + one batched verify, but each row keeps its own accepted guesses + 1. *Plain* is batched decode, B tokens per target step.
- **Catch-up step.** Same as our code: one more draft step when a row took all γ guesses. In a batch it runs once for the whole batch if any row needs it.
- **Groups.** 300 random seeds per setting. *Same-domain* draws one domain, *mixed* draws from all 120 prompts. Lockstep runs one batch of B prompts. Per-row refills a finished slot with the next prompt (continuous batching) and measures while all slots are busy. "Static per-row" is per-row without refills, so the batch waits for its slowest row.
- **Costs.** J3 medians at batch B, verify with k = γ+1, the graph or full draft. Context = mean prompt length + 64, interpolated between J3's 512/2048/4096 (most prompts fall at 512).
- **Numbers.** Speedup = spec tokens/s ÷ plain tokens/s at the same B. Tables show the mean over seeds, with p10-p90 in brackets. "Best γ" is the γ in 1-4 with the highest mean at that B, so it is the adaptive-γ policy.

**Check against the measured lockstep runs (J5).** J2 has no exact Sherlock 512-token chunks. The closest match is its fiction domain: 15 windows of 300 words from the same story. So the check uses lockstep on random fiction groups, graph draft, ctx 512, γ 1-3.

| B | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| measured, best γ (J5) | 1.19x | 0.96x | 0.83x | 0.80x |
| simulated, same γ | 1.33x | 1.07x | 0.92x | 0.81x |

- Over all 12 (B, γ) points the simulation is 11.7% too high on average (worst +27%, at B 2, γ 3). It always errs high.
- **The costs are not the cause.** Pricing J5's own accepted counts with J3 costs gives 1.6% mean error.
- **The cause is the fiction prompts.** They accept more than the Sherlock chunks, at 1.65-2.42 tokens per round vs 1.59-2.12 at b1. The gap closes at B 8, where lockstep acceptance is near zero for both.
- On the full 120 prompts, the random-group lockstep tokens per round are within 0-8.5% of J2's own fixed-group lockstep table.

**Results (mixed groups, best γ).**

| B | | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| graph | lockstep | 1.63x (γ4) | 1.27x (γ2) | 1.03x (γ1) | 0.88x (γ1) |
| | per-row | 1.57x (γ4) | 1.55x (γ4) | 1.47x (γ3) | 1.40x (γ3) |
| | static per-row | 1.63x | 1.41x | 1.28x | 1.12x |
| full | lockstep | 1.70x (γ4) | 1.33x (γ3) | 1.06x (γ1) | 0.91x (γ1) |
| | per-row | 1.64x (γ4) | 1.63x (γ4) | 1.55x (γ3) | 1.48x (γ4) |
| | static per-row | 1.70x | 1.48x | 1.34x | 1.12x |

- **Per-row keeps most of the gain.** From B 1 to 8 it only loses what the costs add. Tokens per round don't change with B, and the graph draft's c goes from 0.23 to 0.23-0.25. In the same range lockstep falls below 1. The B 1 gap between per-row and lockstep is not a policy difference: per-row pools several prompts per seed, while lockstep averages per-prompt ratios.
- **Without refills, per-row loses a lot at B 8 (1.40x → 1.12x).** The batch waits for its slowest row, so continuous batching matters as much as per-row acceptance.
- **Best γ.**
  - Per-row: 3-4 at every B. γ = 3 and 4 are within 0.02x of each other at B 4-8.
  - Lockstep: the best γ drops to 1 by B 4.
- **Same-domain groups.** Similar means (graph per-row 1.62/1.58/1.49/1.43) but a wider spread, because whole groups can be code or fiction.
- **Per-row latency (graph, B 8, mixed).** 21.0 ms per token per sequence (p90 25.4), vs 29.5 ms for plain decode and 33.4 ms for lockstep.
- **Typical prompts hold up a bit longer under lockstep than Sherlock (est.).** Lockstep on the 120 prompts gives about 1.3x at batch 2 and ~1.0x at batch 4. The Sherlock text has a low α (≈0.6), so it already loses at batch 2.

**Where per-row stops paying.**
- **Measured range.** For both levels, per-row is still at 1.40x (graph) / 1.48x (full) at B 8, the largest J3 batch. So within the measured range it never stops paying.
- **Extrapolation (est., not measured).** Costs past B 8 come from a linear fit to J3 at ctx 512: target = a + c·B, verify = a + b·B·k + c·B, draft = a + b·B. The fit is within 3.2% at the measured points. Per-row with the best γ then gives:

| B (extrapolated) | 16 | 32 | 64 |
|---|---|---|---|
| graph | 1.35x | 1.27x | 1.19x |
| full | 1.44x | 1.36x | 1.29x |

- It doesn't reach 1.0x by B 64. Around there, the 7B + 1B caches at ctx 512 would fill the A40's 48 GB (est.).
- In this linear model the per-row KV read dominates at large B, and the verify reads each row's KV once for γ+1 tokens. So the speedup flattens towards about 1.16x (graph) / 1.25x (full) instead of crossing 1.
- An A40 compute floor (149.7 TFLOPS bf16) stays below the fitted costs up to B 128, so the fit is not obviously too cheap. But no point past B·k = 64 tokens was measured, so a compute-bound verify could end the gain sooner than this suggests.

**Caveats.**
- Acceptance is teacher forced and greedy, so per-row rows follow their own plain-decode text. In the validation, the fiction stand-in gives 4-28% more tokens per round than the Sherlock runs at B ≤ 4.
- Prefill and scheduling are left out, and so are the costs of ragged per-row positions. Our Verifier and DraftDecoder share one position per batch, so per-row would need per-row positions and masks. J3 times only uniform rows.
- Mixed contexts are priced at the mean context.
- J3 only goes to B 8. Everything past it is an extrapolation.

## Limitations
- **One pair, mostly one GPU.** OLMo 3 7B with OLMo 2 1B-family drafts, bf16. Everything except Part 4 is on one A40. The cost floor and the bandwidth numbers are specific to that GPU and vocab size.
- **The A100 is one run (J16).** One A100-SXM4-40GB node, 8 prompts, γ 2/4, 1 repeat, timing and NVML energy only (no ncu/nsys), and no batching, long-prompt, adaptive or cut-draft runs. The 80GB A100 has more bandwidth, so its numbers would differ. A100 and interactive-queue time cost more per minute, which is why it is one short job.
- **Sample sizes.**
  - J4+J7 have 6 prompts per domain and 1 repeat per prompt.
  - J11, J14, J15, J16 and J17 end to end have 1 prompt per domain (8 total), so use them for direction and cost, not to rank domains. These 8 prompts split into a ~1.0x group and a 1.4-2.2x group for the distilled draft, so the median of 8 jumps when one prompt moves (J15 vs J17).
  - The lookup comparison has 2 prompts per domain.
- **Acceptance is mostly teacher forced.** Rounds start after a miss in real runs, which the teacher-forced α doesn't capture (the iid-equivalent α is lower).
- **Sampling is offline only.** There's no speculative-sampling loop, and the cost of sampling ops is not counted. T = 1.0 samples from base models were not checked for drift.
- **Adaptive γ was measured on only 8 prompts (J13).** The per-domain numbers come from the offline estimate.
- **Distillation is small and untuned.** 122k tokens, one learning rate, one seed, 400 (J15) and 1600 (J17) steps. α plateaus at 0.53 on this data; more or different data was not tried. The self drafts had no early-exit training and keep their own K/V cache.
- **Job logs print an upper median.** `spec_deep.py` and `spec_distill.py` print the 5th of 8 values as "median speedup", and `spec_bench.py` prints total plain time / total spec time. The tables here use the real median from the json files.
- **Some numbers are estimates.**
  - Bytes per step assume every weight is read once; the merged-weight double count is corrected in the analysis.
  - Batching past lockstep is simulated only (Experiment 6), and all of B > 8 is extrapolated.
- **Profiling.**
  - ncu ran without CUDA graphs, so the graph level's per-kernel numbers are the fused ones.
  - nsys inflates eager and fused step times (J8), so step times come from J3.
  - J9 adds a top-k hook to every target forward, so its timings are not comparable to the other runs.
- **Prompt data.** Some fiction prompts overlap a bit. The batch and oracle runs use the Sherlock text, not the 120 prompts.
- **Output match.** The speculative output is not always identical to plain decode (see Output match).
