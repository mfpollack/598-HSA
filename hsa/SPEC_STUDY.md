# What makes a good draft model? (speculative decoding study)

Tables come from `python spec_analyze.py`, which also writes the figures to `figs/`. Job ids: J2 = 24795768, J3 = 24795769, J4 = 24803176, J5 = 24803177, J6 = 24803178. "est." means calculated, not measured.

## Setup
- **Target:** OLMo 3 7B base with the full APE stack. **Draft:** OLMo 2 1B base (same tokenizer). Both run on one A40, in bf16.
- **Decoding:** greedy, 128 new tokens. "Speedup" is plain APE decode ms/token divided by speculative ms/token on the same prompt.
- **Draft levels:** the same 1B model at 4 efficiency levels.

| level | what it adds |
|---|---|
| eager | HF forward with a static cache |
| fused | our Triton kernels |
| graph | fused + static cache + CUDA graph |
| full | graph + mask, slots, qkv, gateup, tunable, cudnn |

- **Prompts:** 120 prompts in 8 domains (15 each) for acceptance (J2), and 24 of them (3 per domain) for the end-to-end runs (J4).
- **c** is the draft step time divided by the target step time. **α** is how often a guess is right.

## Headline result
The draft model and its guesses stay the same at every level. Tokens per round are 1.75 / 2.32 / 2.72 / 3.04 at γ = 1-4 for all four levels (J4). Only the draft's speed changes, and that alone takes speculation from a 20% slowdown to a 1.66x speedup.

| level | draft step (J3) | c | best median speedup (J4) | p25-p75 |
|---|---|---|---|---|
| eager | 18.5 ms | 0.72 | 0.80x (γ=2) | 0.76-0.84 |
| fused | 11.9 ms | 0.46 | 1.05x (γ=2) | 0.99-1.09 |
| graph | 5.8 ms | 0.23 | 1.55x (γ=4) | 1.36-1.68 |
| full | 5.3 ms | 0.21 | 1.66x (γ=4) | 1.43-1.78 |
| 7B target step | 25.7 ms | 1 | | |

Speedup varies about as much with c as with α:
- **Changing c (fixed α):** at a fixed α ≈ 0.75, going from c = 0.72 to c = 0.21 moves the median speedup from 0.80x to 1.66x.
- **Changing α (fixed c):** at the full draft's c = 0.21, going across domains from α = 0.67 (fiction) to α = 0.91 (code) moves it from 1.10x to 2.01x.

So for this pair the draft's engineering matters as much as its accuracy. A smaller model is not automatically a cheap draft: run eagerly, the 1B model costs 72% of a 7B step.

## Findings by experiment

**1. Draft ladder (J3, J4).** The fused kernels cut the draft step by 36%, and the CUDA graph cuts it by another 51%. These two steps make almost all of the difference. The rest of the full stack adds only 9% more (5.8 → 5.3 ms), and the speedup goes from 1.55x to 1.66x. Speedup grows with γ up to γ = 3-4 for graph/full. For eager and fused it peaks at γ = 2, because each extra guess costs too much.

**2. Why each level costs what it does (J6, ncu + nsys; J3 power).**

| | eager | fused | graph | full | 7B step |
|---|---|---|---|---|---|
| host kernel launches per draft step (nsys) | 1049 | 338 | 1 graph replay | 1 graph replay | |
| kernels per decoder layer (ncu) | 63 | 19 | 19 | 12 | 12 |
| GPU busy, % of step | 42% | 50% | ~100% (est.) | ~100% (est.) | |
| DRAM % of peak (ncu, time weighted) | 53 | 74 | 74 | 82 | 91 |
| average power (J3) | 139 W | 161 W | 241 W | 261 W | 299 W (power cap) |

- **Eager and fused are launch-bound.** The GPU sits idle for more than half of each step while the CPU launches small kernels. That's the same problem the APE work fixed for the 7B.
- **Graph and full keep the GPU busy, and then the draft is limited by memory bandwidth.** Full gets closer to the 7B's DRAM use (82% vs 91%) with fewer, merged kernels.
- **Even the best draft is only 4.8x cheaper than the 7B step.** Its kernels use the memory bandwidth less well, and the lm_head (100k vocab) is a bigger share of a small model.
- **Host overhead in the spec loop is tiny.** After the one sync per round, the host takes 0.006 ms to queue the next work (J4 `host_idle_ms_per_round`).
- The GPU busy % for graph/full is estimated, because nsys doesn't trace kernels inside a graph replay (see Limitations).

**3. Acceptance across domains (J2, 120 prompts, teacher forced).** α is 0.80 overall:

| code | translation | summarization | math | conversation | rag | qa | fiction |
|---|---|---|---|---|---|---|---|
| 0.91 | 0.85 | 0.84 | 0.83 | 0.81 | 0.74 | 0.73 | 0.67 |

- **A guess right after a correction is harder.** The first guess of a round is right only 72% of the time, and later guesses 77%, 78%, 83%... This happens because each round starts right after the draft was wrong. So using α = 0.80 with the usual "independent guesses" formula overestimates tokens per round. The figures use an "iid-equivalent" α (about 0.75 for the J4 prompts) fitted to the measured tokens per round.
- **The n-gram draft does much worse.** It gets 1.32 tokens per round at γ = 3, vs 2.83 for the 1B.

**4. End-to-end runs and the cost model (J4).** By domain (full draft, γ = 4, median of 3 prompts):

| code | summarization | math | translation | rag | qa | conversation | fiction |
|---|---|---|---|---|---|---|---|
| 2.01x | 1.77x | 1.71x | 1.69x | 1.65x | 1.52x | 1.38x | 1.10x |

The cost model is: round = γ draft steps + one verify (+ one "catch-up" draft step when all γ guesses are right). With the measured costs, it predicts ms/token with a mean error of 1.6% over all 384 runs:
- graph/full are within 1% at every γ;
- for eager/fused the model is 2-4% too fast;
- without the catch-up step, the error is 11.4% (up to 25% for eager at γ = 1).

So the catch-up step is a real cost: 11.6% of decode time for the full draft at γ = 1. It could be folded into the next round's first draft step. The model (est.) says this would help slow drafts the most: fused at α = 0.75 would go from 1.07x to 1.20x.

**5. The extremes (J5).**
- **Prompt lookup (c ≈ 0, 16 prompts).** The median is 1.06x / 1.10x / 1.12x at γ = 1/2/4, but it ranges from 0.97x to 3.0x by prompt.
  - It's strong when the answer copies the prompt (median of 2 prompts per domain): summarization 2.05x, which beats the 1B draft's 1.77x, code 1.82x, rag 1.61x.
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

**6. Energy (J4 NVML, decode only; J3 per-phase power).** Plain decode uses 7.17 J/token.

| | full γ=4 | graph γ=4 | fused γ=2 | eager γ=2 |
|---|---|---|---|---|
| J/token | 4.70 | 4.86 | 5.53 | 6.12 |
| vs plain | -34% | -31% | -21% | -15% |

- **Surprising: the eager draft saves 15% energy even though it's 20% slower.** The draft phase draws only 139-261 W, compared with 275 W for verify and 299 W for a target step. A verify of 2-5 tokens costs about one target step of energy (7.25 vs 7.68 J).
- An estimate from J3's per-phase energies comes out 3-12% below the J4 measurement. It doesn't count the time between phases.

**7. Where the gain disappears (J5, J3).**

*Lockstep batching (graph draft, 512-token Sherlock chunks).*

| batch | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| best speedup | 1.19x | 0.96x | 0.83x | 0.80x |

- **The cause is acceptance, not cost.** All rows must accept, so at γ = 1 the batch acceptance drops from 0.60 to 0.26 / 0.09 / 0.06, while each row alone stays at 0.56-0.70.
- **The costs barely move with batch.** The graph draft's c stays 0.23-0.25 at ctx 512. Verify of 4 rows costs 1.02-1.09 target steps (J3).
- **Typical prompts would hold up a bit longer (est.).** J2's lockstep simulation on the 120 prompts (α 0.80), priced with these costs, gives about 1.3x at batch 2, ~1.0x at batch 4, and a loss at batch 8. The Sherlock text has a low α (≈0.6), so it already loses at batch 2.

*4096-token prompt (b1).* Graph gets 1.28x and full 1.50x (γ = 3).
- **The two drafts diverge at long context.** The graph draft's step grows from 5.8 to 8.8 ms (c 0.23 → 0.31). The full draft (cuDNN attention) only grows from 5.3 to 6.1 ms (c stays 0.21).
- **Verify gets relatively more expensive.** At 4096, verify costs 1.14 target steps at batch 1, vs 1.03 at 512. The verify path uses the default SDPA backend instead of cuDNN, so this is probably fixable.

## What it means for practitioners
These numbers come from the cost model checked above, with verify ≈ 1.03 target steps, batch 1, and the best γ ≤ 7.

| draft cost c | α needed to break even | α needed for 1.5x | best γ at α = 0.75 |
|---|---|---|---|
| 0.1 | 0.14 | 0.55 | 5 |
| 0.2 | 0.28 | 0.70 | 4 |
| 0.3 | 0.46 | 0.83 | 3 |
| 0.45 | 0.68 | 0.95 | 3 |
| 0.6 | 0.85 | >0.99 | 2 |

- Measure c on your GPU before picking a draft by parameter count. Our 1B draft was at c = 0.72 out of the box.
- Fix launch overhead first: CUDA graphs (or a compiled draft) were worth more than anything else here.
- For a draft at c ≈ 0.2 with α ≈ 0.75, use γ = 3-4. Slow drafts want γ = 2.
- Check c at your real context length. A draft with poor attention kernels gets relatively more expensive at long context.
- Prompt lookup is nearly free and worth trying on copy-heavy tasks like summarization, RAG and code edits.
- With lockstep batching, the gain is gone by batch 2-4.
- Expect energy savings even when there's no speedup.

## Limitations
- **Batching:** only lockstep batching (every row advances by the shortest accepted prefix). Real servers use per-request batching, which wouldn't lose acceptance this way.
- **Decoding and hardware:** greedy decoding only, one A40, base models only (no chat/instruct models), one draft/target pair.
- **Sample size:** J4 has 3 prompts per domain, so the per-domain speedups are rough. J4 used 1 repeat per prompt.
- **Prompt data:** some fiction prompts overlap a bit. The batch and oracle runs use the Sherlock text, not the 120 prompts.
- **Profiling gaps:**
  - ncu ran without CUDA graphs, so the graph level's kernels are the fused ones.
  - nsys doesn't show kernels inside graph replays, so the GPU busy % for graph/full is an estimate.
  - nsys didn't record verify ranges, so the per-round GPU gap after verify was not measured (`spec_nsys_rounds.csv` has 0 rounds).
- **Output match:** the speculative output is not always identical to plain decode (next section).

## Output match (`tokens_match`)
**What it measures.** `tokens_match` is the fraction of the 128 positions where the speculative token equals the plain-decode token at the same position (averaged over rows for batches). It is not a yes/no flag. Once the two outputs split, the text shifts and most later positions differ, so one early split gives a low score. `first_divergence` is the first position that differs.

**What we see (J4).**
- 17 of 24 prompts are identical to plain decode at every level and γ.
- 7 split, at tokens 12, 16, 30, 31, 60, 60 and 118. That gives the 0.82 average.
- For each prompt, the split point is the same for all 4 levels and all 4 γ, even though the levels' guesses differ in 45 of 96 prompt × γ cases.

**What doesn't fit a simple near-tie explanation.** The most likely cause is bf16 rounding at near-ties: the target's multi-token verify computes slightly different numbers than the 1-token step, which can flip a close argmax. Supporting this, the APE stack itself splits from the original model at token 92 of the 512-token Sherlock decode, and the graph draft here splits at token 92 too (J5 batch, b1). But two things don't fit that story:
- The oracle draft on the same Sherlock prompt matched plain decode exactly at all 24 (α, γ) settings (J5).
- Prompt lookup split at a different place than the 1B draft on 4 of the 16 shared prompts.

We did not save logit margins, so we can't prove these are near-ties. **We do not claim the speculative output is identical to plain decode.**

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
