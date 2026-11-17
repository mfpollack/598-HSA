# HSA characterization results (for midpoint 2)

All runs on one A40 on Delta. "est." means calculated, not measured. Raw data is in `results/`.

## 1. Speculative decoding: how often would a draft be right? (job 23916834)
Target: OLMo 3 7B. Drafts:
- the 1B OLMo 2 model, which has the same tokenizer;
- "n-gram", which copies the next tokens from earlier in the text.

Measured with greedy decoding, so the target's output would not change.

| prompts | draft accept rate α | tokens per target pass at γ=3 (1B draft) | n-gram tokens per pass |
|---|---|---|---|
| 512-token Sherlock prompt | 0.59 | 2.12 | 1.11 |
| 4 short prompts | 0.65 | 2.28 | 1.17 |
| last 2048 tokens of the textbook chapter | 0.65 | 2.59 | 1.06 |

- **Checking several drafted tokens costs almost the same as producing one.** One target forward pass takes 38.5 ms for 1 token and 40.5 ms for 9 tokens (eager). This is the memory-bound decode from the APE work: the weights get read once either way.
- **With an eager draft, speculation barely helps.** The 1B draft takes **19.1 ms/token** (measured), half the 7B's time even though it's 7× smaller. Small models are launch-bound in exactly the way our 7B was before the APE optimizations, so the best speedup was 1.05–1.16x.
- **With a fast draft it should pay off (est.).** If the draft got the same treatment (CUDA graph, ~4–6 ms per token from its ~2.6 GB of weights), then with our optimized target (25.8 ms/token) a round of γ=3 would cost about 3×5 + 27 ≈ 42 ms for 2.1–2.6 tokens. That's **about 1.3–1.6x faster decode at batch 1.**
- **Takeaway:** the launch-overhead problem we fixed for the 7B decides whether speculative decoding helps at all. Graphing the draft failed with HF's StaticCache. Porting our GraphDecoder to the draft is the next step.
- **n-gram drafting doesn't work on this text:** its acceptance rate is 0.03–0.29. That's expected for prose with few repeated phrases.

## 2. Energy per token (NVML energy counter; jobs 23916834 and 23929429)
| config | baseline | fused+static+graph | final APE stack |
|---|---|---|---|
| prefill b1 2048, J/token | 0.057 | 0.041 | 0.040 (-30%) |
| decode b1 512, J/token | 7.60 | 6.87 | 6.98 (-8%) |
| decode b8 512, J/token | 1.54 | 1.21 | 1.12 (-27%) |
| decode b1 average power | 196 W | 244 W | 267 W |
| prefill average power | 301 W | 299 W | 301 W (power cap) |

- **Energy drops less than time in decode, because power goes up.** At batch 1 the final stack is 1.47x faster but only uses 8% less energy per token. The GPU no longer sits idle waiting for the CPU, so it draws more power the whole time.
- **Batch 8 and prefill save much more energy:** −27% and −30%.
- **Prefill runs at the 300 W power cap** (`SwPowerCap` throttling). Long-prefill timings are therefore power-limited, which also explains why prefill-8192 times drifted by about 0.3% between runs.
- Idle power is about 77 W.

## 3. Xtrace (the professor's suggestion)
It installs (Python 3.12 env), and we fixed two packaging problems: a missing numpy dependency, and a bundled driver library that doesn't match Delta's driver. It's then blocked: it hardcodes a `/var/gwatch` folder that needs root.

## 4. Other candidates from the paper triage
- **FlashInfer-style split-KV decode attention:** partly done in APE via the cuDNN backend (O10, −5.4% at 8192 context).
- **Megakernel (Mirage MPK):** gaps between kernels are now only ~1% of decode, so its upper bound is mostly the per-kernel tails (est. −15% at batch 1).
- **Chunked prefill (Sarathi-Serve):** needs mixed prefill/decode batches; a possible next characterization.
