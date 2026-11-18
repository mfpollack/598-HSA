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

## 3. Xtrace (the professor's suggestion): working on our Triton kernels, not on cuBLAS
It took four fixes to get from "won't start" to real traces (jobs 23924117-23927137, then 24086440, 24086524, 24086594; about 3 GPU-minutes in total):
1. **Missing dependency.** `numpy` isn't declared. Installed it.
2. **Driver mismatch (cuInit error 803).** The package bundles NVIDIA driver 580 libraries, and Delta runs 595. We pointed the bundled names at Delta's own driver libraries.
3. **Hardcoded `/var/gwatch` (needs root).** No setting moves it. `/var/gwatch` and `/tmp/gwatch` are the same length, so we swapped the text in a copy of the `.so` files (`/work/.../gwatch-patched`). The compiler had also split the name into the machine code as `/var/gwa` + `tch`, and we patched that piece too.
4. **No kernels seen.** gwatch catches kernel launches by being loaded first (`LD_PRELOAD`), which its own `gwatch profile` command does. Importing it from Python doesn't. Our job script now sets the same `LD_PRELOAD` (`xtrace.sbatch`).

The newer `gwatch` releases (0.0.31-0.0.35) have been removed from PyPI, and the official install page now says "available on request" (by email). So we used the old public `gwatch-cu128` 0.0.3.

**What it measured** (`xtrace_run.py`, analyzed with `xtrace_analyze.py`): our fused post-norm + residual Triton kernel, with scopes around load / math / store.
- **Decode (1 row, 1 CTA of 256 threads):** load 1.0 us, math (fp32 sum + rsqrt, block reduction) 1.25 us, store 1.9 us. The CTA spans 5.3 us traced vs 5.6 us untraced (with launch), so the probes barely change it. It runs on 1 of 84 SMs and is pure latency. Shaving it further needs fusing it into the neighboring GEMM (FlashNorm-style), not tuning the kernel.
- **Prefill (512 rows, 512 CTAs):** 336 CTAs start together (4 per SM x 84), then the other 176 run as a second, about half-empty wave. The traced kernel takes 522 us vs 26 us untraced, because every one of the 131k threads writes its own records. So the absolute times are inflated, but the wave structure isn't. This is the instrumentation-overhead problem the paper itself warns about for the IR-level (PTX) tier.

**What it couldn't do:** trace cuBLAS. Its A40 GEMM kernels ship as sm_80 (A100) code that also runs on sm_86, and gwatch refuses to parse them: `cubin_arch_version(80), current_arch_version(86)`. Those launches aren't even recorded, so the matrix multiplies (about 90% of our GPU time) can't be traced with this release on an A40.

**A100 follow-up (jobs 24125567, 24125715).** The A100 is sm_80, the same architecture cuBLAS's kernels are built for, so the arch check should pass.
- **First try:** `CUPTI_ERROR_HARDWARE_BUSY`. Delta's GPU monitoring holds the counters on A100 nodes. Requesting `--constraint="perf&nvperf"` pauses it, but makes the job node-exclusive.
- **Our Triton RMSNorm traced fine on the A100.**
  - **Decode row:** load 1.6 / math 1.9 / store 2.3 us, slower than the A40's 1.0 / 1.25 / 1.9. A latency-bound kernel follows the clock, and the A100's is lower.
  - **Prefill, 512 rows:** 432 CTAs run at once (4 x 108 SMs), then an 80-CTA tail wave.
  - **Tracing overhead:** about 8x, vs about 20x on the A40.
- **cuBLAS:** the arch check now passes, but gwatch aborts while parsing the cuBLAS binary (`cubin.cpp:184 Assertion map_kernel_def.size() == 1`). It expects one kernel per binary, and cuBLAS packs many. So closed-library GEMMs can't be traced with the public build on either GPU.

## 4. Other candidates from the paper triage
- **FlashInfer-style split-KV decode attention:** partly done in APE via the cuDNN backend (O10, −5.4% at 8192 context).
- **Megakernel (Mirage MPK):** gaps between kernels are now only ~1% of decode, so its upper bound is mostly the per-kernel tails (est. −15% at batch 1).
- **Chunked prefill (Sarathi-Serve):** needs mixed prefill/decode batches; a possible next characterization.

## 5. Speculative decoding, implemented (job 24086672)
The 1B OLMo 2 draft runs in our own CUDA-graph decoder, and the 7B target verifies γ+1 tokens in one graphed forward. On a miss, the position is rolled back. Sliding layers get window + γ slots, so a rejected guess never overwrites K/V the window still needs. Batch 1, 512-token prompt, 128 new tokens, on top of the full APE stack:

| γ | ms/token | speedup vs APE (25.77 ms) | tokens per target pass | J/token |
|---|---|---|---|---|
| 1 | 24.33 | 1.06x | 1.59 | |
| **2** | **23.49** | **1.10x** | 1.87 | **5.45 (vs 6.76, -19%)** |
| 3 | 23.82 | 1.08x | 2.12 | |
| 4 | 26.02 | 0.99x | 2.19 | |
| 5 | 28.86 | 0.89x | 2.23 | |

- **Draft step:** 18.8 ms eager, 7.3 ms graphed (2.6x). Without graphing the draft, speculation would be a slowdown at every γ.
- **Output:** every γ produced exactly the same 128 tokens as plain greedy decode on the 7B.
- **Why only 1.10x and not the 1.3-1.6x we estimated:**
  - the graphed draft is 7.3 ms, not ~5;
  - each verify pass costs 26.9 ms, 4% more than one decode step, because its new GEMM shapes aren't in the TunableOp csv;
  - on this prompt, the acceptance rate falls off quickly past the first guess.
- **Next:** fused kernels or a smaller draft, tuning the verify shapes, and adaptive γ.

## 6. Chunked prefill with piggybacked decode (Sarathi-style; jobs 24086763, 24086835)
Scenario: 8 requests are decoding (512 context) when an 8192-token prompt arrives.
- **Mono:** prefill it all at once.
- **Interleave:** prefill one chunk, then one decode step, alternating.
- **Hybrid:** one forward containing the chunk plus the 8 decode tokens. GEMMs, norms and the MLP are shared; only attention is split.

| mode | chunk | new prompt TTFT | worst decoder stall | throughput |
|---|---|---|---|---|
| mono | - | 1282 ms | **1320 ms** | 3454 tok/s |
| interleave | 512 | 2159 ms | 156 ms | 2938 tok/s |
| hybrid | 512 | 2008 ms | 145 ms | 3133 tok/s |
| **hybrid, tile-aligned** | **504 (+8 = 512 rows)** | **1900 ms** | **133 ms** | **3300 tok/s** |
| hybrid, tile-aligned | 1016 | 1697 ms | 236 ms | 3259 tok/s |

- **Hybrid beats interleave** at every chunk size on worst stall and throughput, and on TTFT except at C=2048 (1658 vs 1643 ms).
- **GEMM tile sawtooth.** Adding one row to a 256-row GEMM costs +22% (44.7 → 54.7 ms per forward), because cuBLAS tiles M in blocks. So piggybacking 8 decode rows onto a 512-row chunk cost 18.9 ms, but onto a 504-row chunk only 9.2 ms. A separate decode step costs 29.5 ms.
  - Choosing chunk = tile - decoders makes the decode tokens almost free.
  - With that, throughput gets within 4.5% of mono while the worst stall drops 10x (1320 → 133 ms).
- **Chunking still costs TTFT** (1280 → 1743 ms for 504-token chunks alone). Every chunk that wraps the sliding ring copies the whole 4096-slot ring, the chunk masks force the slower mem-efficient attention kernel, and the new shapes are untuned. Sliding buffers of window + C slots would remove the copy (needs a `fast_decode.py` change).
- **Output:** every mode gave the same first token as mono.

