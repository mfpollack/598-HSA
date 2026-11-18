import itertools
import json
import time

import pytest
import torch

from olmo_bench import chunked
from olmo_bench.chunked import ChunkedDecoder, ChunkKV
from olmo_bench.fast_decode import GraphDecoder, StaticKV
from olmo_bench.workload import make_input_ids

# the tiny model has sliding_window 16, so 45-token prompts wrap the ring twice
CASES = [(1, 45, c) for c in (1, 5, 16, 17, 40, 64)] + [(3, 45, 7), (3, 45, 20), (2, 10, 3), (2, 16, 16)]
FLAGS = [dict(additive_mask=True), dict(cached_slots=True), dict(additive_mask=True, cached_slots=True)]


@pytest.fixture
def hybrid_attn(tiny):
    chunked.enable(tiny[0])
    yield
    chunked.disable(tiny[0])


def last_logits(model, fn):
    logits = []
    hook = model.lm_head.register_forward_hook(lambda m, i, o: logits.append(o[:, -1].clone()))
    try:
        token = fn()
    finally:
        hook.remove()
    return token, logits[-1]


def generate(dec, first, n):
    tokens = [first]
    for _ in range(n - 1):
        tokens.append(dec.step(tokens[-1]))
    return torch.cat(tokens, 1)


@pytest.mark.parametrize("batch,prompt_len,chunk", CASES)
def test_chunked_matches_monolithic(tiny, batch, prompt_len, chunk):
    model, tok = tiny
    ids = make_input_ids(tok, batch, prompt_len, "cpu")
    ref = GraphDecoder(model, batch, prompt_len + 20, use_graph=False)
    ref_first, ref_logits = last_logits(model, lambda: ref.prefill(ids))
    dec = ChunkedDecoder(model, batch, prompt_len + 20, use_graph=False)
    first, logits = last_logits(model, lambda: dec.chunked_prefill(ids, chunk))
    torch.testing.assert_close(logits, ref_logits, rtol=1e-5, atol=1e-5)
    assert torch.equal(first, ref_first)
    assert dec.length == ref.length and dec.sliding_full == ref.sliding_full
    assert torch.equal(dec.kv.pos, ref.kv.pos)
    # decoding on from the chunk-built cache gives the same tokens
    assert torch.equal(generate(dec, first, 20), generate(ref, ref_first, 20))


@pytest.mark.parametrize("flags", FLAGS, ids=lambda f: "+".join(f))
def test_chunked_with_decode_flags(tiny, flags):
    model, tok = tiny
    ids = make_input_ids(tok, 2, 45, "cpu")
    ref = GraphDecoder(model, 2, 70, use_graph=False)
    expected = generate(ref, ref.prefill(ids), 20)
    dec = ChunkedDecoder(model, 2, 70, use_graph=False, **flags)
    assert torch.equal(generate(dec, dec.chunked_prefill(ids, 9), 20), expected)
    # reusing the decoder for another prompt starts fresh
    other = make_input_ids(tok, 2, 70, "cpu")[:, 30:60]
    dec.chunked_prefill(other, 4)
    assert torch.equal(generate(dec, dec.chunked_prefill(ids, 9), 20), expected)


def test_ring_mask_sees_exactly_the_window(tiny):
    model, _ = tiny
    kv = StaticKV(model.config, 1, 64, "cpu", torch.float32)
    window = model.config.sliding_window
    for start, n in [(0, 5), (12, 9), (20, 5), (30, 20)]:
        masks = ChunkKV(kv, start, n).masks(window, torch.float32)
        seen = (masks["sliding_attention"][0, 0] == 0).sum(-1)
        assert seen.tolist() == [min(p + 1, window) for p in range(start, start + n)]
        seen = (masks["full_attention"][0, 0] == 0).sum(-1)
        assert seen.tolist() == [p + 1 for p in range(start, start + n)]


def run_mode(model, tok, mode, chunk, steps=12, clock=time.perf_counter):
    dec = GraphDecoder(model, 3, 40, use_graph=False)
    dec.step(dec.prefill(make_input_ids(tok, 3, 10, "cpu")))
    new = ChunkedDecoder(model, 1, 60, use_graph=False)
    prompt = make_input_ids(tok, 1, 45, "cpu")
    events = chunked.plan(45, chunk or 45, steps, mode)
    return chunked.run_plan(events, new, dec, prompt, chunk, clock), new


@pytest.mark.parametrize("mode,chunk", [("interleave", 7), ("hybrid", 7), ("hybrid", 4), ("hybrid", 20)])
def test_modes_give_the_same_tokens(tiny, hybrid_attn, mode, chunk):
    # decoders run from context 11 to 23, past the window, during the hybrid chunks
    model, tok = tiny
    ref, ref_new = run_mode(model, tok, "mono", None)
    out, new = run_mode(model, tok, mode, chunk)
    assert torch.equal(out["first"], ref["first"])
    assert torch.equal(out["tokens"], ref["tokens"])
    assert torch.equal(generate(new, out["first"], 10), generate(ref_new, ref["first"], 10))


def test_hybrid_needs_enable(tiny):
    model, tok = tiny
    with pytest.raises(AssertionError):
        run_mode(model, tok, "hybrid", 7)


def test_plan():
    assert chunked.plan(10, 10, 3, "mono") == ["prefill", "step", "step", "step"]
    assert chunked.plan(10, 4, 4, "interleave") == ["chunk", "step"] * 3 + ["step"]
    assert chunked.plan(10, 5, 3, "hybrid") == ["hybrid", "hybrid", "step"]
    with pytest.raises(AssertionError):
        chunked.plan(10, 2, 4, "hybrid")


@pytest.mark.parametrize("mode,chunk,ttft,gaps", [
    ("mono", None, 1, [2] + [1] * 11),
    ("interleave", 7, 13, [2] * 7 + [1] * 5),  # 45 tokens = 7 chunks, the 7th chunk is event 13
    ("hybrid", 7, 7, [1] * 12),
])
def test_run_plan_bookkeeping(tiny, hybrid_attn, mode, chunk, ttft, gaps):
    # fake clock: every event takes one tick
    model, tok = tiny
    out, _ = run_mode(model, tok, mode, chunk, clock=itertools.count().__next__)
    assert out["ttft"] == ttft
    assert out["gaps"] == gaps
    assert out["total"] == sum(gaps)
    assert out["tokens"].shape == (3, 12)


def test_percentile():
    values = list(range(1, 101))
    assert chunked.percentile(values, 99) == 99
    assert chunked.percentile(values, 100) == 100
    assert chunked.percentile([5.0], 99) == 5.0
    assert chunked.percentile([3, 1, 2], 50) == 2


def test_bench_runs_on_cpu(tiny_dir, tmp_path, monkeypatch):
    from hsa import chunked_bench
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    try:
        chunked_bench.main(["--model-id", str(tiny_dir), "--device", "cpu", "--dtype", "float32", "--opt", "",
                            "--prompt-len", "45", "--chunks", "7,20", "--batch", "3", "--ctx", "10",
                            "--steps", "8", "--warmup", "0", "--repeats", "2", "--gemm-iters", "2",
                            "--out-dir", str(tmp_path)])
    finally:
        chunked.disable()
    out = json.loads((tmp_path / "chunked_local.json").read_text())
    assert [s["mode"] for s in out["scenarios"]] == ["mono", "interleave", "hybrid", "interleave", "hybrid"]
    assert all(s["same_first_token_as_mono"] and s["decoder_tokens_same_as_mono"] == 1.0 for s in out["scenarios"])
    assert len({r["first_token"] for r in out["prefill_only"]}) == 1
    assert [len(r["chunk_ms"]) for r in out["prefill_only"]] == [1, 7, 3]
    assert [p["chunk"] for p in out["piggyback"]] == [7, 20] and "28" in out["gemm_ms"]


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture
def cuda_tiny(tiny_dir):
    # fp32 on the GPU so chunked vs monolithic can use a tight tolerance
    from olmo_bench.model import load_model
    model, tok = load_model("cuda", torch.float32, str(tiny_dir), None)
    chunked.enable(model)
    yield model, tok
    chunked.disable(model)


@cuda
@pytest.mark.parametrize("chunk", [5, 16, 17, 64])
def test_gpu_chunked_matches_monolithic(cuda_tiny, chunk):
    model, tok = cuda_tiny
    ids = make_input_ids(tok, 2, 45, "cuda")
    ref = GraphDecoder(model, 2, 80, use_graph=False)
    ref_first, ref_logits = last_logits(model, lambda: ref.prefill(ids))
    dec = ChunkedDecoder(model, 2, 80)
    first, logits = last_logits(model, lambda: dec.chunked_prefill(ids, chunk))
    torch.testing.assert_close(logits, ref_logits, rtol=1e-4, atol=1e-4)
    assert torch.equal(first, ref_first)
    # graph-captured decode on top of the chunk-built cache
    dec.capture()
    assert torch.equal(generate(dec, first, 25), generate(ref, ref_first, 25))


@cuda
@pytest.mark.parametrize("chunk", [7, 20])
def test_gpu_hybrid_matches_interleave(cuda_tiny, chunk):
    model, tok = cuda_tiny
    outs = []
    for mode in ("interleave", "hybrid"):
        dec = GraphDecoder(model, 3, 40)
        dec.step(dec.prefill(make_input_ids(tok, 3, 10, "cuda")))
        new = ChunkedDecoder(model, 1, 60)
        events = chunked.plan(45, chunk, 12, mode)
        outs.append(chunked.run_plan(events, new, dec, make_input_ids(tok, 1, 45, "cuda"), chunk))
    assert torch.equal(outs[0]["first"], outs[1]["first"])
    assert torch.equal(outs[0]["tokens"], outs[1]["tokens"])
