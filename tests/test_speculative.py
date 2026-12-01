import pytest
import torch
from transformers import Olmo2Config, Olmo2ForCausalLM

from olmo_bench.benchmark import parse_opts
from olmo_bench.fast_decode import GraphDecoder
from olmo_bench.speculative import (DRAFT_LEVELS, DraftDecoder, Verifier, apply_draft_opts, draft_args,
                                    speculative_decode, speculative_generate)
from olmo_bench.workload import greedy_generate, make_input_ids

# the tiny target has sliding_window 16, so with gamma g its rings have 16 + g slots and
# prompts of 40 plus 30 new tokens wrap them several times
NEW = 30
FLAGS = [{}, dict(additive_mask=True, cached_slots=True)]


def tiny_draft(vocab, pad=0, seed=1):
    torch.manual_seed(seed)
    cfg = Olmo2Config(vocab_size=vocab + pad, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=4096,
                      pad_token_id=None, eos_token_id=1)
    return Olmo2ForCausalLM(cfg).eval()


class ScriptedDraft:
    # proposes the target's real greedy tokens, except a wrong one at each position in `wrong`
    def __init__(self, ref, vocab, wrong=()):
        self.ref, self.vocab, self.wrong = ref, vocab, set(wrong)

    def prefill(self, input_ids):
        self.length = input_ids.shape[1]

    def step(self, token):
        self.length += 1
        t = self.ref[self.length]
        if self.length in self.wrong:
            t = (t + 1) % self.vocab
        return torch.tensor([[t]])

    def rewind(self, length):
        self.length = length


class BatchScripted:
    # ScriptedDraft for a lockstep batch: row r is wrong at the positions in wrong[r]
    def __init__(self, refs, vocab, wrong):
        self.rows = [ScriptedDraft(ref, vocab, w) for ref, w in zip(refs, wrong)]

    def prefill(self, input_ids):
        self.length = input_ids.shape[1]
        for r in self.rows:
            r.prefill(input_ids)

    def step(self, token):
        self.length += 1
        return torch.cat([r.step(None) for r in self.rows])

    def rewind(self, length):
        self.length = length
        for r in self.rows:
            r.rewind(length)


def reference(model, ids, new):
    return GraphDecoder(model, ids.shape[0], ids.shape[1] + new, use_graph=False).greedy_generate(ids, new)


@pytest.mark.parametrize("prompt_len", [5, 16, 40])
def test_draft_decoder_matches_eager(tiny, prompt_len):
    _, tok = tiny
    draft = tiny_draft(len(tok))
    ids = make_input_ids(tok, 2, prompt_len, "cpu")
    ours = DraftDecoder(draft, 2, prompt_len + NEW, len(tok), use_graph=False).greedy_generate(ids, NEW)
    assert torch.equal(ours, greedy_generate(draft, ids, NEW))


def test_draft_decoder_slices_padded_vocab(tiny):
    _, tok = tiny
    draft = tiny_draft(len(tok), pad=40)
    with torch.no_grad():
        draft.lm_head.weight[len(tok):] = 0
        draft.lm_head.weight[-1] = 100  # padding row would win every argmax
    dec = DraftDecoder(draft, 1, 64, len(tok), use_graph=False)
    token = dec.prefill(make_input_ids(tok, 1, 10, "cpu"))
    for _ in range(5):
        token = dec.step(token)
        assert token.item() < len(tok)


@pytest.mark.parametrize("flags", FLAGS, ids=["none", "mask+slots"])
@pytest.mark.parametrize("gamma", [1, 2, 3, 5])
@pytest.mark.parametrize("prompt_len", [5, 40])
@pytest.mark.parametrize("pattern", ["all_right", "all_wrong", "mixed"])
def test_rollback_matches_greedy(tiny, flags, gamma, prompt_len, pattern):
    model, tok = tiny
    ids = make_input_ids(tok, 1, prompt_len, "cpu")
    ref = reference(model, ids, NEW + gamma + 2)
    end = prompt_len + NEW + gamma + 2
    wrong = {"all_right": [], "all_wrong": range(end), "mixed": range(prompt_len + 2, end, 3)}[pattern]
    draft = ScriptedDraft(ref[0].tolist(), len(tok), wrong)
    target = Verifier(model, prompt_len + NEW + gamma, gamma, use_graph=False, **flags)
    assert min(target.kv.sizes) == min(16 + gamma, target.max_len)
    out, accepted = speculative_generate(target, draft, ids, NEW)
    assert torch.equal(out, ref[:, :prompt_len + NEW])
    if pattern == "all_right":
        assert all(a == gamma for a in accepted)
    if pattern == "all_wrong":
        assert accepted == [0] * (NEW - 1)


@pytest.mark.parametrize("gamma", [1, 3, 4])
@pytest.mark.parametrize("prompt_len", [5, 16, 40])
def test_real_draft_matches_greedy(tiny, gamma, prompt_len):
    model, tok = tiny
    ids = make_input_ids(tok, 1, prompt_len, "cpu")
    max_len = prompt_len + NEW + gamma
    target = Verifier(model, max_len, gamma, use_graph=False)
    draft = DraftDecoder(tiny_draft(len(tok), pad=16), 1, max_len, len(tok), use_graph=False)
    out, accepted = speculative_generate(target, draft, ids, NEW)
    assert torch.equal(out, greedy_generate(model, ids, NEW))
    assert sum(a + 1 for a in accepted) >= NEW - 1


def test_rerun_is_fresh(tiny):
    model, tok = tiny
    ids = make_input_ids(tok, 1, 40, "cpu")
    target = Verifier(model, 40 + NEW + 3, 3, use_graph=False)
    draft = DraftDecoder(tiny_draft(len(tok)), 1, 40 + NEW + 3, len(tok), use_graph=False)
    first, acc = speculative_generate(target, draft, ids, NEW)
    speculative_generate(target, draft, make_input_ids(tok, 1, 60, "cpu")[:, 20:], NEW)
    again, acc2 = speculative_generate(target, draft, ids, NEW)
    assert torch.equal(again, first) and acc2 == acc


def test_verify_and_draft_step_have_no_host_syncs(tiny, monkeypatch):
    model, tok = tiny
    ids = make_input_ids(tok, 1, 20, "cpu")
    target = Verifier(model, 64, 3, use_graph=False, additive_mask=True)
    draft = DraftDecoder(tiny_draft(len(tok)), 1, 64, len(tok), use_graph=False)
    token = target.prefill(ids)
    draft.prefill(ids)
    calls = []
    for name in ["item", "tolist", "__bool__", "__int__", "__float__", "nonzero", "cpu", "numpy"]:
        orig = getattr(torch.Tensor, name)
        monkeypatch.setattr(torch.Tensor, name,
                            lambda self, *a, _n=name, _o=orig, **k: (calls.append(_n), _o(self, *a, **k))[1])
    draft.step(token)
    target.verify()
    target.rewind(21)
    draft.rewind(21)
    monkeypatch.undo()
    assert calls == []


@pytest.mark.parametrize("gamma", [1, 3, 5])
@pytest.mark.parametrize("flags", FLAGS, ids=["none", "mask+slots"])
def test_lockstep_batch_matches_greedy(tiny, gamma, flags):
    model, tok = tiny
    ids = make_input_ids(tok, 3, 40, "cpu")
    ref = reference(model, ids, NEW + gamma + 2)
    end = 40 + NEW + gamma + 2
    wrong = [[], range(42, end, 4), range(43, end, 7)]
    draft = BatchScripted(ref.tolist(), len(tok), wrong)
    target = Verifier(model, 40 + NEW + gamma, gamma, 3, use_graph=False, **flags)
    stats = {}
    token = target.prefill(ids)
    draft.prefill(ids)
    new, accepted = speculative_decode(target, draft, token, NEW, stats=stats)
    assert torch.equal(torch.tensor(new), ref[:, 40:40 + NEW])
    assert accepted == [min(r) for r in stats["row_accepted"]]
    assert stats["catchups"] == accepted.count(gamma)
    # row 0 is always right, so some rounds it would have accepted more than the batch did
    assert any(r[0] > a for r, a in zip(stats["row_accepted"], accepted))


@pytest.mark.parametrize("gamma", [1, 3])
def test_real_draft_lockstep_batch(tiny, gamma):
    model, tok = tiny
    ids = make_input_ids(tok, 2, 30, "cpu")
    target = Verifier(model, 30 + NEW + gamma, gamma, 2, use_graph=False, additive_mask=True)
    draft = DraftDecoder(tiny_draft(len(tok), pad=16), 2, 30 + NEW + gamma, len(tok), use_graph=False)
    out, _ = speculative_generate(target, draft, ids, NEW)
    assert torch.equal(out, greedy_generate(model, ids, NEW))


@pytest.mark.parametrize("with_draft", [False, True], ids=["lookup", "oracle"])
@pytest.mark.parametrize("right", [True, False])
def test_propose_hook(tiny, with_draft, right):
    # propose() replaces the draft's guesses; the draft (if any) still runs, its guesses are ignored
    model, tok = tiny
    gamma = 3
    ids = make_input_ids(tok, 2, 20, "cpu")
    ref = reference(model, ids, NEW + gamma + 2)[:, 20:].tolist()

    def propose(new, g):
        return [[t if right else (t + 1) % len(tok) for t in r[len(n):len(n) + g]] for r, n in zip(ref, new)]
    target = Verifier(model, 20 + NEW + gamma, gamma, 2, use_graph=False)
    draft = None
    if with_draft:
        draft = DraftDecoder(tiny_draft(len(tok)), 2, 20 + NEW + gamma + 1, len(tok), use_graph=False)
    token = target.prefill(ids)
    if draft:
        draft.prefill(ids)
    stats = {}
    new, accepted = speculative_decode(target, draft, token, NEW, propose, stats)
    assert new == [r[:NEW] for r in ref]
    assert accepted == ([gamma] * len(accepted) if right else [0] * (NEW - 1))
    assert stats["catchups"] == (len(accepted) if right and with_draft else 0)
    if draft:
        assert draft.length == target.length


def test_draft_context_cap(tiny):
    # the draft only sees the end of the prompt; the output is still the target's greedy one
    model, tok = tiny
    ids = make_input_ids(tok, 1, 40, "cpu")
    target = Verifier(model, 40 + NEW + 3, 3, use_graph=False)
    draft = DraftDecoder(tiny_draft(len(tok)), 1, 8 + NEW + 4, len(tok), use_graph=False)
    out, _ = speculative_generate(target, draft, ids, NEW, draft_ctx=8)
    assert torch.equal(out, greedy_generate(model, ids, NEW))
    assert draft.length < 8 + NEW + 4


def test_draft_levels():
    assert list(DRAFT_LEVELS) == ["eager", "fused", "graph", "full"]
    args = [draft_args(parse_opts(DRAFT_LEVELS[k])) for k in DRAFT_LEVELS]
    assert [a["use_graph"] for a in args] == [False, False, True, True]
    assert args[-1] == {"use_graph": True, "additive_mask": True, "cached_slots": True, "cudnn_attention": True,
                        "tunable": True}
    assert not any(a["tunable"] for a in args[:-1])
    assert all("band" not in DRAFT_LEVELS[k] for k in DRAFT_LEVELS)


def test_eager_level_draft_on_cpu(tiny):
    _, tok = tiny
    draft = tiny_draft(len(tok))
    apply_draft_opts(draft, parse_opts(DRAFT_LEVELS["eager"]))
    ids = make_input_ids(tok, 1, 12, "cpu")
    dec = DraftDecoder(draft, 1, 12 + NEW, len(tok), **draft_args(parse_opts(DRAFT_LEVELS["eager"])))
    assert torch.equal(dec.greedy_generate(ids, NEW), greedy_generate(draft, ids, NEW))


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("prompt_len", [6, 40])
def test_draft_graph_matches_eager(tiny, prompt_len):
    _, tok = tiny
    draft = tiny_draft(len(tok), pad=16).to("cuda", torch.bfloat16)
    ids = make_input_ids(tok, 1, prompt_len, "cuda")
    eager = DraftDecoder(draft, 1, prompt_len + NEW, len(tok), use_graph=False).greedy_generate(ids, NEW)
    dec = DraftDecoder(draft, 1, prompt_len + NEW, len(tok), additive_mask=True)
    dec.prefill(ids)
    dec.capture()
    assert torch.equal(dec.greedy_generate(ids, NEW), eager)
    assert torch.equal(dec.greedy_generate(ids, NEW), eager)


@cuda
@pytest.mark.parametrize("gamma", [1, 3, 5])
@pytest.mark.parametrize("prompt_len", [6, 40])
def test_graph_spec_matches_eager_spec(tiny_dir, gamma, prompt_len):
    from olmo_bench.model import load_model
    model, tok = load_model("cuda", torch.bfloat16, str(tiny_dir), None)
    ids = make_input_ids(tok, 1, prompt_len, "cuda")
    max_len = prompt_len + NEW + gamma
    draft = tiny_draft(len(tok), pad=16).to("cuda", torch.bfloat16)
    runs = []
    for graph in (False, True):
        target = Verifier(model, max_len, gamma, use_graph=graph, additive_mask=True)
        dec = DraftDecoder(draft, 1, max_len, len(tok), use_graph=graph, additive_mask=True)
        out, accepted = speculative_generate(target, dec, ids, NEW)
        runs.append((out[0].tolist(), accepted))
        # graphs stay valid across fresh prefills
        out, accepted = speculative_generate(target, dec, ids, NEW)
        assert (out[0].tolist(), accepted) == runs[-1]
    assert runs[0] == runs[1]


@cuda
@pytest.mark.parametrize("gamma", [2, 5])
def test_graph_rollback_at_ring_wrap(tiny_dir, gamma):
    # bf16 multi-token verify may flip near-ties vs single steps, so compare against the eager verifier
    from olmo_bench.model import load_model
    model, tok = load_model("cuda", torch.bfloat16, str(tiny_dir), None)
    ids = make_input_ids(tok, 1, 40, "cuda")
    ref = reference(model, ids, NEW + gamma + 2)[0].tolist()
    outs = []
    for graph in (False, True):
        target = Verifier(model, 40 + NEW + gamma, gamma, use_graph=graph, additive_mask=True)
        draft = ScriptedDraft(ref, len(tok), range(42, 40 + NEW + gamma + 2, 3))
        token = target.prefill(ids)
        draft.prefill(ids)
        outs.append(speculative_decode(target, draft, token, NEW))
    assert outs[0] == outs[1]


def test_spec_bench_cpu(tiny_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "hsa"))
    import spec_bench
    from tests.conftest import tiny_tokenizer
    tok = tiny_tokenizer()
    tiny_draft(len(tok), pad=16).save_pretrained(tmp_path / "draft")
    tok.save_pretrained(tmp_path / "draft")
    spec_bench.main(["--target", str(tiny_dir), "--draft", str(tmp_path / "draft"), "--opt", "static,mask,slots",
                     "--gammas", "1,3", "--device", "cpu", "--dtype", "float32", "--prompt", "40",
                     "--repeats", "1", "--draft-steps", "4", "--out-dir", str(tmp_path)])
    res = json.loads((tmp_path / "spec_bench_local.json").read_text())
    assert [r["gamma"] for r in res["gammas"]] == [1, 3]
    assert all(r["tokens_match"] == 1.0 and r["first_divergence"] is None for r in res["gammas"])
    assert set(res["draft_step_ms"]) == {"eager"}


@cuda
def test_fused_draft_matches_hf(tiny):
    from olmo_bench import kernels
    from transformers.models.olmo3 import modeling_olmo3 as olmo3
    _, tok = tiny
    forwards = {cls: cls.forward for cls, _ in kernels.PATCHES}
    draft = tiny_draft(len(tok), pad=16).to("cuda", torch.bfloat16)
    other = tiny_draft(len(tok), pad=16).to("cuda", torch.bfloat16)
    ids = make_input_ids(tok, 2, 40, "cuda")
    with torch.no_grad():
        ref = draft(ids).logits
        apply_draft_opts(draft, {"fused", "qkv", "gateup"})
        out = draft(ids).logits
        greedy_generate(draft, ids, 12)  # the cached decode path runs too
        assert torch.equal(other(ids).logits, ref)  # per-module patch: other instances keep the HF forward
    torch.testing.assert_close(out.float(), ref.float(), rtol=0.02, atol=0.02 * ref.float().abs().max().item())
    assert all(cls.forward is fn for cls, fn in forwards.items())
    assert not kernels.enabled() and olmo3.Olmo3Attention.forward is forwards[olmo3.Olmo3Attention]


@cuda
@pytest.mark.parametrize("level", ["graph", "full"])
def test_draft_level_graph_matches_eager(tiny, level):
    _, tok = tiny
    draft = tiny_draft(len(tok), pad=16).to("cuda", torch.bfloat16)
    opts = parse_opts(DRAFT_LEVELS[level])
    apply_draft_opts(draft, opts)
    ids = make_input_ids(tok, 2, 40, "cuda")
    eager = DraftDecoder(draft, 2, 40 + NEW, len(tok), **draft_args(opts) | {"use_graph": False})
    dec = DraftDecoder(draft, 2, 40 + NEW, len(tok), **draft_args(opts))
    ref = eager.greedy_generate(ids, NEW)
    dec.prefill(ids)
    dec.capture()
    assert torch.equal(dec.greedy_generate(ids, NEW), ref)


@cuda
@pytest.mark.parametrize("gamma", [1, 3])
def test_graph_lockstep_matches_eager(tiny_dir, gamma):
    from olmo_bench.model import load_model
    model, tok = load_model("cuda", torch.bfloat16, str(tiny_dir), None)
    ids = make_input_ids(tok, 4, 40, "cuda")
    max_len = 40 + NEW + gamma
    draft = tiny_draft(len(tok), pad=16).to("cuda", torch.bfloat16)
    runs = []
    for graph in (False, True):
        target = Verifier(model, max_len, gamma, 4, use_graph=graph, additive_mask=True)
        dec = DraftDecoder(draft, 4, max_len, len(tok), use_graph=graph, additive_mask=True)
        out, accepted = speculative_generate(target, dec, ids, NEW)
        runs.append((out.tolist(), accepted))
    assert runs[0] == runs[1]


@cuda
def test_draft_tunable_off_keeps_global_state(tiny):
    from torch.cuda import tunable
    _, tok = tiny
    draft = tiny_draft(len(tok)).to("cuda", torch.bfloat16)
    dec = DraftDecoder(draft, 1, 64, len(tok), use_graph=False, tunable=False)
    token = dec.prefill(make_input_ids(tok, 1, 10, "cuda"))
    was = tunable.is_enabled(), tunable.tuning_is_enabled()
    try:
        tunable.enable(True)
        tunable.tuning_enable(False)
        dec.step(token)
        assert tunable.is_enabled()
    finally:
        tunable.enable(was[0])
        tunable.tuning_enable(was[1])
