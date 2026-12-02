import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import Olmo3ForCausalLM

sys.path.insert(0, str(Path(__file__).parents[1] / "hsa"))

import spec_deep  # noqa: E402
from olmo_bench.draft_variants import (AdaptiveProposer, SelfDraft, bytes_per_step, first_layers,  # noqa: E402
                                       last_logits_hook, sample_continuation, top1_prob_hook)
from olmo_bench.fast_decode import GraphDecoder  # noqa: E402
from olmo_bench.model import load_model  # noqa: E402
from olmo_bench.speculative import DraftDecoder, Verifier, speculative_decode, speculative_generate  # noqa: E402
from olmo_bench.workload import TEXT_FILE, greedy_generate, make_input_ids  # noqa: E402
from tests.conftest import tiny_config, tiny_tokenizer  # noqa: E402
from tests.test_speculative import tiny_draft  # noqa: E402

NEW = 12


@pytest.fixture(autouse=True)
def no_job(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    # tiny target with a 128 sliding window (self drafts need the decode inside the window) and a 2-layer draft
    torch.manual_seed(0)
    tok = tiny_tokenizer()
    cfg = tiny_config(len(tok))
    cfg.sliding_window = 128
    target = tmp_path_factory.mktemp("target")
    Olmo3ForCausalLM(cfg).eval().save_pretrained(target)
    tok.save_pretrained(target)
    draft = tmp_path_factory.mktemp("draft")
    tiny_draft(len(tok), pad=16).save_pretrained(draft)
    tok.save_pretrained(draft)
    return target, draft


@pytest.fixture(scope="module")
def models(dirs):
    target, tok = load_model("cpu", torch.float32, str(dirs[0]), None)
    draft, _ = load_model("cpu", torch.float32, str(dirs[1]), None)
    return target, draft, tok


@pytest.fixture(scope="module")
def prompts(tmp_path_factory):
    words = TEXT_FILE.read_text().split()
    path = tmp_path_factory.mktemp("prompts") / "p.jsonl"
    rows = [{"id": f"{d}-{i}", "domain": d, "source": "test", "prompt": " ".join(words[s + 7 * i:s + 7 * i + 10 + 3 * i])}
            for d, s in [("prose", 0), ("other", 300)] for i in range(2)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_first_layers_shares_weights(models):
    target, draft, tok = models
    ids = make_input_ids(tok, 1, 10, "cpu")
    with torch.no_grad():
        ref = target(input_ids=ids).logits
        view = first_layers(target, 2)
        assert len(view.model.layers) == 2 and view.config.layer_types == target.config.layer_types[:2]
        assert view.lm_head is target.lm_head and view.model.norm is target.model.norm
        assert view.model.layers[1] is target.model.layers[1]
        # the original is untouched
        assert len(target.model.layers) == 4 and target.config.num_hidden_layers == 4
        assert torch.equal(target(input_ids=ids).logits, ref)
        assert torch.equal(first_layers(target, 4)(input_ids=ids).logits, ref)
        # same as running the first 2 layers by hand
        h = target.model.embed_tokens(ids)
        pos = torch.arange(10)[None]
        cos_sin = {t: target.model.rotary_emb(h, pos, t) for t in set(target.config.layer_types)}
        from transformers.masking_utils import create_causal_mask
        for layer in target.model.layers[:2]:
            mask = create_causal_mask(config=target.config, inputs_embeds=h, attention_mask=None,
                                      past_key_values=None, position_ids=pos)
            h = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=cos_sin[layer.self_attn.attention_type])
        manual = target.lm_head(target.model.norm(h))
        assert torch.allclose(view(input_ids=ids).logits, manual, atol=1e-5)
    assert len(first_layers(draft, 1).model.layers) == 1 and len(draft.model.layers) == 2


@pytest.mark.parametrize("gamma", [1, 3])
@pytest.mark.parametrize("k", [1, 3])
def test_self_draft_matches_greedy(models, gamma, k):
    target, _, tok = models
    ids = make_input_ids(tok, 1, 20, "cpu")
    max_len = 20 + 30 + gamma
    verifier = Verifier(target, max_len, gamma, use_graph=False)
    dec = SelfDraft(first_layers(target, k), 1, max_len + 1, use_graph=False)
    out, accepted = speculative_generate(verifier, dec, ids, 30)
    assert torch.equal(out, greedy_generate(target, ids, 30))
    # the self draft alone is the k-layer model's greedy decode
    view = first_layers(target, k)
    assert torch.equal(SelfDraft(view, 1, 40, use_graph=False).greedy_generate(ids, 8), greedy_generate(view, ids, 8))


def test_self_draft_window_check(models):
    target, _, _ = models
    with pytest.raises(AssertionError):
        SelfDraft(first_layers(target, 2), 1, 200, use_graph=False)


def test_truncated_draft_matches_greedy(models):
    target, draft, tok = models
    ids = make_input_ids(tok, 1, 15, "cpu")
    verifier = Verifier(target, 15 + 30 + 2, 2, use_graph=False)
    dec = DraftDecoder(first_layers(draft, 1), 1, 50, len(tok), use_graph=False)
    out, _ = speculative_generate(verifier, dec, ids, 30)
    assert torch.equal(out, greedy_generate(target, ids, 30))


def test_bytes_per_step(models):
    target, draft, _ = models
    b4, b2 = bytes_per_step(target, 100), bytes_per_step(first_layers(target, 2), 100)
    layer = sum(p.numel() for p in target.model.layers[0].parameters()) * 4
    assert b4["layers"] == 4 * layer and b2["layers"] == 2 * layer
    assert b4["lm_head"] == b2["lm_head"] == target.lm_head.weight.numel() * 4
    # 4 heads x 16 dims, K and V, fp32; 100 tokens fit the 128 window
    assert b4["kv"] == 4 * 2 * 100 * 64 * 4 and b2["kv"] == b4["kv"] / 2
    assert bytes_per_step(target, 1000)["kv"] == 2 * 64 * 4 * (3 * 128 + 1000)
    assert b4["total"] == sum(b4[k] for k in ("layers", "kv", "lm_head", "other"))
    assert bytes_per_step(draft, 10)["lm_head"] == draft.lm_head.weight.numel() * 4


def test_expected_tokens_and_types():
    assert spec_deep.expected_tokens([1] * 10, 3) == (4, 1)
    assert spec_deep.expected_tokens([0] * 10, 3) == (1, 0)
    e, p_all = spec_deep.expected_tokens([0.5] * 10, 2)
    assert e == pytest.approx(1.75) and p_all == pytest.approx(0.25)
    # position 0 is never a round start
    assert spec_deep.expected_tokens([0, 1, 1], 1) == (2, 1)
    cases = {" the": "word_start", "ing": "continuation", "\n": "newline", "    ": "space", " 42": "digit",
             ".": "punct", " (": "punct", "3": "digit", ":\n": "newline"}
    assert {s: spec_deep.token_type(s) for s in cases} == cases


def test_sim_rounds():
    spec_deep_analyze = pytest.importorskip("spec_deep_analyze")  # needs matplotlib
    match = [1, 1, 1, 0, 1, 1, 1, 1]
    conf = [0.9, 0.9, 0.2, 0.9, 0.9, 0.9, 0.9, 0.9]
    rounds = spec_deep_analyze.sim_rounds(match, [1.0] * 8, 3, 0)
    # thr 0 is plain fixed gamma: like spec_accept.simulate
    assert rounds == [(3, 2), (3, 3)]
    import spec_accept
    cont = list(range(8))
    sim = spec_accept.simulate(cont, spec_accept.draft_proposer(match, cont), 3)
    assert len(rounds) == sim["rounds"] and sum(a for _, a in rounds) == sim["accepted"]
    # stops after the low-confidence guess at position 2
    assert spec_deep_analyze.sim_rounds(match, conf, 3, 0.5)[0] == (2, 2)


def test_sampling_low_temperature_is_greedy(models):
    target, _, tok = models
    ids = make_input_ids(tok, 1, 10, "cpu")
    logits, hook = last_logits_hook(target, 1, target.config.vocab_size)
    try:
        dec = GraphDecoder(target, 1, 30, use_graph=False)
        gen = torch.Generator().manual_seed(0)
        out = sample_continuation(dec, logits, ids, 8, 1e-4, gen)
        assert torch.equal(out, greedy_generate(target, ids, 8)[:, 10:])
        a = sample_continuation(dec, logits, ids, 8, 1.0, torch.Generator().manual_seed(1))
        b = sample_continuation(dec, logits, ids, 8, 1.0, torch.Generator().manual_seed(1))
        assert torch.equal(a, b)
    finally:
        hook.remove()


@pytest.mark.parametrize("thr", [0.0, 0.3, 2.0])
def test_adaptive_proposer_matches_greedy(models, thr):
    target, draft, tok = models
    vocab = len(tok)
    prob, hook = top1_prob_hook(draft, 1, vocab)
    try:
        ids = make_input_ids(tok, 1, 15, "cpu")
        verifier = Verifier(target, 15 + 30 + 4, 4, use_graph=False)
        dec = DraftDecoder(draft, 1, 60, vocab, use_graph=False)
        token = verifier.prefill(ids)
        dec.prefill(ids)
        prop = AdaptiveProposer(dec, prob, 15, thr, vocab - 1)
        new, accepted = speculative_decode(verifier, None, token, 30, prop)
        assert new[0] == greedy_generate(target, ids, 30)[0, 15:].tolist()
        assert len(prop.sizes) == len(accepted) and all(1 <= s <= 4 for s in prop.sizes)
        assert all(a <= s for a, s in zip(accepted, prop.sizes))
        if thr == 0:
            assert set(prop.sizes) == {4}
        if thr > 1:
            assert set(prop.sizes) == {1}
        # every guess is a step, plus a catch-up after each fully accepted round
        assert prop.steps == sum(prop.sizes) + prop.catchups
        assert prop.catchups == sum(a == s for a, s in zip(accepted[:-1], prop.sizes[:-1]))
    finally:
        hook.remove()


def run_all(dirs, prompts, tmp_path):
    common = ["--target", str(dirs[0]), "--draft", str(dirs[1]), "--device", "cpu", "--dtype", "float32",
              "--opt", "static,mask,slots", "--layers", "1,2", "--self-layers", "1,3", "--new", str(NEW),
              "--out-dir", str(tmp_path)]
    # J2-style continuations from the tiny target
    target, tok = load_model("cpu", torch.float32, str(dirs[0]), None)
    rows = []
    for line in prompts.read_text().splitlines():
        r = json.loads(line)
        ids = tok(r["prompt"], return_tensors="pt")["input_ids"]
        rows.append({**r, "prompt_len": ids.shape[1], "continuation": greedy_generate(target, ids, 16)[0, ids.shape[1]:].tolist()})
    cont = tmp_path / "j2.json"
    cont.write_text(json.dumps({"prompts": rows}))
    spec_deep.main(["accept", "--continuations", str(cont), *common])
    spec_deep.main(["cost", "--prompts", str(prompts), "--per-domain", "1", "--levels", "eager", "--context", "16",
                    "--calls", "3", "--trials", "1", "--gammas", "1,2", "--e2e-drafts", "1b_2,self_1", *common])
    spec_deep.main(["sample", "--prompts", str(prompts), "--temps", "0.7,1.0", *common])
    spec_deep.main(["adaptive", "--prompts", str(prompts), "--per-domain", "1", "--level", "eager", "--fixed", "2",
                    "--adaptive", "3:0,3:0.4", *common])
    return {w: json.loads((tmp_path / f"spec_deep_{w}_local.json").read_text())
            for w in ("accept", "cost", "sample", "adaptive")}


def fake_j3(path):
    t = [{"phase": "target", "batch": 1, "context": 512, "median_ms": 25.7}]
    t += [{"phase": "verify", "k": k, "batch": 1, "context": 512, "median_ms": 26.2 + 0.04 * k} for k in range(1, 9)]
    t += [{"phase": "draft", "level": lv, "batch": 1, "context": 512, "median_ms": ms}
          for lv, ms in [("eager", 18.5), ("fused", 11.9), ("graph", 5.8), ("full", 5.3)]]
    path.write_text(json.dumps({"timing": t}))


def test_cli_and_analysis(dirs, prompts, tmp_path):
    spec_deep_analyze = pytest.importorskip("spec_deep_analyze")  # needs matplotlib
    res = run_all(dirs, prompts, tmp_path)
    acc = res["accept"]
    assert set(acc["domains"]) == {"prose", "other", "all"}
    names = ["1b_1", "1b_2", "self_1", "self_3"]
    for r in acc["prompts"]:
        assert list(r["drafts"]) == names and len(r["token_type"]) == 16
        assert all(len(d["match"]) == len(d["conf"]) == 16 for d in r["drafts"].values())
        assert all(0 < c <= 1 for d in r["drafts"].values() for c in d["conf"])
        assert len(r["target"]["entropy"]) == 16 and all(m >= 0 for m in r["target"]["margin"])
        # float32 CPU: teacher-forced target agrees with its own greedy decode
        assert all(r["target"]["agree"])
    assert all(len(v["tokens_per_round"]) == 8 for v in acc["domains"]["all"].values())

    cost = res["cost"]
    assert [(c["draft"], c["level"]) for c in cost["cost"]] == [
        ("1b_1", "eager"), ("1b_2", "eager"), ("self_1", "full"), ("self_3", "full")]
    assert all(c["median_ms"] > 0 and c["bytes"]["total"] > 0 for c in cost["cost"])
    assert set(cost["verify_ms"]) == {"2", "3"}
    rows = cost["rows"]
    assert len(rows) == 2 * 2 * 2 and {r["draft"] for r in rows} == {"1b_2", "self_1"}
    assert all(r["tokens_match"] == 1.0 for r in rows)

    sample = res["sample"]
    assert len(sample["prompts"]) == 2 * 4
    for r in sample["prompts"]:
        assert set(r["beta"]) == set(names) and all(0 <= b <= 1.0001 for x in r["beta"].values() for b in x)
    s = [x for x in sample["summary"] if x["domain"] == "all" and x["draft"] == "self_3"]
    assert len(s) == 2 and all(1 <= e <= g + 1 for x in s for g, e in zip(spec_deep.GAMMAS, x["tokens_per_round"]))

    rows = res["adaptive"]["rows"]
    assert [(r["gamma"], r["threshold"]) for r in rows] == [(2, None)] * 2 + [(3, 0.0)] * 2 + [(3, 0.4)] * 2
    assert all(r["tokens_match"] == 1.0 for r in rows)
    assert all(r["guesses_per_round"] == 3 for r in rows if r["threshold"] == 0)

    fake_j3(tmp_path / "j3.json")
    figs = tmp_path / "figs"
    spec_deep_analyze.main(["--results", str(tmp_path), "--figs", str(figs), "--j3", str(tmp_path / "j3.json")])
    for name in ["d1_size", "d1_bytes", "d2_self_spec", "d4_sampling", "d5_calibration", "d5_token_type",
                 "d5_adaptive"]:
        assert (figs / f"{name}.png").exists(), name


def test_sim_speedup_fixed_matches_model():
    spec_deep_analyze = pytest.importorskip("spec_deep_analyze")  # needs matplotlib
    # all right: gamma guesses + a catch-up per round, gamma + 1 tokens
    tv = {k: 26.0 for k in range(1, 9)}
    s = spec_deep_analyze.sim_speedup([([1] * 41, [1.0] * 41)], 4, 0, 5.0, tv, 25.0)
    assert s == pytest.approx(25.0 * 40 / (8 * (5 * 5.0 + 26.0)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graphed_variants_gpu(dirs):
    # graph replays of the truncated (fused) 1B, the self draft and the hooks match the same steps run eagerly
    from olmo_bench import kernels
    from olmo_bench.benchmark import parse_opts
    from olmo_bench.speculative import DRAFT_LEVELS, apply_draft_opts, draft_args
    target, tok = load_model("cuda", torch.bfloat16, str(dirs[0]), None)
    draft, _ = load_model("cuda", torch.bfloat16, str(dirs[1]), None)
    vocab = len(tok)
    ids = make_input_ids(tok, 1, 20, "cuda")
    prob, h1 = top1_prob_hook(draft, 1, vocab)
    logits, h2 = last_logits_hook(target, 1, vocab)
    lopts = parse_opts(DRAFT_LEVELS["graph" if kernels.available() else "eager"])
    apply_draft_opts(draft, lopts)
    view = first_layers(draft, 1)
    runs = []
    for graph in (False, True):
        dec = DraftDecoder(view, 1, 64, vocab, **(draft_args(lopts) | {"use_graph": graph}))
        token = dec.prefill(ids)
        toks, probs = [], []
        for _ in range(8):
            token = dec.step(token)
            toks.append(token.item())
            probs.append(prob.item())
        runs.append((toks, probs))
    assert runs[0][0] == runs[1][0] and runs[0][1] == pytest.approx(runs[1][1], abs=1e-3)
    self_view = first_layers(target, 2)
    outs = [SelfDraft(self_view, 1, 64, use_graph=g).greedy_generate(ids, 10) for g in (False, True)]
    assert torch.equal(outs[0], outs[1])
    # the logits hook is filled by graph replays: its argmax is the token the graph picked
    dec = GraphDecoder(target, 1, 64)
    token = dec.prefill(ids)
    dec.capture()
    seen = []
    for _ in range(5):
        token = dec.step(token)
        assert torch.equal(logits.argmax(-1), token[:, 0])
        seen.append(logits.clone())
    assert not torch.equal(seen[0], seen[-1])
    out = sample_continuation(dec, logits, ids, 10, 1.0, torch.Generator("cuda").manual_seed(0))
    assert out.shape == (1, 10) and out.max() < vocab
    h1.remove()
    h2.remove()
