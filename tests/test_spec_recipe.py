import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import Olmo3ForCausalLM

sys.path.insert(0, str(Path(__file__).parents[1] / "hsa"))

import spec_recipe  # noqa: E402
import stats  # noqa: E402
from olmo_bench.draft_variants import AdaptiveProposer, first_layers, last_logits_hook, top1_prob_hook  # noqa: E402
from olmo_bench.model import load_model  # noqa: E402
from olmo_bench.spec_sampling import (accept_round, probs, rows_logits_hook, sample,  # noqa: E402
                                      speculative_sample)
from olmo_bench.speculative import DraftDecoder, Verifier  # noqa: E402
from olmo_bench.student import load_student  # noqa: E402
from olmo_bench.workload import TEXT_FILE, greedy_generate, make_input_ids  # noqa: E402
from tests.conftest import tiny_config, tiny_tokenizer  # noqa: E402
from tests.test_speculative import tiny_draft  # noqa: E402

V = 8  # small vocab so the sampled distributions can be checked cell by cell


@pytest.fixture(autouse=True)
def no_job(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)


def peaky(model, scale):
    # random tiny models are close to uniform; a bigger lm_head makes p and q clearly different
    with torch.no_grad():
        model.lm_head.weight.mul_(scale)
    return model


@pytest.fixture(scope="module")
def small():
    torch.manual_seed(0)
    cfg = tiny_config(V)
    cfg.sliding_window = 128
    target = peaky(Olmo3ForCausalLM(cfg).eval(), 8)
    draft = peaky(tiny_draft(V, pad=4, seed=3), 3)
    return target, draft


def tv(a, b):
    return 0.5 * (a - b).abs().sum().item()


def chi2(counts, expected):
    # Pearson statistic with cells of expected count < 5 pooled; returns (statistic, degrees of freedom)
    big = expected >= 5
    obs = torch.cat([counts[big], counts[~big].sum().view(1)])
    exp = torch.cat([expected[big], expected[~big].sum().view(1)])
    keep = exp > 0
    return (((obs - exp) ** 2)[keep] / exp[keep]).sum().item(), int(keep.sum()) - 1


# chi-square 0.999 quantiles by degrees of freedom
CHI2_999 = {1: 10.83, 2: 13.82, 3: 16.27, 4: 18.47, 5: 20.52, 6: 22.46, 7: 24.32, 8: 26.12}


def test_accept_round_matches_target():
    gen = torch.Generator().manual_seed(0)
    p = torch.tensor([[0.5, 0.3, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7], [0.25] * 4])
    q = torch.tensor([[0.1, 0.2, 0.6, 0.1], [0.4, 0.4, 0.1, 0.1]])
    n = 20000
    first = torch.zeros(4)
    for _ in range(n):
        x = sample(q, gen)
        a, nxt = accept_round(p, q, x, gen)
        first[x[0] if a > 0 else nxt[0]] += 1
    assert tv(first / n, p[0]) < 0.015
    assert tv(q[0], p[0]) > 0.4  # the draft alone is far off
    # same q as p: always accepted; p one-hot at another token: always rejected and corrected
    x = torch.tensor([2, 1])
    a, _ = accept_round(torch.cat([q, p[2:]]), q, x, gen)
    assert a.item() == 2
    hot = torch.zeros(3, 4)
    hot[:, 3] = 1
    a, nxt = accept_round(hot, q, x, gen)
    assert a.item() == 0 and nxt[0].item() == 3


def spec_runner(target, draft, gamma, ids, temp, thr=None):
    vocab = V
    p1, h1 = last_logits_hook(target, 1, vocab)
    pk, h2 = rows_logits_hook(target, gamma + 1, vocab)
    q, h3 = last_logits_hook(draft, 1, vocab)
    verifier = Verifier(target, ids.shape[1] + 40, gamma, use_graph=False)
    dec = DraftDecoder(draft, 1, ids.shape[1] + 42, vocab, use_graph=False)
    verifier.prefill(ids)
    dec.prefill(ids)

    def run(token, n, gen):
        verifier.rewind(ids.shape[1])
        dec.rewind(ids.shape[1])
        return speculative_sample(verifier, dec, token, n, temp, gen, pk, q, thr)
    return run, (h1, h2, h3)


@pytest.mark.parametrize("gamma,thr", [(2, None), (3, 0.3)])
def test_speculative_sampling_distribution(small, gamma, thr):
    # tokens 2 and 3 of many speculative samples vs the target's own sampling distribution, computed exactly
    target, draft = small
    temp = 1.0
    ids = torch.tensor([[1, 5, 2, 7, 3, 6]])
    t0 = torch.tensor([[4]])
    run, handles = spec_runner(target, draft, gamma, ids, temp, thr)
    try:
        gen = torch.Generator().manual_seed(1)
        n = 1500
        got = torch.zeros(V, V)
        for _ in range(n):
            new, _ = run(t0, 3, gen)
            got[new[1], new[2]] += 1
        with torch.no_grad():
            seq = torch.cat([ids, t0], 1)
            p2 = probs(target(input_ids=seq).logits[0, -1], temp)
            nxt = torch.cat([seq.repeat(V, 1), torch.arange(V)[:, None]], 1)
            p3 = probs(target(input_ids=nxt).logits[:, -1], temp)
            q2 = probs(draft(input_ids=seq).logits[0, -1, :V], temp)
        exact = p2[:, None] * p3  # joint of tokens 2 and 3
        assert tv(got.sum(1) / n, p2) < 0.05 and tv(got.view(-1) / n, exact.view(-1)) < 0.08
        assert tv(q2, p2) > 0.2  # the test would notice sampling from the draft
        s, df = chi2(got.sum(1), p2 * n)
        assert s < CHI2_999[df], (s, df)
        s, df = chi2(got.sum(0), exact.sum(0) * n)
        assert s < CHI2_999[df], (s, df)
    finally:
        for h in handles:
            h.remove()


@pytest.mark.parametrize("gamma,thr", [(1, None), (3, None), (4, 0.5)])
def test_low_temperature_is_greedy(gamma, thr):
    torch.manual_seed(0)
    tok = tiny_tokenizer()
    cfg = tiny_config(len(tok))
    cfg.sliding_window = 128
    target = Olmo3ForCausalLM(cfg).eval()
    draft = tiny_draft(len(tok), pad=16)
    vocab = len(tok)
    ids = make_input_ids(tok, 1, 15, "cpu")
    p1, h1 = last_logits_hook(target, 1, vocab)
    pk, h2 = rows_logits_hook(target, gamma + 1, vocab)
    q, h3 = last_logits_hook(draft, 1, vocab)
    try:
        verifier = Verifier(target, 15 + 30 + gamma, gamma, use_graph=False)
        dec = DraftDecoder(draft, 1, 60, vocab, use_graph=False)
        gen = torch.Generator().manual_seed(0)
        token = spec_recipe.first_token(verifier, p1, ids, 1e-5, gen)
        dec.prefill(ids)
        stats_ = {}
        new, accepted = speculative_sample(verifier, dec, token, 30, 1e-5, gen, pk, q, thr, stats_)
        assert new == greedy_generate(target, ids, 30)[0, 15:].tolist()
        assert len(stats_["sizes"]) == len(accepted) and all(a <= s <= gamma for a, s in zip(accepted, stats_["sizes"]))
        assert stats_["catchups"] == sum(a == s for a, s in zip(accepted, stats_["sizes"]))
        assert stats_["draft_steps"] == sum(stats_["sizes"]) + stats_["catchups"]
        if thr is None:
            assert set(stats_["sizes"]) == {gamma}
    finally:
        for h in (h1, h2, h3):
            h.remove()


def test_load_student(tmp_path):
    torch.manual_seed(0)
    draft = tiny_draft(V, pad=4)
    trained = tiny_draft(V, pad=4, seed=5)
    cut = first_layers(trained, 1)
    path = tmp_path / "kd_1layers.pt"
    # the spec_distill.py format, then the same with a trained lm_head (target rows only)
    torch.save({"layers": cut.model.layers.state_dict(), "norm": cut.model.norm.state_dict(), "step": 3}, path)
    stock_head = draft.lm_head.weight.clone()
    student = load_student(draft, path, 1)
    assert len(student.model.layers) == 1 and student.model.layers[0] is draft.model.layers[0]
    assert torch.equal(student.model.norm.weight, trained.model.norm.weight)
    assert torch.equal(draft.model.layers[0].mlp.up_proj.weight, trained.model.layers[0].mlp.up_proj.weight)
    assert not torch.equal(draft.model.layers[1].mlp.up_proj.weight, trained.model.layers[1].mlp.up_proj.weight)
    assert torch.equal(student.lm_head.weight, stock_head)
    head = trained.lm_head.weight[:V].clone()
    torch.save({"layers": cut.model.layers.state_dict(), "norm": cut.model.norm.state_dict(),
                "lm_head": {"weight": head}}, path)
    student = load_student(draft, path)
    assert torch.equal(student.lm_head.weight[:V], head) and torch.equal(student.lm_head.weight[V:], stock_head[V:])
    with pytest.raises(AssertionError):
        load_student(draft, path, 2)


def test_bootstrap_ci():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    lo, hi = stats.boot_ci(xs)
    assert lo < 4.5 < hi and 1 <= lo and hi <= 8
    assert stats.boot_ci(xs) == (lo, hi)  # fixed seed
    assert stats.boot_ci([2.0] * 5) == (2.0, 2.0)
    # pooled ratio over pairs, resampled together
    lo, hi = stats.boot_ci([(1, 2), (3, 4), (2, 2)], lambda s: sum(a for a, _ in s) / sum(b for _, b in s))
    assert 0.25 <= lo <= 0.75 <= hi <= 1
    assert stats.fmt(1.234, (1.1, 1.3)) == "1.23 [1.10, 1.30]"
    assert stats.yerr([1.0, 2.0], [(0.5, 1.5), (1.0, 2.5)]) == [[0.5, 1.0], [0.5, 0.5]]


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    torch.manual_seed(0)
    tok = tiny_tokenizer()
    cfg = tiny_config(len(tok))
    cfg.sliding_window = 128
    target = tmp_path_factory.mktemp("target")
    Olmo3ForCausalLM(cfg).eval().save_pretrained(target)
    tok.save_pretrained(target)
    draft = tmp_path_factory.mktemp("draft")
    model = tiny_draft(len(tok), pad=16)
    model.save_pretrained(draft)
    tok.save_pretrained(draft)
    cut = first_layers(tiny_draft(len(tok), pad=16, seed=4), 1)
    ckpt = draft / "kd_1layers.pt"
    torch.save({"layers": cut.model.layers.state_dict(), "norm": cut.model.norm.state_dict(), "step": 1}, ckpt)
    return target, draft, ckpt


def test_recipe_cli_and_analysis(dirs, tmp_path):
    words = TEXT_FILE.read_text().split()
    prompts = tmp_path / "p.jsonl"
    rows = [{"id": f"{d}-{i}", "domain": d, "source": "test", "prompt": " ".join(words[s + 7 * i:s + 7 * i + 10 + 3 * i])}
            for d, s in [("prose", 0), ("other", 300)] for i in range(3)]
    prompts.write_text("".join(json.dumps(r) + "\n" for r in rows))
    spec_recipe.main(["--target", str(dirs[0]), "--draft", str(dirs[1]), "--device", "cpu", "--dtype", "float32",
                      "--opt", "static,mask,slots", "--prompts", str(prompts), "--per-domain", "2", "--new", "10",
                      "--level", "eager", "--fixed", "1,2", "--adaptive", "3:0.3", "--temps", "1e-5,1.0",
                      "--student", str(dirs[2]), "--student-layers", "1", "--tag", "t", "--out-dir", str(tmp_path)])
    res = json.loads((tmp_path / "spec_recipe_local_t.json").read_text())
    assert set(res["draft_ms"]) == {"1b", "kd_1"}
    out = res["rows"]
    # 2 drafts x 3 configs x 3 modes x 4 prompts
    assert len(out) == 2 * 3 * 3 * 4
    greedy = [r for r in out if r["mode"] == "greedy"]
    assert all(r["tokens_match"] == 1.0 for r in greedy)
    assert all(1 <= r["tokens_per_round"] <= r["gamma"] + 1 and 0 <= r["accept_rate"] <= 1 for r in out)
    assert all(len(r["sizes"]) == r["rounds"] for r in out)
    assert len(res["baseline"]) == 4 * 3
    # T 1e-5 is greedy: the same accepted counts as the greedy rows (fixed gamma; adaptive reads its prob at T)
    for r in out:
        if r["temperature"] == 1e-5 and r["threshold"] is None:
            g = next(x for x in greedy if (x["id"], x["draft"], x["gamma"], x["threshold"]) ==
                     (r["id"], r["draft"], r["gamma"], r["threshold"]))
            assert r["accepted"] == g["accepted"]
    spec_recipe_analyze = pytest.importorskip("spec_recipe_analyze")  # needs matplotlib
    figs = tmp_path / "figs"
    spec_recipe_analyze.main(["--results", str(tmp_path), "--figs", str(figs)])
    assert (figs / "d12_recipe.png").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    spec_recipe_analyze.main(["--results", str(empty), "--figs", str(empty / "figs")])
    assert not (empty / "figs").exists()


def fake_cost(path, scale):
    lv = {"eager": 18.5, "fused": 11.9, "graph": 5.8, "full": 5.3}
    t = []
    for b in (1, 8):
        for ctx in (512, 2048):
            t.append({"phase": "target", "batch": b, "context": ctx, "median_ms": 25.7 * scale})
            t += [{"phase": "verify", "k": k, "batch": b, "context": ctx, "median_ms": 26.5 * scale} for k in (3, 5)]
            t += [{"phase": "draft", "level": n, "batch": b, "context": ctx, "median_ms": ms} for n, ms in lv.items()]
    e = [{"phase": "target", "j_per_call": 7.7 * scale, "avg_w": 290.0}]
    e += [{"phase": "draft", "level": n, "j_per_call": 1.0, "avg_w": 200.0} for n in lv]
    path.write_text(json.dumps({"timing": t, "energy": e}))
    return {(r["phase"], r.get("level", r.get("k")), r["batch"], r["context"]): r["median_ms"] for r in t}


def fake_ladder(ids, gammas, speed, seed):
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for i in ids:
        for lv in ("eager", "fused", "graph", "full"):
            for g in gammas:
                sp = speed[lv] * (0.8 + 0.4 * torch.rand(1, generator=gen).item())
                rows.append({"id": i, "domain": i.split("-")[0], "level": lv, "gamma": g, "speedup": sp,
                             "tpot_ms": 20 / sp, "base_tpot_ms": 20.0, "model_catchup_tpot_ms": 20 / sp * 1.01,
                             "tokens_per_round": 1 + g * 0.6, "decode_j_per_token": 5.0, "base_decode_j_per_token": 7.0})
    return rows


def test_gpu_compare_uses_rerun(tmp_path, monkeypatch):
    spec_analyze = pytest.importorskip("spec_analyze")  # needs matplotlib
    monkeypatch.setattr(spec_analyze, "RES", tmp_path)
    monkeypatch.setattr(spec_analyze, "FIGS", tmp_path / "figs")
    tm = fake_cost(tmp_path / f"spec_cost_{spec_analyze.J3}.json", 1.0)
    fake_cost(tmp_path / "spec_cost_100.json", 0.46)
    ids = [f"{d}-0{i}" for d in ("code", "qa", "fiction") for i in range(3)]
    a40 = fake_ladder(ids, (2, 4), {"eager": 0.8, "fused": 1.0, "graph": 1.4, "full": 1.6}, 0)
    a100 = {"eager": 0.45, "fused": 0.6, "graph": 1.2, "full": 1.4}
    (tmp_path / "spec_bench_100_a100_ladder.json").write_text(json.dumps(
        {"rows": fake_ladder(ids[::3], (2, 4), a100, 1)}))
    spec_analyze.gpu_compare(tm, a40)
    assert (tmp_path / "figs" / "d9_gpu_compare.png").exists()
    (tmp_path / "spec_bench_200_a100_ladder24.json").write_text(json.dumps({"rows": fake_ladder(ids, (2, 4), a100, 2)}))
    seen = []
    monkeypatch.setattr(spec_analyze, "table", lambda title, head, rows: seen.append((title, rows)))
    spec_analyze.gpu_compare(tm, a40)
    e2e = next(rows for title, rows in seen if title.startswith("end to end"))
    assert "J21 200" in next(t for t, _ in seen if t.startswith("end to end"))
    ratio = next(rows for title, rows in seen if title.startswith("A100 / A40"))
    assert len(e2e) == 8 and all(r[2] == len(ids) for r in ratio)


def fake_align(n_per, seed):
    gen = torch.Generator().manual_seed(seed)
    prompts, rows = [], []
    for d in ("code", "fiction"):
        for i in range(n_per):
            pid = f"{d}-0{i}"
            drafts = {n: {"match": (torch.rand(30, generator=gen) < p).int().tolist()}
                      for n, p in (("base", 0.8), ("instruct", 0.7))}
            prompts.append({"id": pid, "domain": d, "drafts": drafts})
            for n, s in (("base", 1.5), ("instruct", 1.4)):
                for g in (2, 4):
                    rows.append({"id": pid, "draft": n, "gamma": g, "speedup": s + 0.1 * torch.rand(1, generator=gen).item(),
                                 "tokens_per_round": 2.0})
    domains = {}
    for d in ("code", "fiction", "all"):
        sub = [r for r in prompts if d in ("all", r["domain"])]
        domains[d] = {n: {"alpha": sum(sum(r["drafts"][n]["match"][1:]) for r in sub) / (29 * len(sub))}
                      for n in ("base", "instruct")}
    cost = {"cost": [{"draft": n, "c": 0.208} for n in ("base", "instruct")], "rows": rows}
    return {"accept": {"domains": domains, "prompts": prompts}, "cost": cost}


def test_d7_with_rerun(tmp_path, monkeypatch):
    spec_align_analyze = pytest.importorskip("spec_align_analyze")  # needs matplotlib
    figs = tmp_path / "figs"
    (tmp_path / "spec_align_1.json").write_text(json.dumps(fake_align(1, 0)))
    (tmp_path / "spec_align_2_e2e24.json").write_text(json.dumps(fake_align(3, 1)))
    seen = []
    monkeypatch.setattr(spec_align_analyze, "table", lambda title, head, rows: seen.append(title))
    spec_align_analyze.main(["--results", str(tmp_path), "--figs", str(figs), "--j2", str(tmp_path / "none.json")])
    assert (figs / "d7_alignment.png").exists()
    assert any("J14 (2 prompts" in t for t in seen) and any("J22 (6 prompts" in t for t in seen)
    # only the rerun
    (tmp_path / "spec_align_1.json").unlink()
    seen.clear()
    spec_align_analyze.main(["--results", str(tmp_path), "--figs", str(figs), "--j2", str(tmp_path / "none.json")])
    assert not any("J14" in t for t in seen) and any("J22 (6 prompts" in t for t in seen)
