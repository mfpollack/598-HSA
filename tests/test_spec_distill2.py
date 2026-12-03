import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Olmo3ForCausalLM

sys.path.insert(0, str(Path(__file__).parents[1] / "hsa"))

import distill_data  # noqa: E402
import spec_distill2  # noqa: E402
import spec_distill2_analyze  # noqa: E402
from olmo_bench.draft_variants import first_layers  # noqa: E402
from olmo_bench.model import load_model  # noqa: E402
from olmo_bench.workload import TEXT_FILE, make_input_ids  # noqa: E402
from tests.conftest import tiny_config, tiny_tokenizer  # noqa: E402
from tests.test_spec_align import write_inputs  # noqa: E402
from tests.test_speculative import tiny_draft  # noqa: E402

WORDS = TEXT_FILE.read_text().split()
PLAIN = [w for w in WORDS if w.isalpha()]  # one \w+ word each


@pytest.fixture(autouse=True)
def no_job(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    torch.manual_seed(0)
    tok = tiny_tokenizer()
    cfg = tiny_config(len(tok))
    cfg.sliding_window = 128
    out = {}
    for name, model in [("target", Olmo3ForCausalLM(cfg).eval()), ("base", tiny_draft(len(tok), pad=16))]:
        out[name] = tmp_path_factory.mktemp(name)
        model.save_pretrained(out[name])
        tok.save_pretrained(out[name])
    return out


def models(dirs):
    target, tok = load_model("cpu", torch.float32, str(dirs["target"]), None)
    draft, _ = load_model("cpu", torch.float32, str(dirs["base"]), None)
    return target, draft, tok


def write_shard(path, rows, seq=8, start=0):
    a = np.arange(start, start + rows * seq, dtype=np.uint32).reshape(rows, seq)
    np.save(path, a)
    return a


def test_mix_and_shards(tmp_path):
    a = write_shard(tmp_path / "a.npy", 10)
    b = write_shard(tmp_path / "b.npy", 4, start=1000)
    mix = spec_distill2.parse_mix(f"a:3,{tmp_path / 'b.npy'}:1", tmp_path)
    assert [(n, w) for n, _, w in mix] == [("a", 0.75), ("b", 0.25)] and mix[0][1] == tmp_path / "a.npy"
    s = spec_distill2.Shards(mix, 8, 0)
    assert s.seq == 8 and s.info["a"]["used"] == 6 and s.info["b"]["used"] == 2
    rows = torch.cat([s.batch(i, 2) for i in range(4)])
    assert rows.shape == (8, 8) and rows.dtype == torch.int64
    got = {tuple(r) for r in rows.tolist()}
    assert len(got) == 8  # no window twice
    assert sum(r[0] >= 1000 for r in got) == 2 and got <= {tuple(r) for r in np.concatenate([a, b]).tolist()}
    # same seed, same order; b runs out at 16 windows needed x 0.25 = 4, so 40 means repeats
    assert torch.equal(spec_distill2.Shards(mix, 8, 0).batch(1, 2), s.batch(1, 2))
    big = spec_distill2.Shards(mix, 40, 0)
    assert big.info["b"]["passes"] == 2.5 and len(big.picks) == 40
    assert spec_distill2.parse_mix("a", tmp_path)[0][2] == 1.0


def test_decontaminate(tmp_path):
    tok = tiny_tokenizer()
    eval_text = " ".join(PLAIN[100:119])
    grams = distill_data.ngrams(eval_text)
    assert len(grams) == 19 - 13 + 1
    assert distill_data.contaminated("x " + " ".join(PLAIN[103:117]).upper() + " y", grams)
    assert not distill_data.contaminated(" ".join(PLAIN[100:112]), grams)  # 12 words is not enough
    # 19 words + eos = one 20-token window per doc; the middle doc is the eval text
    docs = [" ".join(PLAIN[0:19]), eval_text, " ".join(PLAIN[200:219])]
    windows, used = distill_data.pack(docs, tok, 10 ** 6, seq=20, batch=2)
    assert windows.shape == (3, 20) and windows.dtype == np.uint32 and used == 3
    assert (windows[:, -1] == tok.eos_token_id).all()
    kept, dropped = distill_data.decontaminate(windows, tok, grams)
    assert dropped == 1 and np.array_equal(kept, windows[[0, 2]])
    windows, _ = distill_data.pack(docs, tok, 45, seq=20)
    assert windows.shape == (2, 20)
    # the eval sets: prompts file + J2 continuations + HumanEval
    prompts = tmp_path / "p.jsonl"
    prompts.write_text(json.dumps({"prompt": eval_text}) + "\n")
    j2 = tmp_path / "j2.json"
    j2.write_text(json.dumps({"prompts": [{"continuation": tok(" ".join(PLAIN[300:320]))["input_ids"]}]}))
    he = [{"prompt": " ".join(PLAIN[400:410]), "canonical_solution": " " + " ".join(PLAIN[410:420])}]
    grams, n = distill_data.eval_grams(tok, prompts, j2, he)
    assert n == 3 and len(grams) == 7 + 8 + 8
    assert distill_data.contaminated(" ".join(PLAIN[405:418]), grams)


def test_strip_gutenberg():
    text = ("Title: A Book\r\nAuthor: Some One\r\n\r\n*** START OF THE PROJECT GUTENBERG EBOOK A BOOK ***\r\n\r\n"
            "CHAPTER I\r\n\r\nIt was a dark\r\nand stormy night.\r\n\r\n\r\nThe end.\r\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK A BOOK ***\r\nlicense text")
    assert distill_data.book_header(text) == ("A Book", "Some One")
    assert distill_data.strip_gutenberg(text) == "CHAPTER I\n\nIt was a dark and stormy night.\n\nThe end."


def snapshot(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def moved(before, model):
    return {k for k, v in model.state_dict().items() if not torch.equal(before[k], v)}


def test_lm_head_trainable(dirs):
    target, draft, tok = models(dirs)
    vocab = len(tok)
    seq = make_input_ids(tok, 2, 24, "cpu")
    for head_lr in (None, 1e-3):
        d = copy.deepcopy(draft)
        cut = first_layers(d, 1)
        before = snapshot(d)
        trainer = spec_distill2.Trainer(cut, 20, 3e-3, 2, head_lr)
        assert len(trainer.opt.param_groups) == (2 if head_lr else 1)
        losses = [trainer.step(target, cut, seq, vocab, micro=2)[0] for _ in range(20)]
        assert losses[-1] < 0.8 * losses[0]
        want = {k for k in before if k.startswith("model.layers.0.") or k == "model.norm.weight"}
        assert moved(before, d) == want | ({"lm_head.weight"} if head_lr else set())
        assert all(torch.equal(m, p) for m, p in zip(trainer.master, trainer.params))
    # micro-batching gives the same loss and gradient norm as the whole batch
    outs = []
    for micro in (1, 2):
        cut = first_layers(copy.deepcopy(draft), 1)
        outs.append(spec_distill2.Trainer(cut, 5, 1e-3, 1, 1e-3).step(target, cut, seq, vocab, micro))
    assert outs[0] == pytest.approx(outs[1], rel=1e-4)


def test_checkpoint_roundtrip(dirs, tmp_path):
    target, draft, tok = models(dirs)
    seq = make_input_ids(tok, 2, 16, "cpu")
    cut = first_layers(draft, 1)
    trainer = spec_distill2.Trainer(cut, 3, 1e-2, 1, 1e-2)
    for _ in range(3):
        trainer.step(target, cut, seq, len(tok))
    for head in (True, False):
        path = tmp_path / f"kd_{head}.pt"
        spec_distill2.save_checkpoint(cut, path, 3, head)
        state = torch.load(path, weights_only=True)
        assert set(state) == {"layers", "norm", "step"} | ({"lm_head"} if head else set())
        fresh, _ = load_model("cpu", torch.float32, str(dirs["base"]), None)
        stock_head = fresh.lm_head.weight.clone()
        fcut = first_layers(fresh, 1)
        assert spec_distill2.load_checkpoint(fcut, path) == 3
        assert all(torch.equal(v, cut.model.layers.state_dict()[k]) for k, v in fcut.model.layers.state_dict().items())
        assert torch.equal(fcut.model.norm.weight, cut.model.norm.weight)
        assert torch.equal(fcut.lm_head.weight, cut.lm_head.weight if head else stock_head)
        assert not torch.equal(cut.lm_head.weight, stock_head)
        # the layers past the cut are the stock ones
        assert torch.equal(fresh.model.layers[1].mlp.up_proj.weight, draft.model.layers[1].mlp.up_proj.weight)


def fake_reference(res, domains):
    # J10 accept / J11 cost stand-ins with the 1B cuts
    names = ["1b_4", "1b_8", "1b_12", "1b_16"]
    acc = {"domains": {d: {n: {"alpha": a} for n, a in zip(names, [0.0, 0.01, 0.1, 0.8])} for d in domains}}
    (res / "spec_deep_accept_1.json").write_text(json.dumps(acc))
    cost = {"target_ms": 25.7, "verify_ms": {"2": 26.3, "5": 26.4},
            "cost": [{"draft": n, "level": "full", "c": c} for n, c in zip(names, [0.075, 0.12, 0.164, 0.208])],
            "rows": [{"draft": n, "gamma": g, "id": "a-00", "speedup": s * g / 2}
                     for n, s in [("1b_8", 0.9), ("1b_16", 1.4)] for g in (2, 4)]}
    (res / "spec_deep_cost_1.json").write_text(json.dumps(cost))


def test_cli_and_analysis(dirs, tmp_path):
    prompts, cont, _ = write_inputs(dirs, tmp_path)
    tok = tiny_tokenizer()
    ids = np.array(tok(" ".join(WORDS))["input_ids"], dtype=np.uint32)
    data = tmp_path / "data"
    data.mkdir()
    np.save(data / "web.npy", ids[:16 * 20].reshape(20, 16))
    np.save(data / "code.npy", ids[16 * 20:16 * 30].reshape(10, 16))
    common = ["--target", str(dirs["target"]), "--draft", str(dirs["base"]), "--device", "cpu", "--dtype", "float32",
              "--opt", "static,mask,slots", "--new", "10", "--context", "16", "--calls", "3", "--trials", "1",
              "--continuations", str(cont), "--prompts", str(prompts), "--levels", "eager", "--gammas", "1,2",
              "--e2e-per-domain", "1", "--data-dir", str(data)]
    res = tmp_path / "res"
    spec_distill2.main(["--layers", "1", "--data", "web:0.5,code:0.5", "--tokens", str(4 * 2 * 16), "--batch", "2",
                        "--micro", "2", "--train-lm-head", "--head-lr", "1e-3", "--lr", "1e-3", "--warmup", "1",
                        "--eval-every", "2", "--save-dir", str(tmp_path / "ckpt"), "--out-dir", str(res), *common])
    d = json.loads((res / "spec_distill2_local.json").read_text())
    assert d["name"] == "general" and d["draft"] == "1b_1_kd" and d["layers"] == 1
    assert [e["step"] for e in d["evals"]] == [0, 2, 4] and len(d["loss"]) == 4
    t = d["train"]
    assert t["steps"] == 4 and t["tokens"] == 128 and t["head_lr"] == 1e-3 and t["trained"].endswith("lm_head")
    assert t["data"]["web"]["used"] == t["data"]["code"]["used"] == 4
    rows = d["cost"]["rows"]
    assert len(rows) == 2 * 2 and all(r["tokens_match"] == 1.0 for r in rows)
    assert set(torch.load(tmp_path / "ckpt" / "kd_1layers.pt", weights_only=True)) == {"layers", "norm", "step",
                                                                                       "lm_head"}

    # analysis: fake 8- and 16-layer runs from the real one, plus J10 / J11 stand-ins
    for job, (name, layers, c) in enumerate([("general", 8, 0.12), ("general", 16, 0.21), ("code", 8, 0.12),
                                             ("fiction", 8, 0.12), ("general", 4, 0.075)]):
        f = dict(d, name=name, layers=layers, draft=f"1b_{layers}_kd")
        f["cost"] = dict(d["cost"], cost=[dict(d["cost"]["cost"][-1], c=c)])
        (res / f"spec_distill2_{100 + job}.json").write_text(json.dumps(f))
    fake_reference(res, list(d["evals"][0]["domains"]))
    figs = tmp_path / "figs"
    spec_distill2_analyze.main(["--results", str(res), "--figs", str(figs)])
    assert (figs / "d10_distill_frontier.png").exists() and (figs / "d11_domain_distill.png").exists()
    runs = spec_distill2_analyze.load_runs(res)
    assert ("general", 16, True) in runs and runs["general", 8, True]["job"] == "100"
    # nothing there: skips both
    empty = tmp_path / "empty"
    empty.mkdir()
    spec_distill2_analyze.main(["--results", str(empty), "--figs", str(empty / "figs")])
    assert not (empty / "figs").exists()
