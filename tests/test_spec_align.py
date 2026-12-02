import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import Olmo3ForCausalLM

sys.path.insert(0, str(Path(__file__).parents[1] / "hsa"))

import spec_align  # noqa: E402
import spec_align_analyze  # noqa: E402
import spec_distill  # noqa: E402
from olmo_bench.draft_variants import first_layers  # noqa: E402
from olmo_bench.model import load_model  # noqa: E402
from olmo_bench.workload import TEXT_FILE, greedy_generate, make_input_ids  # noqa: E402
from tests.conftest import tiny_config, tiny_tokenizer  # noqa: E402
from tests.test_speculative import tiny_draft  # noqa: E402

NEW = 10


@pytest.fixture(autouse=True)
def no_job(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    # tiny target, a 2-layer "base" draft and a differently seeded "instruct" draft with the same vocab
    torch.manual_seed(0)
    tok = tiny_tokenizer()
    cfg = tiny_config(len(tok))
    cfg.sliding_window = 128
    out = {}
    for name, model in [("target", Olmo3ForCausalLM(cfg).eval()), ("base", tiny_draft(len(tok), pad=16)),
                        ("instruct", tiny_draft(len(tok), pad=16, seed=2))]:
        out[name] = tmp_path_factory.mktemp(name)
        model.save_pretrained(out[name])
        tok.save_pretrained(out[name])
    return out


def test_kd_step_reduces_kl(dirs):
    target, tok = load_model("cpu", torch.float32, str(dirs["target"]), None)
    draft, _ = load_model("cpu", torch.float32, str(dirs["base"]), None)
    vocab = len(tok)
    cut = first_layers(draft, 1)
    frozen = {k: v.clone() for k, v in draft.state_dict().items()}
    seq = make_input_ids(tok, 2, 24, "cpu")
    with torch.no_grad():
        before = spec_distill.kd_loss(target, cut, seq, vocab).item()
    trainer = spec_distill.Trainer(cut, 30, 3e-3, 2)
    losses = [trainer.step(target, cut, seq, vocab)[0] for _ in range(30)]
    assert losses[0] == pytest.approx(before, rel=1e-5)
    assert losses[-1] < 0.8 * before and losses[-1] < min(losses[:5])
    # only layer 0 and the final norm moved; the master copy is what the model holds
    after = draft.state_dict()
    for k, v in frozen.items():
        moved = not torch.equal(v, after[k])
        assert moved == (k.startswith("model.layers.0.") or k == "model.norm.weight"), k
    assert all(torch.equal(m, p) for m, p in zip(trainer.master, trainer.params))
    assert spec_distill.lr_scale(0, 100, 10) == pytest.approx(0.1) and spec_distill.lr_scale(9, 100, 10) == 1
    assert spec_distill.lr_scale(100, 100, 10) == pytest.approx(0.1)


def test_split_has_no_overlap():
    train = [json.loads(x) for x in spec_distill.TRAIN_FILE.read_text().splitlines()]
    evals = [json.loads(x) for x in spec_distill.EVAL_FILE.read_text().splitlines()]
    tp, ep = {r["prompt"] for r in train}, {r["prompt"] for r in evals}
    assert len(tp) == len(train) == 7 * spec_distill.PER_DOMAIN + spec_distill.PROSE
    assert not tp & ep
    # no eval text inside a training prompt (the eval fiction is all of the Sherlock story)
    assert not any(e[-200:] in t for e in ep for t in tp)
    assert not any("Bohemia" in t or "Holmes" in t for t in tp)
    assert {r["domain"] for r in train} == {r["domain"] for r in evals} - {"fiction"} | {"prose"}
    # the builder skips eval prompts and keeps file order
    from make_prompts import MT_BENCH, SPEC, qa
    cats = MT_BENCH + [cat for cat, _ in SPEC.values()]
    qs = [{"category": c, "turns": [f"{c} {i}\nwhy"]} for c in cats for i in range(10)]
    he = [{"task_id": f"HE/{i}", "prompt": f"def f{i}():"} for i in range(5)]
    rows = spec_distill.train_prompts(qs, he, " ".join(["w"] * 400), [qa("qa 0\nwhy"), "def f1():"], 3, 2)
    by = {}
    for r in rows:
        by.setdefault(r["domain"], []).append(r["prompt"])
    assert by["qa"] == [qa(f"qa {i}\nwhy") for i in (1, 2, 3)]
    assert by["code"] == ["def f0():", "def f2():", "def f3():"] and len(by["prose"]) == 2
    assert len(by) == 8 and all(len(v) == 3 for k, v in by.items() if k != "prose")


def test_make_groups():
    tok = tiny_tokenizer()
    words = TEXT_FILE.read_text().split()
    rows = [{"domain": d, "prompt": " ".join(words[i:i + n])} for d in ("a", "b") for i, n in
            [(0, 5), (10, 9), (20, 30), (40, 7), (50, 3)]]
    groups = spec_distill.make_groups(rows, tok, 2, 8)
    assert [d for d, _ in groups] == ["a", "a", "b", "b"]
    for _, g in groups:
        assert len(g) == 2 and len(g[0]) == len(g[1]) <= 8
    # shortest two of a: 3 and 5 words, cut to 3 keeping the end
    assert groups[0][1][1] == tok(" ".join(words[0:5]))["input_ids"][-3:]


def write_inputs(dirs, tmp_path):
    words = TEXT_FILE.read_text().split()
    evals = [{"id": f"{d}-{i}", "domain": d, "source": "test", "prompt": " ".join(words[s + 7 * i:s + 7 * i + 10 + 3 * i])}
             for d, s in [("prose", 0), ("other", 300)] for i in range(2)]
    prompts = tmp_path / "eval.jsonl"
    prompts.write_text("".join(json.dumps(r) + "\n" for r in evals))
    target, tok = load_model("cpu", torch.float32, str(dirs["target"]), None)
    rows = []
    for r in evals:
        ids = tok(r["prompt"], return_tensors="pt")["input_ids"]
        rows.append({**r, "prompt_len": ids.shape[1],
                     "continuation": greedy_generate(target, ids, 16)[0, ids.shape[1]:].tolist()})
    cont = tmp_path / "j2.json"
    cont.write_text(json.dumps({"prompts": rows, "domains": {"all": {"alpha": 0.5}, "prose": {"alpha": 0.6}}}))
    train = [{"id": f"t-{d}-{i}", "domain": d, "source": "test", "prompt": " ".join(words[s + 11 * i:s + 11 * i + 8 + i])}
             for d, s in [("prose", 600), ("code", 900)] for i in range(4)]
    tp = tmp_path / "train.jsonl"
    tp.write_text("".join(json.dumps(r) + "\n" for r in train))
    return prompts, cont, tp


def test_cli_and_analysis(dirs, tmp_path):
    prompts, cont, train = write_inputs(dirs, tmp_path)
    common = ["--target", str(dirs["target"]), "--draft", str(dirs["base"]), "--device", "cpu", "--dtype", "float32",
              "--opt", "static,mask,slots", "--new", str(NEW), "--context", "16", "--calls", "3", "--trials", "1",
              "--out-dir", str(tmp_path)]
    spec_align.main(["--instruct", str(dirs["instruct"]), "--continuations", str(cont), "--prompts", str(prompts),
                     "--level", "eager", *common])
    align = json.loads((tmp_path / "spec_align_local.json").read_text())
    assert set(align["accept"]["domains"]) == {"prose", "other", "all"}
    assert set(align["accept"]["domains"]["all"]) == {"base", "instruct"}
    rows = align["cost"]["rows"]
    assert len(rows) == 2 * 2 * 2 and {r["gamma"] for r in rows} == {2, 4}
    assert all(r["tokens_match"] == 1.0 for r in rows)

    spec_distill.main(["train", "--continuations", str(cont), "--prompts", str(prompts), "--train-prompts", str(train),
                       "--layers", "1", "--group", "2", "--seq", "40", "--new-train", "12", "--steps", "6",
                       "--eval-every", "3", "--lr", "1e-3", "--warmup", "2", "--levels", "eager", "--gammas", "1,2",
                       "--save-dir", str(tmp_path / "ckpt"), *common])
    dist = json.loads((tmp_path / "spec_distill_local.json").read_text())
    assert [e["step"] for e in dist["evals"]] == [0, 3, 6] and len(dist["loss"]) == 6
    assert dist["train"]["groups"] == 4 and all(n <= 40 for n in dist["train"]["seq_lens"])
    assert set(dist["matches"]) == {"0", "final"} and len(dist["matches"]["final"]) == 4
    assert all(r["tokens_match"] == 1.0 for r in dist["cost"]["rows"])
    ckpt = torch.load(tmp_path / "ckpt" / "kd_1layers.pt")
    assert set(ckpt) == {"layers", "norm", "step"}

    figs = tmp_path / "figs"
    spec_align_analyze.main(["--results", str(tmp_path), "--figs", str(figs), "--j2", str(cont)])
    assert (figs / "d7_alignment.png").exists() and (figs / "d8_distill.png").exists()
    # nothing there: skips both
    empty = tmp_path / "empty"
    empty.mkdir()
    spec_align_analyze.main(["--results", str(empty), "--figs", str(empty / "figs"), "--j2", str(empty / "none.json")])
    assert not (empty / "figs").exists()
