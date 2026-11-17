import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import energy  # noqa: E402
import spec_accept  # noqa: E402
from tests.conftest import tiny_config, tiny_tokenizer  # noqa: E402
from transformers import Olmo3ForCausalLM  # noqa: E402


def tiny_model(path, seed):
    torch.manual_seed(seed)
    tok = tiny_tokenizer()
    Olmo3ForCausalLM(tiny_config(len(tok))).eval().save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def test_simulate():
    cont = list(range(10))
    matches = [True, True, True, False, True, True, True, True, False, True]
    sim = spec_accept.simulate(cont, spec_accept.draft_proposer(matches, cont), 3)
    # rounds start at 1: accept 1,2 then fix 3; accept 4,5,6 then bonus 7; reject 8; accept 9
    assert sim["rounds"] == 4 and sim["tokens"] == 9 and sim["accepted"] == 6


def test_ngram():
    assert spec_accept.ngram_proposal([5, 6, 7, 8, 9, 5, 6, 7], 3) == [8, 9, 5]
    assert spec_accept.ngram_proposal([1, 2, 3, 2, 4, 1, 2], 2) == [3, 2]
    assert spec_accept.ngram_proposal([1, 2, 3, 4], 2) == []


def test_spec_accept_self_draft(tmp_path):
    target = tiny_model(tmp_path / "t", 0)
    spec_accept.main(["--target", target, "--draft", target, "--device", "cpu", "--dtype", "float32",
                      "--new-tokens", "16", "--out-dir", str(tmp_path)])
    res = json.loads((tmp_path / "spec_accept_local.json").read_text())
    # a draft identical to the target agrees everywhere
    assert all(s["draft_alpha"] == 1.0 for s in res["sets"].values())
    assert res["table"][0]["draft_tok_per_round"] == 15 / 8


def test_spec_accept(tmp_path):
    spec_accept.main(["--target", tiny_model(tmp_path / "t", 0), "--draft", tiny_model(tmp_path / "d", 1),
                      "--device", "cpu", "--dtype", "float32", "--new-tokens", "16", "--out-dir", str(tmp_path)])
    rows = json.loads((tmp_path / "spec_accept_local.json").read_text())["table"]
    assert len(rows) == 3 * 8
    assert (tmp_path / "spec_accept_local.csv").exists()


def test_energy(tmp_path):
    energy.main(["--model", tiny_model(tmp_path / "t", 0), "--opt", "baseline", "static", "--device", "cpu",
                 "--dtype", "float32", "--fake-energy", "--trials", "2", "--min-seconds", "0.2",
                 "--idle-seconds", "0.1", "--out-dir", str(tmp_path)])
    res = json.loads((tmp_path / "energy_local.json").read_text())
    assert len(res["results"]) == 6
    for r in res["results"]:
        assert abs(r["median"]["avg_w"] - 100) < 1
        assert all(t["time_s"] >= 0.2 for t in r["trials"])
