import csv
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "hsa"))

import spec_accept  # noqa: E402
import spec_bench  # noqa: E402
import spec_cost  # noqa: E402
import spec_prof  # noqa: E402
from olmo_bench.workload import TEXT_FILE  # noqa: E402
from profiling.test_profiling import write_ncu  # noqa: E402
from tests.conftest import tiny_tokenizer  # noqa: E402
from tests.test_speculative import tiny_draft  # noqa: E402


@pytest.fixture(autouse=True)
def no_job(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)


@pytest.fixture(scope="module")
def draft_dir(tmp_path_factory):
    tok = tiny_tokenizer()
    path = tmp_path_factory.mktemp("draft")
    tiny_draft(len(tok), pad=16).save_pretrained(path)
    tok.save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def prompts(tmp_path_factory):
    # 2 domains x 3 prompts of different lengths, cut from the test passage
    words = TEXT_FILE.read_text().split()
    path = tmp_path_factory.mktemp("prompts") / "p.jsonl"
    rows = [{"id": f"{d}-{i}", "domain": d, "source": "test", "prompt": " ".join(words[s:s + 12 + 5 * i])}
            for d, s in [("prose", 0), ("other", 300)] for i in range(3)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_lockstep():
    a = [True, True, True, False, True, True, True, True]
    b = [True, True, False, True, True, True, True, True]
    assert spec_accept.lockstep([a], 3) == [2, 3]
    # together: at 1 min(2, 1); at 3 a is wrong right away; at 4 both get 3
    assert spec_accept.lockstep([a, b], 3) == [1, 0, 3]
    assert spec_accept.by_position([0, 1, 3, 3], 3) == [0.75, 2 / 3, 1.0]


def test_load_prompts(prompts):
    assert len(spec_accept.load_prompts(prompts)) == 6
    rows = spec_accept.load_prompts(prompts, per_domain=2)
    assert [r["id"] for r in rows] == ["prose-0", "prose-1", "other-0", "other-1"]
    rows = spec_accept.load_prompts(prompts, per_domain=2, start=1)
    assert [r["id"] for r in rows] == ["prose-1", "prose-2", "other-1", "other-2"]


@pytest.mark.parametrize("self_draft", [True, False])
def test_spec_accept_prompts(tiny_dir, draft_dir, prompts, tmp_path, self_draft):
    draft = tiny_dir if self_draft else draft_dir
    spec_accept.main(["--target", str(tiny_dir), "--draft", str(draft), "--device", "cpu", "--dtype", "float32",
                      "--new-tokens", "16", "--prompts", str(prompts), "--opt", "static,mask,slots",
                      "--out-dir", str(tmp_path)])
    res = json.loads((tmp_path / "spec_accept_local.json").read_text())
    assert set(res["domains"]) == {"prose", "other", "all"}
    assert len(res["prompts"]) == 6 and all(len(r["draft_matches"]) == 16 for r in res["prompts"])
    for d in res["domains"].values():
        assert len(d["draft_tokens_per_round"]) == 8 and len(d["by_position"]) == 8
        assert all(0 <= x <= 1 for x in d["by_position"])
    batches = {(r["order"], r["batch"]) for r in res["lockstep"]}
    assert batches == {("same_domain", 2), ("mixed", 2)}
    if self_draft:
        assert res["domains"]["all"]["alpha"] == 1.0
        assert res["domains"]["all"]["draft_tokens_per_round"][0] == 15 / 8
        assert all(r["tokens_per_round"] == r["solo_tokens_per_round"] for r in res["lockstep"])
    assert all(r["tokens_per_round"] >= 1 for r in res["lockstep"])


def bench(tiny_dir, draft_dir, tmp_path, *extra):
    spec_bench.main(["--target", str(tiny_dir), "--draft", str(draft_dir), "--opt", "static,mask,slots",
                     "--gammas", "1,3", "--device", "cpu", "--dtype", "float32", "--repeats", "1",
                     "--draft-steps", "4", "--new", "12", "--fake-energy", "--out-dir", str(tmp_path), *extra])
    tag = extra[extra.index("--tag") + 1]
    return json.loads((tmp_path / f"spec_bench_local_{tag}.json").read_text())


def test_spec_bench_prompts(tiny_dir, draft_dir, prompts, tmp_path):
    res = bench(tiny_dir, draft_dir, tmp_path, "--prompts", str(prompts), "--per-domain", "2",
                "--draft-level", "eager", "--tag", "m")
    rows = res["rows"]
    assert len(rows) == 2 * 4 and {r["gamma"] for r in rows} == {1, 3}
    assert all(r["tokens_match"] == 1.0 and r["level"] == "eager" for r in rows)
    assert [(d["level"], d["batch"]) for d in res["draft_step_ms"]] == [("eager", 1)]
    assert [(v["batch"], v["gamma"]) for v in res["verify_ms"]] == [(1, 1), (1, 3)]
    assert len(res["baseline"]) == 4
    for r in rows:
        assert r["catchups"] == r["accepted"].count(r["gamma"])
        assert r["model_catchup_tpot_ms"] >= r["model_tpot_ms"]
        assert r["decode_j_per_token"] > 0 and r["prefill_j"] > 0


def test_spec_bench_offset_ids(tiny_dir, draft_dir, prompts, tmp_path):
    res = bench(tiny_dir, draft_dir, tmp_path, "--prompts", str(prompts), "--per-domain", "1", "--prompt-offset", "2",
                "--draft-level", "eager", "--tag", "off")
    assert [r["id"] for r in res["rows"]] == ["prose-2", "other-2"] * 2
    assert all("margins" not in r for r in res["rows"]) and all("top2" not in b for b in res["baseline"])
    res = bench(tiny_dir, draft_dir, tmp_path, "--prompts", str(prompts), "--prompt-ids", "other-1,prose-0",
                "--draft-level", "eager", "--tag", "ids")
    assert [r["id"] for r in res["rows"]] == ["prose-0", "other-1"] * 2


@pytest.mark.parametrize("kind", ["model", "oracle"])
def test_spec_bench_log_margins(tiny_dir, draft_dir, prompts, tmp_path, kind):
    res = bench(tiny_dir, draft_dir, tmp_path, "--prompts", str(prompts), "--prompt-ids", "prose-2",
                "--draft-kind", kind, "--alpha", "0.5", "--draft-level", "eager", "--log-margins", "--tag", "tie")
    assert all("top2" not in b for b in res["baseline"])
    for r in res["rows"]:
        m = r["margins"]
        assert m["first_divergence"] is None and r["tokens_match"] == 1.0
        assert len(m["plain_gap"]) == len(m["verify_gap"]) == 12
        assert m["plain_gap"][0] is None and m["verify_gap"][0] is None
        # same tokens on CPU float32, so the 1-row and k-row gaps agree closely
        for p, v in zip(m["plain_gap"][1:], m["verify_gap"][1:]):
            assert p >= 0 and v == pytest.approx(p, abs=1e-3)


def test_near_tie():
    plain = [None, (5.0, 1.0, 7, 8), (3.0, 2.9, 4, 9)]
    verify = [None, (5.01, 1.0, 7, 8), (3.0, 2.95, 9, 4)]
    m = spec_bench.near_tie([1, 7, 4], [1, 7, 9], plain, verify)
    assert m["first_divergence"] == 2 and m["plain_token"] == 4 and m["spec_token"] == 9
    assert m["top1_differs"] and m["swapped"]
    assert m["plain_div_gap"] == pytest.approx(0.1) and m["verify_div_gap"] == pytest.approx(0.05)
    assert m["plain_gap_rank"] == 0 and m["median_top1_shift"] == pytest.approx(0.01)
    assert spec_bench.verify_top2([(10, [plain[1], plain[2]]), (11, [verify[2], verify[1]])], 10, 3) == [
        None, plain[1], verify[2]]


def test_spec_bench_lookup_oracle(tiny_dir, draft_dir, prompts, tmp_path):
    res = bench(tiny_dir, draft_dir, tmp_path, "--prompts", str(prompts), "--per-domain", "1",
                "--draft-kind", "lookup", "--tag", "lookup")
    assert all(r["tokens_match"] == 1.0 and r["level"] is None and r["catchups"] == 0 for r in res["rows"])
    res = bench(tiny_dir, draft_dir, tmp_path, "--prompts", str(prompts), "--per-domain", "1",
                "--draft-kind", "oracle", "--draft-level", "eager", "--alpha", "0,1", "--tag", "oracle")
    rows = res["rows"]
    assert all(r["tokens_match"] == 1.0 for r in rows)
    assert all(r["accept_rate"] == 0 for r in rows if r["alpha"] == 0)
    # all right except where the last round runs past the end of the continuation
    assert all(r["accept_rate"] > 0.6 for r in rows if r["alpha"] == 1)


def test_spec_bench_batch_and_draft_ctx(tiny_dir, draft_dir, prompts, tmp_path):
    res = bench(tiny_dir, draft_dir, tmp_path, "--prompts", str(prompts), "--batch", "1,2",
                "--draft-level", "eager", "--tag", "b2")
    rows = res["rows"]
    assert [r["batch"] for r in rows] == [1] * 6 * 2 + [2] * 3 * 2
    assert all(r["tokens_match"] == 1.0 for r in rows)
    assert rows[-1]["id"] == "other-1+other-2"
    assert all(r["accept_rate"] <= r["row_accept_rate"] for r in rows)
    res = bench(tiny_dir, draft_dir, tmp_path, "--prompt", "40", "--draft-ctx", "8", "--draft-level", "eager",
                "--tag", "ctx")
    assert all(r["draft_ctx"] == 8 and r["tokens_match"] == 1.0 for r in res["rows"])


def test_spec_cost_cpu(tiny_dir, draft_dir, tmp_path):
    spec_cost.main(["--target", str(tiny_dir), "--draft", str(draft_dir), "--opt", "static,mask,slots",
                    "--levels", "eager", "--batches", "1,2", "--contexts", "16,40", "--rows", "1,2,3",
                    "--calls", "3", "--trials", "2", "--energy-rows", "2", "--energy-context", "16",
                    "--min-seconds", "0.05", "--idle-seconds", "0.01", "--energy-trials", "1", "--fake-energy",
                    "--device", "cpu", "--dtype", "float32", "--out-dir", str(tmp_path)])
    res = json.loads((tmp_path / "spec_cost_local.json").read_text())
    phases = [r["phase"] for r in res["timing"]]
    assert phases.count("target") == 4 and phases.count("verify") == 12 and phases.count("draft") == 4
    assert all(len(r["trial_ms"]) == 2 and r["median_ms"] > 0 for r in res["timing"])
    assert [(e["phase"], e.get("k"), e.get("level")) for e in res["energy"]] == [
        ("target", None, None), ("verify", 2, None), ("draft", None, "eager")]
    assert all(abs(e["avg_w"] - 100) < 1 for e in res["energy"])


def test_spec_prof_ncu_summary(tmp_path):
    write_ncu(tmp_path / "raw.csv", ["ampere_bf16_gemv", "void rmsnorm_kernel"])
    write_ncu(tmp_path / "nvtx.csv", ["draft_eager:layer8/ampere_bf16_gemv",
                                      "draft_eager:layer8/void rmsnorm_kernel"])
    rows, summary = spec_prof.ncu_summary(tmp_path / "raw.csv", tmp_path / "nvtx.csv", tmp_path)
    assert [r["range"] for r in rows] == ["draft_eager:layer8"] * 2
    assert rows[0]["duration_us"] == 4.0 and rows[0]["grid"] == 32 and rows[0]["tensor_pct"] is None
    (s,) = summary
    assert s["kernels"] == 2 and s["duration_us"] == 20.0
    # dram % (column 18) is 79.9 and 90.0, weighted by 4 and 16 us
    assert s["dram_pct"] == pytest.approx((79.9 * 4 + 90.0 * 16) / 20, abs=0.01)
    assert (tmp_path / "spec_ncu_ranges.csv").exists()


def test_spec_prof_nsys_summary(tmp_path):
    path = tmp_path / "n.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Name", "Projected Start (ns)", "Projected Duration (ns)"])
        # two rounds of gamma 2 at the graph level: draft, draft, verify, gap
        t = 0
        for _ in range(2):
            for name, d in [("draft", 7000), ("draft", 7000), ("verify", 27000)]:
                w.writerow([f":decode_b1_graph_{name}", t, d])
                t += d + 100
            t += 900
        w.writerow([":spec_graph", 0, t])
    (row,) = spec_prof.nsys_summary(path, tmp_path)
    assert row["level"] == "graph" and row["rounds"] == 2 and row["draft_steps"] == 4
    assert row["median_draft_us"] == 7.0 and row["median_verify_us"] == 27.0 and row["median_gap_us"] == 1.0
    assert "median_round_busy_pct" not in row

    # kernel trace: a graph replay per range (busy for all but the first and last 100 ns), plus a 50 ns copy
    # in each gap
    kern = tmp_path / "k.csv"
    with open(path, newline="") as f:
        ranges = [r for r in csv.DictReader(f) if r["Name"].startswith(":decode")]
    with open(kern, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Start (ns)", "Duration (ns)", "Name"])
        for r in ranges:
            s, d = int(r["Projected Start (ns)"]), int(r["Projected Duration (ns)"])
            w.writerow([s + 100, d - 200, "kernel"])
            if r["Name"].endswith("verify"):
                w.writerow([s + d + 300, 50, "copy"])
    (row,) = spec_prof.nsys_summary(path, tmp_path, kern)
    assert row["median_draft_us"] == 7.0 and row["median_gap_us"] == 1.0
    detail = spec_prof.round_rows(
        [(r["Name"][1:], int(r["Projected Start (ns)"]), int(r["Projected Start (ns)"]) + int(r["Projected Duration (ns)"]))
         for r in ranges], kern)
    assert [(d["round"], d["draft_steps"], d["gap_us"]) for d in detail] == [(0, 2, None), (1, 2, 1.0)]
    assert detail[0]["draft_us"] == 14.0 and detail[0]["verify_us"] == 27.0 and detail[0]["span_us"] == 41.2
    # round 1 spans the 1 us gap, 2 drafts, 2 gaps of 100 ns and the verify; busy = 3 kernels + the copy
    assert detail[1]["span_us"] == 42.2 and detail[1]["busy_us"] == pytest.approx(40.45, abs=0.05)
    assert row["median_round_span_us"] == pytest.approx(41.7) and row["median_round_gap_us"] == 1.0
    assert (tmp_path / "spec_nsys_round_detail.csv").exists()
