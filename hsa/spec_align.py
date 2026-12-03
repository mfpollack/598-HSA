import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from olmo_bench.benchmark import apply_opts, parse_opts
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.speculative import DRAFT_LEVELS, apply_draft_opts
from spec_accept import APE_OPTS, DRAFT_ID
from spec_deep import accept_main, cost_main

# Experiment A: does training similarity drive acceptance? OLMo 2 1B base vs OLMo 2 1B Instruct as the draft
# (same size, cost and tokenizer). Raw text prompts for both, no chat template.
#   1. teacher-forced acceptance of both drafts on J2's 120 continuations (spec_deep accept)
#   2. step cost of both at --level and end to end at --gammas on --per-domain prompts per domain (spec_deep cost)

INSTRUCT_ID = "allenai/OLMo-2-0425-1B-Instruct"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--target", default=MODEL_ID)
    p.add_argument("--draft", default=DRAFT_ID)
    p.add_argument("--instruct", default=INSTRUCT_ID)
    p.add_argument("--opt", default=APE_OPTS, help="target opts")
    p.add_argument("--continuations", required=True, help="J2's spec_accept json")
    p.add_argument("--prompts", required=True, help="jsonl prompt file for the end-to-end runs")
    p.add_argument("--per-domain", type=int, default=1, help="end-to-end prompts per domain")
    p.add_argument("--level", default="full", help="draft level")
    p.add_argument("--gammas", default="2,4")
    p.add_argument("--new", type=int, default=128)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--calls", type=int, default=30)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--tag", help="added to the output name")
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    args = p.parse_args(argv)

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    t0 = time.perf_counter()
    target, tok = load_model(args.device, dtype, args.target, REVISION if args.target == MODEL_ID else None)
    base, base_tok = load_model(args.device, dtype, args.draft, None)
    inst, inst_tok = load_model(args.device, dtype, args.instruct, None)
    assert inst_tok.get_vocab() == base_tok.get_vocab(), "instruct tokenizer differs from the base 1B's"
    assert inst.config.vocab_size == base.config.vocab_size >= target.config.vocab_size
    for m in (base, inst):
        for layer in m.model.layers:
            layer.self_attn.sliding_window = None
    apply_opts(target, parse_opts(args.opt))
    n = base.config.num_hidden_layers
    drafts = {"base": ("trunc", n, base), "instruct": ("trunc", n, inst)}
    print(f"loaded in {time.perf_counter() - t0:.0f} s", flush=True)

    acc = accept_main(SimpleNamespace(continuations=args.continuations, per_domain=None),
                      target, base, tok, device, drafts)
    # cost_main patches only the draft it is given (instruct); patch the base the same way first
    apply_draft_opts(base, parse_opts(DRAFT_LEVELS[args.level]))
    cost = cost_main(SimpleNamespace(opt=args.opt, gammas=args.gammas, levels=args.level, context=args.context,
                                     calls=args.calls, trials=args.trials, prompts=args.prompts,
                                     per_domain=args.per_domain, new=args.new, e2e_drafts=None),
                     target, inst, tok, device, drafts)

    job = os.environ.get("SLURM_JOB_ID", "local")
    res = {"accept": acc, "cost": cost}
    res["meta"] = {k: v for k, v in vars(args).items() if k != "out_dir"} | {
        "job": job, "total_s": time.perf_counter() - t0,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"spec_align_{job}{'_' + args.tag if args.tag else ''}.json"
    path.write_text(json.dumps(res))
    print(f"wrote {path} ({res['meta']['total_s']:.0f} s total)")


if __name__ == "__main__":
    main()
