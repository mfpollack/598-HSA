import argparse
import gzip
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from olmo_bench.benchmark import apply_opts, make_runner, parse_opts, setup_runner
from olmo_bench.draft_variants import first_layers
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.workload import LONG_TEXT_FILE
from spec_accept import APE_OPTS, DRAFT_ID
from spec_deep import cost_main, draft_summary, free, tf_logits

# Experiment B: distill the target into the 1B cut to its first 8 layers (KL to the target's next-token
# distribution, T = 1, on target-generated text), then measure acceptance / cost / speedup like J10-J11.
#   prompts  (Mac, needs the make_prompts cache) writes data/distill_prompts.jsonl: Spec-Bench and HumanEval
#            prompts that make_prompts.py did NOT pick for the eval set, plus windows of long_prompt.txt
#   train    (GPU) the 7B greedy-generates continuations of those prompts, the cut is trained on them, and
#            acceptance on J2's 120 eval continuations is measured every --eval-every steps

HERE = Path(__file__).parent
TRAIN_FILE = HERE / "data" / "distill_prompts.jsonl"
EVAL_FILE = HERE / "data" / "spec_prompts.jsonl"
PER_DOMAIN = 48
PROSE = 32
PROSE_WORDS = 250


def train_prompts(questions, humaneval, long_text, eval_prompts, n=PER_DOMAIN, n_prose=PROSE):
    # same templates and order as make_prompts.py, skipping every prompt that is in the eval set
    from make_prompts import MAX_WORDS, MT_BENCH, SPEC, conversation
    seen = set(eval_prompts)
    by_cat = defaultdict(list)
    for r in questions:
        by_cat[r["category"]].append(r["turns"][0])
    src = "Spec-Bench question.jsonl"
    cands = {"conversation": [(f"{src} (MT-bench)", conversation(by_cat[c][i]))
                              for i in range(10) for c in MT_BENCH]}
    for name, (cat, template) in SPEC.items():
        cands[name] = [(f"{src} ({cat})", template(t)) for t in by_cat[cat]]
    cands["code"] = [(f"HumanEval {r['task_id']}", r["prompt"]) for r in humaneval]
    rows = []
    for name, items in cands.items():
        keep = [(s, p) for s, p in items if p not in seen and len(p.split()) <= MAX_WORDS][:n]
        assert len(keep) == n, (name, len(keep))
        rows += [{"id": f"train-{name}-{i:02d}", "domain": name, "source": s, "prompt": p}
                 for i, (s, p) in enumerate(keep)]
    words = long_text.split()
    step = (len(words) - PROSE_WORDS) / (n_prose - 1)
    for i in range(n_prose):
        start = round(i * step)
        rows.append({"id": f"train-prose-{i:02d}", "domain": "prose",
                     "source": f"{LONG_TEXT_FILE.name} words {start}-{start + PROSE_WORDS}",
                     "prompt": " ".join(words[start:start + PROSE_WORDS])})
    return rows


def prompts_main(args):
    from make_prompts import HE_URL, SPEC_URL, fetch
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    questions = [json.loads(x) for x in fetch(SPEC_URL, cache).read_text().splitlines() if x.strip()]
    with gzip.open(fetch(HE_URL, cache), "rt") as f:
        humaneval = [json.loads(x) for x in f if x.strip()]
    evals = [json.loads(x)["prompt"] for x in EVAL_FILE.read_text().splitlines() if x.strip()]
    rows = train_prompts(questions, humaneval, LONG_TEXT_FILE.read_text(), evals)
    TRAIN_FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"wrote {len(rows)} prompts to {TRAIN_FILE}")


def make_groups(rows, tok, size, max_prompt):
    # prompts of one domain sorted by token length, in groups of `size` cut to the group's shortest
    # prompt (keeping the end, so the template suffix stays). Partial groups are dropped.
    groups = []
    for d in dict.fromkeys(r["domain"] for r in rows):
        ids = sorted((tok(r["prompt"])["input_ids"][-max_prompt:] for r in rows if r["domain"] == d), key=len)
        for i in range(0, len(ids) - size + 1, size):
            n = min(len(x) for x in ids[i:i + size])
            groups.append((d, [x[-n:] for x in ids[i:i + size]]))
    return groups


@torch.no_grad()
def generate(target, opts, groups, new, device):
    runner = make_runner(target, opts, len(groups[0][1]), max(len(g[0]) for _, g in groups) + new)
    setup_runner(runner, torch.tensor(groups[0][1], device=device))
    out = [(d, runner.greedy_generate(torch.tensor(g, device=device), new).cpu()) for d, g in groups]
    del runner
    free(device)
    return out


def kd_loss(target, model, seq, vocab):
    # mean over positions of KL(p_target || q_draft), temperature 1
    with torch.no_grad():
        logp = target(input_ids=seq, use_cache=False).logits[..., :vocab].float().log_softmax(-1)
    logq = model(input_ids=seq, use_cache=False).logits[..., :vocab].float().log_softmax(-1)
    return F.kl_div(logq.flatten(0, 1), logp.flatten(0, 1), log_target=True, reduction="batchmean")


class Trainer:
    # trains the cut's layers and final norm; the model keeps its own dtype (bf16 on the GPU), AdamW
    # updates an fp32 copy that is written back after each step. Embeddings and lm_head stay frozen.
    def __init__(self, model, steps, lr, warmup):
        model.requires_grad_(False)
        self.params = list(model.model.layers.parameters()) + list(model.model.norm.parameters())
        for p in self.params:
            p.requires_grad_(True)
        self.master = [p.detach().float().clone() for p in self.params]
        self.opt = torch.optim.AdamW(self.master, lr=lr, weight_decay=0.0)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: lr_scale(s, steps, warmup))

    def step(self, target, model, seq, vocab):
        loss = kd_loss(target, model, seq, vocab)
        loss.backward()
        for m, p in zip(self.master, self.params):
            m.grad = p.grad.float()
            p.grad = None
        norm = torch.nn.utils.clip_grad_norm_(self.master, 1.0)
        self.opt.step()
        self.sched.step()
        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for m, p in zip(self.master, self.params):
                p.copy_(m)
        return loss.item(), norm.item()


def lr_scale(step, steps, warmup):
    # linear warmup, then cosine down to 0.1
    if step < warmup:
        return (step + 1) / warmup
    return 0.1 + 0.45 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def load_eval(path, tok, per_domain=None):
    rows, count = [], {}
    for r in json.loads(Path(path).read_text())["prompts"]:
        count[r["domain"]] = count.get(r["domain"], 0) + 1
        if per_domain and count[r["domain"]] > per_domain:
            continue
        ids = tok(r["prompt"])["input_ids"]
        assert len(ids) == r["prompt_len"], r["id"]
        rows.append({"id": r["id"], "domain": r["domain"], "ids": ids, "continuation": r["continuation"]})
    return rows


def evaluate(model, rows, vocab, device):
    # teacher-forced greedy acceptance on the eval continuations, alpha and E(gamma) per domain
    out = []
    for r in rows:
        seq = torch.tensor([r["ids"] + r["continuation"]], device=device)
        guess = tf_logits(model, seq, len(r["ids"]), vocab).argmax(-1)
        match = (guess == torch.tensor(r["continuation"], device=device)).int().tolist()
        out.append({"id": r["id"], "domain": r["domain"], "continuation": r["continuation"],
                    "drafts": {"kd": {"match": match}}})
    domains = {d: draft_summary([r for r in out if r["domain"] == d], ["kd"])["kd"]
               for d in dict.fromkeys(r["domain"] for r in out)}
    domains["all"] = draft_summary(out, ["kd"])["kd"]
    return domains, {r["id"]: r["drafts"]["kd"]["match"] for r in out}


def train_main(args):
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    t0 = time.perf_counter()
    target, tok = load_model(args.device, dtype, args.target, REVISION if args.target == MODEL_ID else None)
    draft, _ = load_model(args.device, dtype, args.draft, None)
    for layer in draft.model.layers:
        layer.self_attn.sliding_window = None
    opts = parse_opts(args.opt)
    apply_opts(target, opts)
    vocab = target.config.vocab_size
    model = first_layers(draft, args.layers)
    print(f"loaded in {time.perf_counter() - t0:.0f} s", flush=True)

    rows = [json.loads(x) for x in Path(args.train_prompts).read_text().splitlines() if x.strip()]
    evals = load_eval(args.continuations, tok, args.per_domain)
    overlap = {r["prompt"] for r in rows} & {json.loads(x)["prompt"] for x in Path(args.prompts).read_text().splitlines()
                                             if x.strip()}
    assert not overlap, f"{len(overlap)} training prompts are in the eval set"
    groups = make_groups(rows, tok, args.group, args.seq - args.new_train)
    t1 = time.perf_counter()
    data = generate(target, opts, groups, args.new_train, device)
    gen_s = time.perf_counter() - t1
    tokens = sum(s.numel() for _, s in data)
    print(f"generated {len(data)} groups x {args.group}, {tokens} tokens in {gen_s:.0f} s", flush=True)

    trainer = Trainer(model, args.steps, args.lr, args.warmup)
    gen = torch.Generator().manual_seed(args.seed)
    order, losses, norms, lrs, evals_out, matches = [], [], [], [], [], {}

    def run_eval(step):
        domains, m = evaluate(model, evals, vocab, device)
        evals_out.append({"step": step, "domains": domains})
        matches[step] = m
        print(f"step {step:4d} eval alpha " + " ".join(f"{d} {x['alpha']:.3f}" for d, x in domains.items()),
              flush=True)

    run_eval(0)
    t2 = time.perf_counter()
    for step in range(1, args.steps + 1):
        if not order:
            order = torch.randperm(len(data), generator=gen).tolist()
        seq = data[order.pop()][1].to(device)
        lrs.append(trainer.sched.get_last_lr()[0])
        loss, norm = trainer.step(target, model, seq, vocab)
        losses.append(loss)
        norms.append(norm)
        if step % 10 == 0:
            print(f"step {step:4d} loss {sum(losses[-10:]) / 10:.4f} grad {norm:.2f} "
                  f"{(time.perf_counter() - t2) / step:.2f} s/step", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            run_eval(step)
    train_s = time.perf_counter() - t2
    model.requires_grad_(False)
    free(device)

    ckpt = None
    if args.save_dir:
        ckpt = Path(args.save_dir) / f"kd_{args.layers}layers.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"layers": model.model.layers.state_dict(), "norm": model.model.norm.state_dict(),
                    "step": args.steps}, ckpt)
        print(f"saved {ckpt} ({ckpt.stat().st_size / 1e9:.2f} GB)", flush=True)

    # step cost at --levels and end to end at the last one, the same code as J11
    name = f"1b_{args.layers}_kd"
    cost = cost_main(SimpleNamespace(opt=args.opt, gammas=args.gammas, levels=args.levels, context=args.context,
                                     calls=args.calls, trials=args.trials, prompts=args.prompts,
                                     per_domain=args.e2e_per_domain, new=args.new, e2e_drafts=None),
                     target, draft, tok, device, {name: ("trunc", args.layers, model)})
    train = {"prompts": args.train_prompts, "rows": len(rows), "groups": len(data), "group": args.group,
             "new": args.new_train, "seq_lens": [s.shape[1] for _, s in data],
             "group_domains": [d for d, _ in data], "tokens": tokens, "generate_s": gen_s, "train_s": train_s,
             "steps": args.steps, "lr": args.lr, "warmup": args.warmup, "trained": f"layers 0-{args.layers - 1} + norm"}
    return {"draft": name, "train": train, "loss": losses, "grad_norm": norms, "lr": lrs, "evals": evals_out,
            "matches": {"0": matches[0], "final": matches[args.steps]}, "cost": cost,
            "checkpoint": str(ckpt) if ckpt else None}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["prompts", "train"])
    p.add_argument("--cache", default=str(Path.home() / ".cache" / "hsa_spec_prompts"), help="prompts: download cache")
    p.add_argument("--target", default=MODEL_ID)
    p.add_argument("--draft", default=DRAFT_ID)
    p.add_argument("--opt", default=APE_OPTS, help="target opts")
    p.add_argument("--layers", type=int, default=8, help="the cut: first n 1B layers")
    p.add_argument("--train-prompts", default=str(TRAIN_FILE))
    p.add_argument("--prompts", default=str(EVAL_FILE), help="eval prompt file (overlap check, end to end)")
    p.add_argument("--continuations", help="J2's spec_accept json (eval prompts + target continuations)")
    p.add_argument("--per-domain", type=int, help="eval on the first n prompts of each domain")
    p.add_argument("--group", type=int, default=8, help="generation batch = training batch")
    p.add_argument("--seq", type=int, default=512, help="max training sequence (prompt cut + new tokens)")
    p.add_argument("--new-train", type=int, default=192, help="tokens the target generates per training prompt")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-dir", help="checkpoint dir (nothing is saved without it)")
    p.add_argument("--levels", default="full", help="draft levels for the step cost")
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--calls", type=int, default=30)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--gammas", default="1,2,3,4")
    p.add_argument("--e2e-per-domain", type=int, default=1)
    p.add_argument("--new", type=int, default=128, help="end-to-end new tokens")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--out-dir", default=str(HERE / "results"))
    args = p.parse_args(argv)
    if args.what == "prompts":
        return prompts_main(args)

    t0 = time.perf_counter()
    res = train_main(args)
    job = os.environ.get("SLURM_JOB_ID", "local")
    res["meta"] = {k: v for k, v in vars(args).items() if k not in ("out_dir", "cache")} | {
        "job": job, "total_s": time.perf_counter() - t0,
        "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "cpu"}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"spec_distill_{job}.json"
    path.write_text(json.dumps(res))
    print(f"wrote {path} ({res['meta']['total_s']:.0f} s total)")


if __name__ == "__main__":
    main()
