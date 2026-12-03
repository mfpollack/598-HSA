import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from olmo_bench.benchmark import apply_opts, parse_opts
from olmo_bench.draft_variants import first_layers
from olmo_bench.model import MODEL_ID, REVISION, load_model
from spec_accept import APE_OPTS, DRAFT_ID
from spec_deep import cost_main, free
from spec_distill import EVAL_FILE, evaluate, kd_loss, load_eval, lr_scale

# Distillation v2 (J18, J19): like spec_distill.py, but the 7B only teacher-forces windows of natural text
# (the distill_data.py shards), so nothing is generated and every step sees new tokens. The cut can be 4-16 layers
# (16 = the whole 1B) and the lm_head can train too. alpha on J2's 120 continuations every --eval-every steps,
# then step cost and end to end like spec_distill.py, on 3 prompts per domain.
#   --data web:0.7,code:0.15,fiction:0.15   shard names (or .npy paths) with weights, names are looked up in --data-dir

HERE = Path(__file__).parent


def parse_mix(spec, data_dir):
    out = []
    for part in spec.split(","):
        name, _, w = part.partition(":")
        path = Path(name if name.endswith(".npy") else f"{name}.npy")
        if not path.is_absolute():
            path = Path(data_dir) / path
        out.append((path.stem, path, float(w or 1)))
    total = sum(w for *_, w in out)
    return [(n, p, w / total) for n, p, w in out]


class Shards:
    # the windows for the whole run, drawn by weight without repeats while a shard has enough of them
    def __init__(self, mix, n, seed):
        gen = np.random.default_rng(seed)
        self.arrays, picks, self.info = [], [], {}
        counts = [round(w * n) for *_, w in mix]
        counts[-1] = n - sum(counts[:-1])
        for k, ((name, path, w), want) in enumerate(zip(mix, counts)):
            a = np.load(path, mmap_mode="r")
            passes = -(-want // len(a))
            idx = np.concatenate([gen.permutation(len(a)) for _ in range(max(passes, 1))])[:want]
            self.arrays.append(a)
            picks += [(k, i) for i in idx]
            self.info[name] = {"path": str(path), "weight": w, "windows": len(a), "used": want,
                               "passes": want / len(a)}
            if want > len(a):
                print(f"warning: {name} has {len(a)} windows, {want} needed, so some repeat", flush=True)
        self.picks = [picks[i] for i in gen.permutation(len(picks))]
        self.seq = self.arrays[0].shape[1]

    def batch(self, step, size):
        rows = self.picks[step * size:(step + 1) * size]
        return torch.from_numpy(np.stack([self.arrays[k][i] for k, i in rows]).astype(np.int64))


class Trainer:
    # spec_distill.Trainer (bf16 model, AdamW on an fp32 master copy) plus an optional trainable lm_head with
    # its own lr, and gradient accumulation over `micro` chunks of the batch to save memory
    def __init__(self, model, steps, lr, warmup, head_lr=None):
        model.requires_grad_(False)
        body = list(model.model.layers.parameters()) + list(model.model.norm.parameters())
        head = []
        if head_lr:
            assert model.lm_head.weight is not model.model.embed_tokens.weight, "tied lm_head"
            head = [model.lm_head.weight]
        self.params = body + head
        for p in self.params:
            p.requires_grad_(True)
        self.master = [p.detach().float().clone() for p in self.params]
        groups = [{"params": self.master[:len(body)], "lr": lr}]
        if head:
            groups.append({"params": self.master[len(body):], "lr": head_lr})
        self.opt = torch.optim.AdamW(groups, weight_decay=0.0, fused=self.master[0].is_cuda)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: lr_scale(s, steps, warmup))

    def step(self, target, model, seq, vocab, micro=1):
        total = 0.0
        for part in seq.chunk(micro):
            loss = kd_loss(target, model, part, vocab) * part.shape[0] / seq.shape[0]
            loss.backward()
            total += loss.item()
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
        return total, norm.item()


def save_checkpoint(model, path, step, head):
    # same keys as spec_distill.py's kd_<n>layers.pt, plus "lm_head" when it was trained
    state = {"layers": model.model.layers.state_dict(), "norm": model.model.norm.state_dict(), "step": step}
    if head:
        state["lm_head"] = model.lm_head.state_dict()
    torch.save(state, path)


def load_checkpoint(model, path):
    # model = first_layers(stock 1B, n); without "lm_head" the stock one stays
    state = torch.load(path, map_location=model.lm_head.weight.device, weights_only=True)
    model.model.layers.load_state_dict(state["layers"])
    model.model.norm.load_state_dict(state["norm"])
    if "lm_head" in state:
        model.lm_head.load_state_dict(state["lm_head"])
    return state["step"]


def mem_gb(device):
    return torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0


def train_main(args):
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    t0 = time.perf_counter()
    target, tok = load_model(args.device, dtype, args.target, REVISION if args.target == MODEL_ID else None)
    draft, _ = load_model(args.device, dtype, args.draft, None)
    for layer in draft.model.layers:
        layer.self_attn.sliding_window = None
    apply_opts(target, parse_opts(args.opt))
    vocab = target.config.vocab_size
    model = first_layers(draft, args.layers)
    print(f"loaded in {time.perf_counter() - t0:.0f} s", flush=True)

    mix = parse_mix(args.data, args.data_dir)
    steps = args.tokens // (args.batch * np.load(mix[0][1], mmap_mode="r").shape[1])
    shards = Shards(mix, steps * args.batch, args.seed)
    print(f"{steps} steps of {args.batch} x {shards.seq} tokens: " +
          ", ".join(f"{n} {x['used']} windows ({x['passes']:.2f} passes)" for n, x in shards.info.items()), flush=True)
    evals = load_eval(args.continuations, tok, args.per_domain)

    head_lr = args.head_lr if args.train_lm_head else None
    trainer = Trainer(model, steps, args.lr, args.warmup, head_lr)
    losses, norms, lrs, evals_out, matches = [], [], [], [], {}

    def run_eval(step):
        domains, m = evaluate(model, evals, vocab, device)
        evals_out.append({"step": step, "domains": domains})
        matches[step] = m
        print(f"step {step:4d} eval alpha " + " ".join(f"{d} {x['alpha']:.3f}" for d, x in domains.items()),
              flush=True)

    run_eval(0)
    t2 = time.perf_counter()
    for step in range(1, steps + 1):
        seq = shards.batch(step - 1, args.batch).to(device)
        lrs.append(trainer.sched.get_last_lr()[0])
        loss, norm = trainer.step(target, model, seq, vocab, args.micro)
        losses.append(loss)
        norms.append(norm)
        if step % 10 == 0 or step == 1:
            k = min(step, 10)
            print(f"step {step:4d} loss {sum(losses[-k:]) / k:.4f} grad {norm:.2f} "
                  f"{(time.perf_counter() - t2) / step:.2f} s/step  peak {mem_gb(device):.1f} GB", flush=True)
        if step % args.eval_every == 0 or step == steps:
            run_eval(step)
    train_s = time.perf_counter() - t2
    peak = mem_gb(device)
    model.requires_grad_(False)
    del trainer
    free(device)

    ckpt = None
    if args.save_dir:
        ckpt = Path(args.save_dir) / f"kd_{args.layers}layers.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(model, ckpt, steps, args.train_lm_head)
        print(f"saved {ckpt} ({ckpt.stat().st_size / 1e9:.2f} GB)", flush=True)

    name = f"1b_{args.layers}_kd"
    cost = cost_main(SimpleNamespace(opt=args.opt, gammas=args.gammas, levels=args.levels, context=args.context,
                                     calls=args.calls, trials=args.trials, prompts=args.prompts,
                                     per_domain=args.e2e_per_domain, new=args.new, e2e_drafts=None),
                     target, draft, tok, device, {name: ("trunc", args.layers, model)})
    trained = f"layers 0-{args.layers - 1} + norm" + (" + lm_head" if args.train_lm_head else "")
    train = {"data": shards.info, "steps": steps, "batch": args.batch, "seq": shards.seq, "micro": args.micro,
             "tokens": steps * args.batch * shards.seq, "train_s": train_s, "peak_mem_gb": peak, "lr": args.lr,
             "head_lr": head_lr, "warmup": args.warmup, "trained": trained}
    return {"name": args.name, "draft": name, "layers": args.layers, "train": train, "loss": losses,
            "grad_norm": norms, "lr": lrs, "evals": evals_out,
            "matches": {"0": matches[0], "final": matches[steps]}, "cost": cost,
            "checkpoint": str(ckpt) if ckpt else None}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="general", help="label for the analysis (general, code, fiction)")
    p.add_argument("--target", default=MODEL_ID)
    p.add_argument("--draft", default=DRAFT_ID)
    p.add_argument("--opt", default=APE_OPTS, help="target opts")
    p.add_argument("--layers", type=int, default=8, help="the cut: first n 1B layers (16 = whole 1B)")
    p.add_argument("--data", default="web:0.7,code:0.15,fiction:0.15", help="shard[:weight],...")
    p.add_argument("--data-dir", default=os.path.expandvars("/work/nvme/bikd/$USER/598/distill_data"))
    p.add_argument("--tokens", type=int, default=2_048_000, help="training tokens (steps = tokens / batch / seq)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro", type=int, default=1, help="chunks per batch (gradient accumulation)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--train-lm-head", action="store_true")
    p.add_argument("--head-lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompts", default=str(EVAL_FILE), help="eval prompt file (end to end)")
    p.add_argument("--continuations", required=True, help="J2's spec_accept json (eval prompts + continuations)")
    p.add_argument("--per-domain", type=int, help="eval on the first n prompts of each domain")
    p.add_argument("--save-dir", help="checkpoint dir (nothing is saved without it)")
    p.add_argument("--levels", default="full", help="draft levels for the step cost")
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--calls", type=int, default=30)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--gammas", default="1,2,3,4")
    p.add_argument("--e2e-per-domain", type=int, default=3)
    p.add_argument("--new", type=int, default=128, help="end-to-end new tokens")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--out-dir", default=str(HERE / "results"))
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    res = train_main(args)
    job = os.environ.get("SLURM_JOB_ID", "local")
    res["meta"] = {k: v for k, v in vars(args).items() if k != "out_dir"} | {
        "job": job, "total_s": time.perf_counter() - t0,
        "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "cpu"}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"spec_distill2_{job}.json"
    path.write_text(json.dumps(res))
    print(f"wrote {path} ({res['meta']['total_s']:.0f} s total)")


if __name__ == "__main__":
    main()
