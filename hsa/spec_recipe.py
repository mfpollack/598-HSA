import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

from olmo_bench.benchmark import apply_opts, decoder_args, make_runner, parse_opts, setup_runner, sync
from olmo_bench.draft_variants import AdaptiveProposer, last_logits_hook, top1_prob_hook
from olmo_bench.model import MODEL_ID, REVISION, load_model
from olmo_bench.spec_sampling import probs, rows_logits_hook, sample, sample_decode, speculative_sample
from olmo_bench.speculative import DRAFT_LEVELS, DraftDecoder, Verifier, apply_draft_opts, draft_args, speculative_decode
from olmo_bench.student import load_student
from spec_accept import APE_OPTS, DRAFT_ID
from spec_deep import agreement, free, load_rows

# The "best recipe" run: the whole 1B (and a distilled cut, with --student) at the full level, fixed gamma and
# adaptive gamma, greedy and real speculative sampling at each --temps. Speedups are against plain decode of the
# same prompt in the same mode (greedy, or sampling at the same T).


def first_token(dec, logits, ids, temperature, gen):
    # prefill, then the first new token: greedy from the prefill, or sampled from the hooked logits
    token = dec.prefill(ids)
    if temperature is None:
        return token
    return sample(probs(logits, temperature), gen).view(1, 1)


def baselines(target, opts, loads, new, temps, logits, seed, device):
    # plain decode per prompt for greedy (None) and each T, one sync at the end; the first prompt gets a warmup run
    runner = make_runner(target, opts, 1, max(x.shape[1] for _, _, x in loads) + new)
    setup_runner(runner, loads[0][2])
    out = {}
    for temp in [None] + temps:
        for k, (pid, _, ids) in enumerate(loads):
            for _ in range(1 + (k == 0)):
                gen = torch.Generator(device).manual_seed(seed + k)
                token = first_token(runner, logits, ids, temp, gen)
                sync(device)
                t0 = time.perf_counter()
                if temp is None:
                    tokens = [token]
                    for _ in range(new - 1):
                        token = runner.step(token)
                        tokens.append(token)
                    tokens = torch.cat(tokens, 1)[0].tolist()
                else:
                    tokens = sample_decode(runner, logits, token, new, temp, gen)
                sync(device)
                tpot = (time.perf_counter() - t0) / (new - 1) * 1e3
            out[pid, temp] = {"tpot_ms": tpot, "tokens": tokens}
            print(f"baseline T {temp} {pid:24s} tpot {tpot:.2f} ms", flush=True)
    del runner
    free(device)
    return out


def draft_step_ms(dec, ids, device, n):
    # the first run also captures the graph
    token = dec.prefill(ids)
    for _ in range(2):
        dec.rewind(ids.shape[1])
        sync(device)
        t0 = time.perf_counter()
        for _ in range(n):
            dec.step(token)
        sync(device)
    return (time.perf_counter() - t0) / n * 1e3


def run_one(verifier, dec, ids, new, temp, thr, hooks, gen, device):
    # one speculative decode; returns ms/token, new tokens, accepted per round, guesses per round, draft steps
    p1, pk, q, prob = hooks
    token = first_token(verifier, p1, ids, temp, gen)
    dec.prefill(ids)
    prop = None
    if temp is None and thr is not None:
        prop = AdaptiveProposer(dec, prob, ids.shape[1], thr, verifier.model.config.vocab_size - 1)
    stats = {}
    sync(device)
    t0 = time.perf_counter()
    if temp is None:
        out, accepted = speculative_decode(verifier, None if prop else dec, token, new, prop, stats)
        out = out[0]
    else:
        out, accepted = speculative_sample(verifier, dec, token, new, temp, gen, pk, q, thr, stats)
    sync(device)
    tpot = (time.perf_counter() - t0) / (new - 1) * 1e3
    g = verifier.k - 1
    if prop is not None:
        sizes, steps = prop.sizes, prop.steps
    elif temp is None:
        sizes, steps = [g] * len(accepted), g * len(accepted) + stats["catchups"]
    else:
        sizes, steps = stats["sizes"], stats["draft_steps"]
    return tpot, out, accepted, sizes, steps


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--target", default=MODEL_ID)
    p.add_argument("--draft", default=DRAFT_ID)
    p.add_argument("--opt", default=APE_OPTS, help="target opts")
    p.add_argument("--prompts", required=True, help="jsonl prompt file")
    p.add_argument("--per-domain", type=int, default=3)
    p.add_argument("--new", type=int, default=128)
    p.add_argument("--level", default="full", help="draft level")
    p.add_argument("--fixed", default="2,4", help="fixed gammas")
    p.add_argument("--adaptive", default="7:0.45", help="gamma_max:threshold list")
    p.add_argument("--temps", default="0.7,1.0", help="sampling temperatures (greedy always runs)")
    p.add_argument("--student", help="distilled cut checkpoint (spec_distill.py format)")
    p.add_argument("--student-layers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--tag", help="added to the output name")
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    args = p.parse_args(argv)

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    t0 = time.perf_counter()
    opts = parse_opts(args.opt)
    dargs = decoder_args(opts)
    target, tok = load_model(args.device, dtype, args.target, REVISION if args.target == MODEL_ID else None)
    vocab = target.config.vocab_size
    drafts = {"1b": None}
    if args.student:
        drafts[f"kd_{args.student_layers}"] = args.student
    models = {}
    for name, path in drafts.items():
        m, _ = load_model(args.device, dtype, args.draft, None)
        assert m.config.vocab_size >= vocab
        for layer in m.model.layers:
            layer.self_attn.sliding_window = None
        # the checkpoint goes in before the patches; the cut shares the patched modules
        cut = load_student(m, path, args.student_layers) if path else m
        apply_draft_opts(m, parse_opts(DRAFT_LEVELS[args.level]))
        models[name] = cut
    apply_opts(target, opts)
    print(f"loaded in {time.perf_counter() - t0:.0f} s, drafts {list(models)}", flush=True)

    fixed = [int(g) for g in args.fixed.split(",") if g]
    adaptive = [(int(g), float(t)) for g, t in (c.split(":") for c in args.adaptive.split(",") if c)]
    temps = [float(t) for t in args.temps.split(",") if t]
    configs = [(g, None) for g in fixed] + adaptive
    gmax = max(g for g, _ in configs)
    # every hook goes on before any graph capture
    p1, _ = last_logits_hook(target, 1, vocab)
    pk = {g: rows_logits_hook(target, g + 1, vocab)[0] for g in {g for g, _ in configs}}
    dh = {n: (last_logits_hook(m, 1, vocab)[0], top1_prob_hook(m, 1, vocab)[0]) for n, m in models.items()}

    loads = load_rows(args, tok, device)
    new = args.new
    longest = max(x.shape[1] for _, _, x in loads)
    base = baselines(target, opts, loads, new, temps, p1, args.seed, device)
    lopts = parse_opts(DRAFT_LEVELS[args.level])
    rows, step_ms = [], {}
    for name, model in models.items():
        dec = DraftDecoder(model, 1, longest + new + gmax + 2, vocab, **draft_args(lopts))
        step_ms[name] = draft_step_ms(dec, loads[0][2], device, min(64, new))
        print(f"draft {name} {step_ms[name]:.2f} ms/step", flush=True)
        for g in sorted({g for g, _ in configs}):
            verifier = Verifier(target, longest + new + g, g, 1, **dargs)
            verifier.prefill(loads[0][2])
            if verifier.use_graph:
                verifier.capture()
            hooks = p1, pk[g], *dh[name]
            for thr in [t for gg, t in configs if gg == g]:
                for temp in [None] + temps:
                    for k, (pid, domain, ids) in enumerate(loads):
                        for _ in range(1 + (k == 0)):
                            gen = torch.Generator(device).manual_seed(args.seed + 1000 + k)
                            tpot, out, accepted, sizes, steps = run_one(verifier, dec, ids, new, temp, thr, hooks,
                                                                        gen, device)
                        ref = base[pid, temp]
                        rounds = len(accepted)
                        rows.append({"id": pid, "domain": domain, "draft": name, "gamma": g, "threshold": thr,
                                     "mode": "greedy" if temp is None else "sample", "temperature": temp,
                                     "tpot_ms": tpot, "base_tpot_ms": ref["tpot_ms"], "speedup": ref["tpot_ms"] / tpot,
                                     "tokens_per_round": (new - 1) / rounds, "rounds": rounds,
                                     "guesses_per_round": sum(sizes) / rounds,
                                     "accept_rate": sum(accepted) / sum(sizes), "draft_steps": steps,
                                     "draft_ms": step_ms[name], "accepted": accepted, "sizes": sizes,
                                     **(agreement(ref["tokens"], out) if temp is None else {})})
                    r = rows[-len(loads):]
                    print(f"{name} gamma {g} thr {thr} T {temp}: median speedup "
                          f"{statistics.median(x['speedup'] for x in r):.3f}  tok/round "
                          f"{statistics.mean(x['tokens_per_round'] for x in r):.2f}  accept "
                          f"{statistics.mean(x['accept_rate'] for x in r):.3f}", flush=True)
            del verifier
            free(device)
        del dec
        free(device)

    job = os.environ.get("SLURM_JOB_ID", "local")
    res = {"draft_ms": step_ms, "rows": rows,
           "baseline": [{"id": pid, "temperature": t, "tpot_ms": v["tpot_ms"]} for (pid, t), v in base.items()]}
    res["meta"] = {k: v for k, v in vars(args).items() if k != "out_dir"} | {
        "job": job, "total_s": time.perf_counter() - t0,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"spec_recipe_{job}{'_' + args.tag if args.tag else ''}.json"
    path.write_text(json.dumps(res))
    print(f"wrote {path} ({res['meta']['total_s']:.0f} s total)")


if __name__ == "__main__":
    main()
