import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, StaticCache

# time one decode step of the 1B draft eager vs CUDA graph (static cache), to see how much of the
# draft cost in spec_accept.py is launch overhead


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--draft", default="allenai/OLMo-2-0425-1B")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--prompt", type=int, default=512)
    p.add_argument("--steps", type=int, default=64)
    args = p.parse_args()
    dev, dtype = torch.device(args.device), getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.draft, dtype=dtype, device_map=args.device,
                                                 attn_implementation="sdpa").eval()
    max_len = args.prompt + args.steps + 16
    cache = StaticCache(config=model.config, max_cache_len=max_len)
    ids = torch.randint(0, 100000, (1, args.prompt), device=dev)
    model(input_ids=ids, past_key_values=cache, cache_position=torch.arange(args.prompt, device=dev), use_cache=True)

    token = ids[:, -1:].clone()
    pos = torch.tensor([args.prompt], device=dev)

    def step():
        logits = model(input_ids=token, past_key_values=cache, cache_position=pos, use_cache=True).logits
        token.copy_(logits[:, -1:, :100278].argmax(-1))

    def timed(fn, n):
        sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
        sync()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        sync()
        return (time.perf_counter() - t0) / n * 1e3

    for _ in range(3):
        step()
    out = {"draft": args.draft, "prompt": args.prompt, "eager_ms": timed(step, args.steps)}
    print("eager", out, flush=True)
    if dev.type == "cuda":
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        out["graph_ms"] = timed(graph.replay, args.steps)
        weights = sum(t.numel() * t.element_size() for t in model.parameters())
        out["weight_gb"] = weights / 1e9
        out["weight_floor_ms"] = weights / 578e9 * 1e3
    print(json.dumps(out, indent=2))
    os.makedirs("results", exist_ok=True)
    with open(f"results/draft_graph_{os.environ.get('SLURM_JOB_ID', 'local')}.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
