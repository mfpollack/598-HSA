import argparse
import gzip
import json
import shutil
import ssl
import statistics
import urllib.request
from collections import defaultdict
from pathlib import Path

import certifi

SPEC_URL = "https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl"
HE_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
SHERLOCK = Path(__file__).parent.parent / "olmo_bench" / "data" / "scandal_in_bohemia.txt"
OUT = Path(__file__).parent / "data" / "spec_prompts.jsonl"

N = 15
MAX_WORDS = 1100
FICTION_WORDS = 300
MT_BENCH = ["writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"]


def conversation(text):
    return f"User: {text}\nAssistant:"


def translation(text):
    return f"German: {text.removeprefix('Translate German to English:').strip()}\nEnglish:"


def summarization(text):
    return f"Article: {text.removeprefix('Summarize:').strip()}\nSummary:"


def qa(text):
    return f"Question: {text}\nAnswer:"


def math(text):
    return f"Question: {text}\nAnswer:"


def rag(text):
    passages, question = text.rsplit("\n", 1)
    return f"Passages:\n{passages.strip()}\n\nQuestion: {question.strip()}\nAnswer:"


SPEC = {  # our domain -> (spec-bench category, template)
    "translation": ("translation", translation),
    "summarization": ("summarization", summarization),
    "qa": ("qa", qa),
    "math": ("math_reasoning", math),
    "rag": ("rag", rag),
}


def fetch(url, cache):
    path = cache / url.rsplit("/", 1)[1]
    if not path.exists():
        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, context=ctx) as r, open(path, "wb") as f:
            shutil.copyfileobj(r, f)
    return path


def first_fitting(texts, template):
    out = []
    for t in texts:
        p = template(t)
        if len(p.split()) <= MAX_WORDS:
            out.append(p)
        if len(out) == N:
            break
    return out


def spec_prompts(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["turns"][0])
    src = "Spec-Bench question.jsonl"
    domains = {}
    # mt-bench: round-robin over its 8 categories so 15 prompts cover all of them
    mixed = [by_cat[c][i] for i in range(10) for c in MT_BENCH]
    domains["conversation"] = [(f"{src} (MT-bench)", p) for p in first_fitting(mixed, conversation)]
    for name, (cat, template) in SPEC.items():
        domains[name] = [(f"{src} ({cat})", p) for p in first_fitting(by_cat[cat], template)]
    return domains


def code_prompts(path):
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [(f"HumanEval {r['task_id']}", r["prompt"]) for r in rows[:N]]


def fiction_prompts():
    words = SHERLOCK.read_text().split()
    step = (len(words) - FICTION_WORDS) / (N - 1)
    out = []
    for i in range(N):
        start = round(i * step)
        out.append((f"scandal_in_bohemia.txt words {start}-{start + FICTION_WORDS}",
                    " ".join(words[start:start + FICTION_WORDS])))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default=str(Path.home() / ".cache" / "hsa_spec_prompts"))
    args = p.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    domains = spec_prompts(fetch(SPEC_URL, cache))
    domains["code"] = code_prompts(fetch(HE_URL, cache))
    domains["fiction"] = fiction_prompts()

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w") as f:
        for name, items in domains.items():
            for i, (source, prompt) in enumerate(items):
                row = {"id": f"{name}-{i:02d}", "domain": name, "source": source, "prompt": prompt}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"{'domain':15s} {'n':>3s} {'min':>5s} {'med':>6s} {'max':>5s}  (words)")
    for name, items in domains.items():
        w = [len(p.split()) for _, p in items]
        print(f"{name:15s} {len(w):3d} {min(w):5d} {statistics.median(w):6.1f} {max(w):5d}")
    print(f"wrote {sum(len(v) for v in domains.values())} prompts to {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
