import argparse
import gzip
import hashlib
import json
import re
import shutil
import ssl
import urllib.request
from pathlib import Path

import certifi
import numpy as np

# Natural-text training shards for spec_distill2.py (Mac, needs internet). Downloads go to --cache; every shard is
# a uint32 array [n, SEQ] of OLMo tokens with documents joined by <|endoftext|>. A window is dropped if it shares a
# 13-word sequence with the eval prompts, J2's continuations or any HumanEval problem (prompt or solution).
# Run with -I, the downloads are only ever read as data:
#   ~/.venvs/ape-hsa/bin/python -I hsa/distill_data.py --tokenizer ~/.cache/hsa_distill_data/tokenizer
# (the tokenizer dir holds the OLMo 2 1B tokenizer files copied from Delta's HF cache)

HERE = Path(__file__).parent
SEQ = 512
NGRAM = 13
C4_URL = ("https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/"
          "en/c4-validation.00000-of-00008.json.gz")
CODE_URL = ("https://huggingface.co/datasets/codeparrot/codeparrot-clean-valid/resolve/"
            "4db92d2ec0c1b4c41eeb439cfae16854511d9dcd/file-000000000054.json.gz")
HE_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc"}
# Project Gutenberg id -> (title, author surname); nothing by Conan Doyle (the eval fiction is his)
BOOKS = {
    1342: ("Pride and Prejudice", "Austen"), 158: ("Emma", "Austen"),
    98: ("A Tale of Two Cities", "Dickens"), 1400: ("Great Expectations", "Dickens"),
    766: ("David Copperfield", "Dickens"), 145: ("Middlemarch", "Eliot"),
    768: ("Wuthering Heights", "Bront"), 1260: ("Jane Eyre", "Bront"),
    345: ("Dracula", "Stoker"), 84: ("Frankenstein", "Shelley"),
    155: ("The Moonstone", "Collins"), 583: ("The Woman in White", "Collins"),
    2701: ("Moby Dick", "Melville"), 76: ("Huckleberry Finn", "Twain"),
    174: ("The Picture of Dorian Gray", "Wilde"), 36: ("The War of the Worlds", "Wells"),
}


def gutenberg_url(i):
    # gutenberg.org itself was down for maintenance, this is the PGLAF mirror with the same paths
    return f"https://gutenberg.pglaf.org/cache/epub/{i}/pg{i}.txt"


def fetch(url, cache):
    path = cache / url.rsplit("/", 1)[1]
    if not path.exists():
        ctx = ssl.create_default_context(cafile=certifi.where())
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, context=ctx) as r, open(path.with_suffix(".part"), "wb") as f:
            shutil.copyfileobj(r, f)
        path.with_suffix(".part").rename(path)
    return path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strip_gutenberg(text):
    # the book between the *** START / *** END lines, with hard-wrapped lines joined into paragraphs
    text = text.replace("\r\n", "\n")
    start = re.search(r"^\*\*\* ?START OF.*$", text, re.M)
    end = re.search(r"^\*\*\* ?END OF", text, re.M)
    assert start and end, "no Gutenberg start/end markers"
    body = text[start.end():end.start()]
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", body)]
    return "\n\n".join(p for p in paras if p)


def book_header(text):
    head = text[:5000]
    title = re.search(r"^Title: *(.*)$", head, re.M)
    author = re.search(r"^Author: *(.*)$", head, re.M)
    return (title.group(1).strip() if title else ""), (author.group(1).strip() if author else "")


def read_jsonl_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def words(text):
    return re.findall(r"\w+", text.lower())


def ngrams(text, n=NGRAM):
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def contaminated(text, grams, n=NGRAM):
    w = words(text)
    return any(tuple(w[i:i + n]) in grams for i in range(len(w) - n + 1))


def eval_grams(tok, prompts_file, j2_file, humaneval):
    texts = [json.loads(x)["prompt"] for x in Path(prompts_file).read_text().splitlines() if x.strip()]
    texts += [tok.decode(r["continuation"]) for r in json.loads(Path(j2_file).read_text())["prompts"]]
    texts += [r["prompt"] + r["canonical_solution"] for r in humaneval]
    grams = set()
    for t in texts:
        grams |= ngrams(t)
    return grams, len(texts)


def pack(docs, tok, max_tokens, seq=SEQ, batch=256):
    # tokens of each doc + eos, concatenated and cut into [n, seq] windows (the last partial one is dropped)
    eos = tok.eos_token_id
    buf, used, chunk = [], 0, []

    def flush():
        nonlocal used
        for ids in tok(chunk, add_special_tokens=False)["input_ids"]:
            buf.extend(ids)
            buf.append(eos)
            used += 1
        chunk.clear()

    for d in docs:
        chunk.append(d)
        if len(chunk) == batch:
            flush()
            if len(buf) >= max_tokens:
                break
    if chunk and len(buf) < max_tokens:
        flush()
    n = min(len(buf), max_tokens) // seq
    return np.array(buf[:n * seq], dtype=np.uint32).reshape(n, seq), used


def decontaminate(windows, tok, grams):
    texts = tok.batch_decode(windows.tolist())
    keep = np.array([not contaminated(t, grams) for t in texts], dtype=bool)
    return windows[keep], int((~keep).sum())


def web_docs(path):
    for r in read_jsonl_gz(path):
        yield r["text"]


def code_docs(path, stats):
    for r in read_jsonl_gz(path):
        if r["license"] not in PERMISSIVE or str(r.get("autogenerated")).lower() == "true":
            continue
        stats[r["license"]] = stats.get(r["license"], 0) + 1
        yield r["content"]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default=str(Path.home() / ".cache" / "hsa_distill_data"))
    p.add_argument("--tokenizer", required=True, help="dir with the OLMo 2 1B tokenizer files")
    p.add_argument("--prompts", default=str(HERE / "data" / "spec_prompts.jsonl"))
    p.add_argument("--j2", default=str(HERE / "results" / "spec_accept_24795768.json"))
    p.add_argument("--web-tokens", type=int, default=10_000_000)
    p.add_argument("--code-tokens", type=int, default=4_000_000)
    p.add_argument("--manifest", default=str(HERE / "data" / "distill_data.json"))
    args = p.parse_args(argv)
    from transformers import AutoTokenizer

    cache = Path(args.cache)
    raw, out = cache / "raw", cache / "shards"
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    he_path = fetch(HE_URL, raw)
    humaneval = list(read_jsonl_gz(he_path))
    grams, n_texts = eval_grams(tok, args.prompts, args.j2, humaneval)
    print(f"{len(grams)} eval {NGRAM}-grams from {n_texts} texts", flush=True)

    manifest = {"seq": SEQ, "dtype": "uint32", "tokenizer": "allenai/OLMo-2-0425-1B (same as OLMo 3)",
                "eos": tok.eos_token_id, "decontam": {"ngram": NGRAM, "words": r"lowercase \w+", "texts": n_texts,
                                                      "sources": ["spec_prompts.jsonl", Path(args.j2).name,
                                                                  "HumanEval (all 164, prompt + solution)"]},
                "shards": {}}

    def write(name, windows, used, sources, license_, extra=None):
        before = len(windows)
        windows, dropped = decontaminate(windows, tok, grams)
        path = out / f"{name}.npy"
        np.save(path, windows)
        manifest["shards"][name] = {"file": path.name, "sequences": len(windows), "tokens": int(windows.size),
                                    "dropped": dropped, "before_decontam": before, "docs": used,
                                    "bytes": path.stat().st_size, "sha256": sha256(path), "license": license_,
                                    "sources": sources} | (extra or {})
        print(f"{name}: {len(windows)} x {SEQ} ({windows.size / 1e6:.2f}M tokens), dropped {dropped} of {before}, "
              f"{used} docs", flush=True)

    c4 = fetch(C4_URL, raw)
    w, used = pack(web_docs(c4), tok, args.web_tokens)
    write("web", w, used, [{"url": C4_URL, "sha256": sha256(c4), "bytes": c4.stat().st_size,
                            "used": f"first {used} documents in file order"}], "ODC-BY 1.0 (allenai/c4)")

    code = fetch(CODE_URL, raw)
    licenses = {}
    w, used = pack(code_docs(code, licenses), tok, args.code_tokens)
    write("code", w, used, [{"url": CODE_URL, "sha256": sha256(code), "bytes": code.stat().st_size,
                             "used": f"first {used} Python files in file order with a permissive license, "
                                     "autogenerated ones skipped"}],
          "per file: " + ", ".join(sorted(PERMISSIVE)), {"file_licenses": licenses})

    books, texts = [], []
    for i, (title, author) in BOOKS.items():
        path = fetch(gutenberg_url(i), raw)
        text = path.read_text(encoding="utf-8-sig")
        t, a = book_header(text)
        assert title.lower() in t.lower() and author.lower() in a.lower(), (i, t, a)
        assert "doyle" not in a.lower(), (i, a)
        body = strip_gutenberg(text)
        texts.append(body)
        books.append({"id": i, "title": t, "author": a, "url": gutenberg_url(i), "sha256": sha256(path),
                      "bytes": path.stat().st_size, "tokens": len(tok(body, add_special_tokens=False)["input_ids"])})
    w, used = pack(texts, tok, 10 ** 9, batch=1)
    write("fiction", w, used, books, "public domain in the US (Project Gutenberg, header and license text removed)")

    Path(args.manifest).write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    shutil.copy(args.manifest, out / "manifest.json")
    print(f"wrote {args.manifest} and {out}")


if __name__ == "__main__":
    main()
