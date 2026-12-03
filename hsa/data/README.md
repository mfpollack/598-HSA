# spec_prompts.jsonl

120 prompts (8 domains x 15) for draft/target acceptance tests. Fields: `id`, `domain`, `source`, `prompt`.

- conversation, translation, summarization, qa, math, rag: first turn of [Spec-Bench](https://github.com/hemingkx/Spec-Bench) `data/spec_bench/question.jsonl` (Apache-2.0). Conversation is MT-bench, taken round-robin over its 8 categories; the rest are the first 15 of each category in file order.
- code: first 15 [HumanEval](https://github.com/openai/human-eval) prompts, unchanged (MIT).
- fiction: 15 evenly spaced 300-word windows of `olmo_bench/data/scandal_in_bohemia.txt` (public domain).
- Base-model templates (`User:/Assistant:`, `German:/English:`, `Article:/Summary:`, `Question:/Answer:`, `Passages:/Question:/Answer:`) live in `hsa/make_prompts.py`. Prompts over 1,100 words are skipped.

Regenerate (needs internet, downloads go to `~/.cache/hsa_spec_prompts`):

    ~/.venvs/ape-hsa/bin/python -I hsa/make_prompts.py

# distill_data.json

Manifest of the natural-text shards for distillation v2 (`hsa/spec_distill2.py`, J18/J19): source URLs (pinned HF revisions, Gutenberg ids), sha256 of every downloaded file and shard, licenses, window and token counts, and how many windows decontamination dropped (0). The shards themselves (uint32 `[n, 512]`, 68 MB) are not in the repo: they are in `~/.cache/hsa_distill_data/shards/` and on Delta in `/work/nvme/bikd/$USER/598/distill_data/`.

- web: allenai/c4 en validation, file 0 (ODC-BY 1.0), 10.0M tokens.
- code: codeparrot/codeparrot-clean-valid, Python files with an MIT/Apache-2.0/BSD/ISC license only (per-file license field), 4.0M tokens. HumanEval is filtered out by the 13-gram check.
- fiction: 16 public-domain Project Gutenberg novels, nothing by Conan Doyle, 3.5M tokens.

Rebuild (needs internet and the OLMo 2 1B tokenizer files copied from Delta's HF cache):

    ~/.venvs/ape-hsa/bin/python -I hsa/distill_data.py --tokenizer ~/.cache/hsa_distill_data/tokenizer
