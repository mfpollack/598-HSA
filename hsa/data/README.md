# spec_prompts.jsonl

120 prompts (8 domains x 15) for draft/target acceptance tests. Fields: `id`, `domain`, `source`, `prompt`.

- conversation, translation, summarization, qa, math, rag: first turn of [Spec-Bench](https://github.com/hemingkx/Spec-Bench) `data/spec_bench/question.jsonl` (Apache-2.0). Conversation is MT-bench, taken round-robin over its 8 categories; the rest are the first 15 of each category in file order.
- code: first 15 [HumanEval](https://github.com/openai/human-eval) prompts, unchanged (MIT).
- fiction: 15 evenly spaced 300-word windows of `olmo_bench/data/scandal_in_bohemia.txt` (public domain).
- Base-model templates (`User:/Assistant:`, `German:/English:`, `Article:/Summary:`, `Question:/Answer:`, `Passages:/Question:/Answer:`) live in `hsa/make_prompts.py`. Prompts over 1,100 words are skipped.

Regenerate (needs internet, downloads go to `~/.cache/hsa_spec_prompts`):

    ~/.venvs/ape-hsa/bin/python -I hsa/make_prompts.py
