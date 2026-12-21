# COMSATS Islamabad GPU experiment

This run uses the historical admissions corpus of 29 passages. The research gold file is still empty. The four examples in configs/provisional.jsonl are development checks authored by the assistant. They cannot validate academic claims. Every model and pair in this run is provisional.

## Full run completed

The [resumed generation run](https://modal.com/apps/saadjamil2662/main/ap-I2P3cFEINr9OKDnm3TZO5n) restored 31,152 examples after cancellation. The remaining 21,048 used an 80 GB A100, temperature 0.86 instead of 0.78 and adaptive batching. Local checks verified 52,200 distinct normalized questions, exactly 1,800 per passage, evidence substring matches and one positive plus three negatives per question (208,800 rows).

The [replacement controller](https://modal.com/apps/saadjamil2662/main/ap-kWZk0reIJWYEIyMHdxyoGH) completed all stages. Validation losses below use held-out synthetic questions. Compare epochs within each row only.

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| E5 | 0.3824 | 0.3380 | 0.3269 |
| FLAN-T5 LoRA | 0.6905 | 0.6115 | 0.5851 |
| mMARCO MiniLM | 0.1826 | 0.1697 | 0.1632 |

The [full inference check](https://modal.com/apps/saadjamil2662/main/ap-Av9C3FmxWEggSMUidPDwkO) loaded all models. A, B, C and A+C ranked page 11 first for “Islamabad campus mein Computer Science offer hoti hai?” Base E5 ranked it second. This single check cannot establish an accuracy gain.

The data, indexes and checkpoints are downloaded under provisional/full/. Use `python -m app.demo_gradio --config configs/full.yaml --mock-llm` for local retrieval. The LoRA adapter needs the google/flan-t5-base weights on first use. The four development examples in provisional/full/data/gold_test are not the human evaluation set.

## Earlier runs and pilots

- [Generation on A100](https://modal.com/apps/saadjamil2662/main/ap-JLuAaZdw0rOrDnrPTWr8uQ) uses Qwen2.5-14B-Instruct. The generator targets 1,800 normalized unique questions for each passage. Only specific.jsonl feeds training. The older candidates.jsonl and grounded.jsonl are rejected pilots.
- [Training controller](https://modal.com/apps/saadjamil2662/main/ap-5FHIN30MBgJBBBviWGnrtN) waits for ready-1800 on the private cui-roman-experiment volume, checks counts and lexical overlap, then mines three negatives per positive and launches three L40S jobs. Completion is indicated by embedder.done, rewriter.done and reranker.done under /provisional-1800. A timeout or an incomplete batch leaves training blocked.
- [Pilot training](https://modal.com/apps/saadjamil2662/main/ap-ZqegGdXA6BK7IQ4T6YZcIw) used the first 12 accepted rows per passage. There were 348 pairs and 1,392 relevance examples. The best checkpoints are under /provisional-12/models. The three models are E5-small, FLAN-T5-base with LoRA, and mMARCO MiniLM.
- [Inference verification](https://modal.com/apps/saadjamil2662/main/ap-y9RbEB4lCXX3t7P2lNv6K3) reloaded the pilot models. All five local retrieval paths returned five finite scores on one Roman Urdu query. This was a functional check.

The filter requires an extractive evidence phrase and a shared topic word in both questions and the source. It checks exact normalized duplication and similarity to development questions. It cannot guarantee accurate translations or unique intents. The prompts request about 35% informal spellings. Audit the actual rate, ambiguous queries, cross-campus facts and false negatives. Short excerpts such as the admissions contact page are especially prone to repetitive questions.

## Recover or verify on Modal

Use the authenticated Modal CLI from the repository directory. Check the run links first. Never run concurrent generators against the same volume. The commands below are for an interrupted run with unchanged inputs.

```powershell
$m = ".\.runtime\cloud\Scripts\python.exe"
& $m -m modal volume ls cui-roman-experiment /provisional-1800
& $m -m modal run --detach modal_generate.py --target 1800
& $m -m modal run --detach modal_experiment.py --size 1800
& $m -m modal run --detach modal_experiment.py --size 1800 --kind verify
```

To retrieve the final artifacts into an unused local folder after successful training, run

```powershell
New-Item -ItemType Directory -Force provisional/full/models
& $m -m modal volume get cui-roman-experiment /provisional-1800/data provisional/full/data
foreach ($model in 'embedder_finetuned','rewriter_lora','reranker_finetuned') {
    & $m -m modal volume get cui-roman-experiment "/provisional-1800/models/$model" "provisional/full/models/$model"
}
```

Before using results for research, freeze independent human questions without showing annotators the generated queries. Recheck every training query against them. If any overlaps are detected, remove them, remine negatives and retrain from base weights in a fresh directory. Keep the human test set separate from all development runs.
