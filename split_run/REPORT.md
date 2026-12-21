# COMSATS Islamabad Roman Urdu retrieval

**Use E for the three-passage answer generator.** It put the labeled passage in context for 158 of 185 queries. C did so for 148. The difference was 5.4 percentage points, with a paired 95% bootstrap interval of 0.5 to 10.5 points. C led for a single search result. D offered the fastest retrieval among the three leading systems.

## Full benchmark

Recall is the percentage of queries with the labeled passage in the first k results. MRR counts misses beyond rank 15 as zero. Times measure mean retrieval latency on Modal, excluding final answer generation and judging.

| Pipeline | Top 1 | Top 3 | Top 5 | MRR | Held top 5 | Mean ms | Faithfulness |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base A · dense | 40.0% | 63.2% | 72.4% | .529 | 70.0% | 5.0 | .582 |
| Base B · translation | 49.7% | 73.0% | 78.9% | .633 | 82.5% | 541.4 | .636 |
| Base C · HyDE | 42.2% | 64.3% | 74.1% | .555 | 65.0% | 1598.7 | .580 |
| A · tuned dense | 45.4% | 69.7% | 77.3% | .591 | 85.0% | 5.0 | .631 |
| B · LoRA rewrite | 39.5% | 61.1% | 71.9% | .531 | 52.5% | 153.4 | .570 |
| C · reranker | **67.0%** | 80.0% | 85.4% | .747 | **87.5%** | 19.7 | .634 |
| A+C | 63.8% | 77.8% | 83.8% | .724 | **87.5%** | 20.1 | .616 |
| D · noise-adapted encoder | 55.1% | 81.1% | **89.7%** | .691 | **87.5%** | 5.0 | **.706** |
| E · adaptive fusion | 63.2% | **85.4%** | **89.7%** | **.750** | **87.5%** | 36.9 | .699 |

## What changed

On the **same 160 queries** as before, E retrieved the target in its first three results 137 times, down from 138. Its top-one rate dropped from 70.6% to 64.4%. Its top-five rate increased from 87.5% to 88.8%. C's top-three rate fell from 86.9% to 79.4%. Keep the earlier checkpoints for comparison.

The gains were concentrated in the 25 queries about the five newly trained documents. E's top-one recall rose from 40% to 80% and D's from 16% to 76%. This subset contains 19 distinct intents. It measures adaptation to the new material. The 120 admissions queries still dominate the historical benchmark. The run changed the document mix, training examples and calibration split together, so these comparisons cannot isolate a single cause.

On 46 noisy queries, D and E both found the target in their first five results 37 times versus 29 for C. On the 46 matched clean counterparts, D and E each succeeded 42 times and C succeeded 44 times.

## Unseen documents

Migration and Plagiarism contributed 50 passages. They entered the search index only after all models and fusion weights were frozen. The 40 held-out questions include 30 intents and 10 noisy variants. Fifteen appeared in the earlier evaluation and 25 were newly authored. C, A+C, D and E each retrieved 35 of 40 targets in the top five. D placed 32 in the answer context, E placed 31 and C placed 29. This sample cannot establish a reliable winner across documents.

Related topics occur in other documents. Excluding target passages sharing any ten consecutive normalized words with training text leaves 37 queries. D retrieved 33 of 37 in the top five, C and E each retrieved 32. This checks literal overlap only. The split controls project fine-tuning and cannot establish foundation-model pretraining exposure.

## Training and audit

One A100 generated 44,000 candidates with Qwen2.5-14B-Instruct. After screening, 41,299 new pairs and 10,901 earlier admissions pairs supplied 52,200 unique normalized Roman Urdu queries. Of 242 available training passages, 241 supplied positives. The remaining passage was a distribution list. Every retained evidence span occurs in its source after normalization. This check does not guarantee semantic correctness.

A, B and C started from their base models and used 46,980 fitting queries and 4,620 validation queries. Another 600 were reserved for E. Each reranking query has one positive and three mined negatives. D used 46,565 perturbation pairs and 393 validation pairs. E calibrated on 592 usable pairs, or 1,184 inputs. The audit checked source membership and screened normalized queries against the evaluation set using edit similarity and token Jaccard at 0.90. No flagged matches remained. Paraphrases can pass these checks.

The evaluation is AI-authored and uses a single target passage per question. Other passages may contain valid answers. Qwen generated and judged the answers. Faithfulness measures estimated support in retrieved text and is not independently verified answer accuracy. Bootstrap intervals resample clean intents with their variants 10,000 times. They do not account for document selection, multiple comparisons or training-seed variance.

## Files and reproduction

[Split](split.json) · [Selection](selection.json) · [Audit](audit.json) · [Evaluation](eval.jsonl) · [Summary](results/run/results.csv) · [Cohorts](results/run/cohorts.csv) · [Matched comparisons](results/run/comparison.csv) · [Noise pairs](results/run/paired_noise.csv) · [Answer review](results/run/manual_review.csv)

From the project root, run `python -m src.data_gen.audit_split --config configs/split.yaml` and `python -m src.evaluation.compare_split` to recheck the local exports. The Modal jobs use the existing cui-roman-experiment volume, cached base models and prior admissions pool. They resume completed stages in split-v2. Use a fresh volume directory for a separate experiment.

[Generation](https://modal.com/apps/saadjamil2662/main/ap-hT3iFPEk4XLhsIX7nedAdT) · [Training](https://modal.com/apps/saadjamil2662/main/ap-6vL3PCfsIYJDBi526wJbA2) · [Benchmark](https://modal.com/apps/saadjamil2662/main/ap-WJRkAa7XBanojHvuzO2LuV)
