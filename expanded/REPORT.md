# COMSATS Islamabad · Expanded retrieval benchmark

**Use C for mixed questions.** It found the labeled passage first on 118 of 160 queries and 27 of 40 questions about added documents. **Use D for admissions-guide questions when the scope is known.** D ranked first on 102 of the original 120 and averaged 4.9 ms. E improved on D for the new questions, but ran more slowly than C and scored lower overall.

[Training](https://modal.com/apps/saadjamil2662/main/ap-Q0khZVf50C7wljLM5bLzXv) · [Initial evaluation](https://modal.com/apps/saadjamil2662/main/ap-8hlCQXxI3kl7SuwVW6TTGZ) · [Completed evaluation](https://modal.com/apps/saadjamil2662/main/ap-rdrquAm8e7ug5SRgSZ0bV8) · [Methods and reproduction](README.md)

## Nine pipelines on the same 292 passages

All percentages below use one labeled passage per query. Original and new columns show top-one hits. All 160 queries include 40 noisy variants. The added documents include university-wide and HEC policies, so the transfer results mix new topics and new document formats.

| Method | Original /120 | New /40 | Recall@1 | Recall@5 | MRR@15 | Mean ms | Judge |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct E5 | 46 | 15 | 38.13% | 71.25% | .513 | 6.2 | .560 |
| Translate | 54 | 22 | 47.50% | 77.50% | .613 | 617.1 | .608 |
| HyDE | 49 | 18 | 41.88% | 75.00% | .562 | 1482.2 | .591 |
| A · Tuned E5 | 67 | 17 | 52.50% | 80.63% | .643 | 4.9 | .584 |
| B · LoRA rewrite | 61 | 9 | 43.75% | 74.38% | .564 | 136.5 | .569 |
| C · Hybrid reranking | 91 | 27 | 73.75% | 88.13% | .804 | 19.4 | .656 |
| A+C | 83 | 25 | 67.50% | 86.88% | .762 | 19.4 | .621 |
| D · Noise-trained query encoder | 102 | 5 | 66.88% | 80.63% | .736 | 4.9 | .624 |
| E · Adaptive rank fusion | 100 | 13 | 70.63% | 87.50% | .786 | 34.6 | .658 |

## Robustness and transfer

On the 30 noisy admissions questions, A, D and E ranked the label first 6, 22 and 21 times, respectively. On the ten noisy new-document questions, both D and E missed first place every time, while C succeeded seven times. Across 40 matched clean/noisy pairs the drop in Recall@5 was 42.5 percentage points for A, 30 for C, 12.5 for D and 17.5 for E. A small drop can reflect lower clean accuracy, so interpret both scores together.

D favored the original guide on 17 of 40 new questions. C did so only once. D learned against the original 29 passage vectors and E was calibrated on queries targeting those same passages. This is consistent with overspecialization. D also received extra training and a different negative pool, so its gains cannot be attributed solely to the consistency loss.

Against A, D gained 29.2 percentage points of Recall@1 on the original set (95% bootstrap interval +21.6 to +37.0) and lost 30.0 on transfer (−47.8 to −12.0). E gained 27.5 on original and lost 10.0 on transfer (−26.9 to +6.3 for transfer). These exploratory intervals group spelling pairs. No claim of statistical superiority between C and E is made.

## Verification and limitations

The 160 questions were AI-authored. The lexical audit found no normalized exact matches or collisions at 0.90 among 126,752 training and calibration strings. Semantic overlap and answer ambiguity remain possible. The original 120 influenced the study design. The new 40 come from additional documents and are a small transfer check. Qwen generated and scored bilingual answers. Its support scores can reward abstentions and do not measure correctness against the reference.

The first controller lost connectivity. The resumed job reused 320 scored rows and 132 HyDE rankings. Timing spans both sessions. The offline verification recomputed all ranks and aggregate metrics. An independent local inference pass reproduced the target ranks for direct E5, A, C, D and E on all 160 queries.

[Full metrics](results/run/results.csv) · [Question groups](results/run/cohorts.csv) · [Paired noise](results/run/paired_noise.csv) · [Bootstrap intervals](results/run/vs_tuned.csv) · [Answers and evidence](results/run/manual_review.csv) · [Source manifest](manifest.json) · [Leakage audit](audit.json)
