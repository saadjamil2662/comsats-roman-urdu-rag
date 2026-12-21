# Roman Urdu retrieval for COMSATS Islamabad

[Report](submission/Report.pdf) · [PowerPoint](submission/Presentation.pptx) · [Slides PDF](submission/Slides.pdf) · [All trained components and data](https://github.com/saadjamil2662/comsats-roman-urdu-rag/releases/tag/v1.0.0)

How well can a student find an English policy using informal Roman Urdu? This project compares **nine pipelines** on 185 AI-authored questions, including 46 spelling variants. The answer generator reads the first three passages and responds in both Roman Urdu and English.

| Pipeline | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---:|---:|---:|---:|
| Dense baseline | 40.0% | 63.2% | 72.4% | .529 |
| Translation | 49.7% | 73.0% | 78.9% | .633 |
| HyDE | 42.2% | 64.3% | 74.1% | .555 |
| A tuned E5 | 45.4% | 69.7% | 77.3% | .591 |
| B LoRA rewrite | 39.5% | 61.1% | 71.9% | .531 |
| C reranker | **67.0%** | 80.0% | 85.4% | .747 |
| A+C | 63.8% | 77.8% | 83.8% | .724 |
| D noise adaptation | 55.1% | 81.1% | **89.7%** | .691 |
| E adaptive fusion | 63.2% | **85.4%** | **89.7%** | **.750** |

Training used 52,200 synthetic pairs from six documents. The two held-out PDFs contributed 50 passages after fitting. C, A+C, D and E each achieved 87.5% top-five recall on their 40 questions. Qwen generated and graded answers. The study has no independent human accuracy assessment.

[Full analysis](split_run/REPORT.md) · [Test questions](split_run/eval.jsonl) · [Leakage audit](split_run/audit.json) · [Results and raw predictions](split_run/results/run) · [Source documents](expanded/manifest.json) · [Undergraduate guide](https://ww2.comsats.edu.pk/ro/Prospectus/UG_Prospectus/Undergraduate-Guide-2024-25.pdf)

## Reproduce the results

Use Python 3.11 in a virtual environment. The first two commands work with the committed results, without GPUs or API credentials.

```sh
python -m pip install -r requirements.txt
python -m src.evaluation.compare_split
python restore.py
python -m src.data_gen.audit_split --config configs/split.yaml
```

The restore command verifies the four archives against [SHA256SUMS](SHA256SUMS) and writes the released models and data under split_run. Back up local retraining changes before restoring. The archives contain the fine-tuned E5, FLAN-T5 adapter, reranker, noise encoder, fusion parameters, search indexes and training examples. The base checkpoints come from Hugging Face on first use. Only use trusted model and index files.

## Run the comparison demo

Copy .env.example to .env and supply LLM_API_KEY, LLM_BASE_URL and LLM_MODEL for an OpenAI-compatible endpoint. The benchmark used Qwen2.5-14B-Instruct. The app sends the question and retrieved evidence to the configured endpoint. Never commit credentials.

```sh
python -m app.demo_gradio --config configs/split.yaml
```

Select any two of the nine pipelines. Try “uapsc fndngs head ko ktne din me deni hn?” and inspect the citations. To review the recorded answers without a live endpoint, open [manual_review.csv](split_run/results/run/manual_review.csv).

## Training provenance

The final jobs used modal_split_generate.py, modal_split.py and modal_benchmark.py with the split flag. These are experiment scripts tied to the original Modal volume, cached base models and earlier admissions pool. A fresh account needs those inputs before retraining. The release supplies the final examples and selected checkpoints for local use. Use a separate volume for new experiments. Source publications and third-party models retain their respective terms.

[Earlier seven-pipeline workflow](ORIGINAL.md) · [Earlier 160-question study](expanded/REPORT.md)
