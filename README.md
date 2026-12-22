# Roman Urdu retrieval for COMSATS Islamabad

[Report](submission/Report.pdf) · [PowerPoint](submission/Presentation.pptx) · [Slides PDF](submission/Slides.pdf) · [Model and data archives](https://github.com/saadjamil2662/comsats-roman-urdu-rag/releases/tag/v1.0.0)

How well can a student find an English policy using informal Roman Urdu? This project compares **three retrieval methods** on 185 AI-authored questions, including 46 spelling variants. The answer generator reads the first three passages and responds in both Roman Urdu and English.

| Pipeline | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---:|---:|---:|---:|
| C reranker | **67.0%** | 80.0% | 85.4% | .747 |
| D noise adaptation | 55.1% | 81.1% | **89.7%** | .691 |
| E adaptive fusion | 63.2% | **85.4%** | **89.7%** | **.750** |

Training used 52,200 synthetic pairs from six documents. The two held-out PDFs contributed 50 passages after fitting. C, D and E each achieved 87.5% top-five recall on their 40 questions. Qwen generated and graded answers. The study has no independent human accuracy assessment.

[Full analysis](split_run/REPORT.md) · [Test questions](split_run/eval.jsonl) · [Leakage audit](split_run/audit.json) · [Results and raw predictions](split_run/results/run) · [Source documents](expanded/manifest.json) · [Undergraduate guide](https://ww2.comsats.edu.pk/ro/Prospectus/UG_Prospectus/Undergraduate-Guide-2024-25.pdf)

## Three approaches

We kept the three highest Recall@3 methods from a broader experiment, keeping the original C, D and E identifiers for traceability. The 555 evaluations reuse saved rankings, answers and timings. Selection and reporting use the same benchmark, so this is a retrospective analysis.

- **C** reranks a hybrid keyword and semantic shortlist with a cross-encoder.
- **D** maps informal and clean spellings to the same fixed passage vectors.
- **E** learns to combine C, D and two internal E5 rankings. These internal components are necessary to reproduce the saved fusion weights.

[Presentation and viva guide](submission/Viva.md)

## Reproduce the results

Use Python 3.11 in a virtual environment. The first two commands work with the committed results, without GPUs or API credentials.

```sh
python -m pip install -r requirements.txt
python -m src.evaluation.compare_split
python restore.py
python -m src.data_gen.audit_split --config configs/split.yaml
```

The original v1 archives are shared with the earlier study. The restore script skips the unused rewrite adapter. It verifies the four archives against [SHA256SUMS](SHA256SUMS) and writes the released models and data under split_run. Back up local retraining changes before restoring. The archives contain the shared tuned E5, reranker, noise encoder, fusion parameters, search indexes and training examples. The base checkpoints come from Hugging Face on first use. Only use trusted model and index files.

## Run the comparison demo

Without credentials the app replays saved bilingual answers and searches local passages for new questions. For fresh answers, copy .env.example to .env and supply LLM_API_KEY, LLM_BASE_URL and LLM_MODEL for an OpenAI-compatible endpoint. The benchmark used Qwen2.5-14B-Instruct. The app sends the question and retrieved evidence to the configured endpoint. Never commit credentials.

```sh
python -m app.demo_gradio --config configs/split.yaml
```

Compare C, D and E side by side. Try “uapsc fndngs head ko ktne din me deni hn?” and inspect the citations. To review the recorded answers without a live endpoint, open [manual_review.csv](split_run/results/run/manual_review.csv).

## Training provenance

The final jobs used modal_split_generate.py, modal_split.py and modal_benchmark.py. These are experiment scripts tied to the original Modal volume, cached base models and earlier admissions pool. A fresh account needs those inputs before retraining. The release supplies the final examples and selected checkpoints for local use. Use a separate volume for new experiments. Source publications and third-party models retain their respective terms.

