# Bridging the Script Gap
## Improving Cross-Lingual RAG for Roman Urdu Queries over English Institutional Documents

This study compares seven ways to retrieve English passages for Roman Urdu questions. The active source is the [COMSATS 2024–25 undergraduate admissions guide](https://ww2.comsats.edu.pk/ro/Prospectus/UG_Prospectus/Undergraduate-Guide-2024-25.pdf). The corpus covers Islamabad programs and shared admissions rules. It is a historical snapshot. Check current policies with the campus.

### Quick start

Run from the repository root in PowerShell. On this workstation the Python 3.11 installation is already prepared.

```powershell
$env:PYTHONUTF8="1"
. .\.env311\Scripts\Activate.ps1
python -m pytest -q
python -m src.smoke --smoke-test --mock-llm
python -m app.demo_gradio --smoke-test --mock-llm
```

If script execution is disabled, replace `python` with `.\.env311\Scripts\python.exe` and skip activation. The local demo prints its URL. Stop it with Ctrl+C.

The smoke run creates a fictional PDF, ten paired test questions, a hashed base encoder, tiny randomly initialized BERT and T5 models, and mock LLM outputs under `.smoke/`. It trains all three approaches and writes plots, tables and review records. Mock judge scores are fixed. Never report these numbers as experimental results.

### Week 1 — Environment and corpus

On a new Windows machine with Python 3.11, use the following commands. On Linux use `python3.11 -m venv .env311` and `source .env311/bin/activate`.

```powershell
py -3.11 -m venv .env311
. .\.env311\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
Copy-Item .env.example .env
```

For local GPU training use a CUDA-enabled Torch 2.6.0 build compatible with the host driver. Set LLM_API_KEY, LLM_BASE_URL and LLM_MODEL in the untracked .env file for real LLM calls. Use an OpenAI-compatible chat completions endpoint, including its API version path. For local Ollama use http://localhost:11434/v1, a nonempty dummy key and an installed chat model. Real calls can send questions and document excerpts to the configured provider.

The PDF and indexes already exist on this workstation. For a fresh clone download the source and run ingestion.

```powershell
Invoke-WebRequest https://ww2.comsats.edu.pk/ro/Prospectus/UG_Prospectus/Undergraduate-Guide-2024-25.pdf -OutFile data/raw_pdfs/Undergraduate-Guide-2024-25.pdf
python -m src.ingestion.parse_and_chunk
python -m src.ingestion.build_indexes
python -m src.ingestion.inspect_chunks --page 11
python -m src.ingestion.inspect_chunks --keyword scholarship
```

The page selection in configs/config.yaml retains 23 PDF pages and produces 29 chunks. The parser verifies the PDF checksum, reconstructs the 28 marked Islamabad programs on page 11 and extracts only Islamabad contacts on page 41. Some eligibility tables include multiple campuses. Confirm applicability against the original before labeling. Other PDFs use ordinary page-local extraction. Scans require OCR first. Windows are at most 450 tokenizer tokens with 50-token overlap within a page. Changing sources or the tokenizer requires fresh indexes and reviewed labels. Only load locally trusted BM25 pickle files.

### Week 2 — Freeze the human evaluation set

Write 100–150 questions in data/gold_test/gold_test.jsonl, one JSON object per line. The file starts empty to prevent accidental use of synthetic labels. The ten rows in gold_test_template.jsonl illustrate the schema on fictional data. Use real IDs from inspect_chunks. For example, a program-list question maps to `Undergraduate-Guide-2024-25:p11:0`.

Use unique query_id values, query_roman_urdu, query_type (clean or noisy), clean_pair_id (null for clean, corresponding clean ID for noisy), ground_truth_chunk_id and reference_answer. Keep intent, answer and evidence identical across spelling variants. Use balanced pairs for interpretable drops. Have a second reader check ambiguous labels. Freeze the set before generating training data.

```powershell
python -m src.evaluation.run_benchmark --pipelines base-A base-B base-C
```

### Week 3 — Generate and audit

The configured 1,800 pairs per chunk means **52,200 accepted examples** and at least 5,220 generation requests at ten per batch. Pilot a lower pairs_per_chunk value in a separate YAML file with `--config configs/pilot.yaml`. Use that option consistently. Short chunks can yield repetitive or unverifiable questions. Review a sample for answerability, distinctness and the requested 35% spelling noise. This rate is prompted, not measured.

```powershell
python -m src.data_gen.generate_synthetic
python -m src.data_gen.check_leakage
python -m src.data_gen.mine_hard_negatives
python -m src.data_gen.check_leakage
```

Generation resumes from accepted rows and stops after three consecutive empty batches. The guard compares normalized queries using Levenshtein similarity and token Jaccard at 0.90. It cannot detect every semantic paraphrase. Review hard negatives for valid alternative evidence. Mining samples three nonpositive hits from the top ten hybrid candidates when available.

### Week 4 — Train sequentially

```powershell
python -m src.training.train_embedder
python -m src.training.train_rewriter
python -m src.training.train_reranker
```

Training uses a seeded 10% synthetic query holdout and saves the lowest validation-loss checkpoint. E5 uses query and passage prefixes and MultipleNegativesRankingLoss. Training rebuilds the tuned index. LoRA uses FLAN-T5-base by default. Set rewriter to Qwen/Qwen2.5-0.5B-Instruct for causal tuning. Cross-encoder training uses binary logits. GPU training uses mixed precision and accumulation. Reduce batch_size and raise accumulation if necessary. Repeating a command resumes epoch checkpoints. Use separate models, data and results directories for changed experiments. Never resume across changed models or training sets.

#### Optional Modal T4

Use a separate CLI environment from the repository root. Modal costs and storage apply. The launcher uploads the four JSONL files for chunks, gold, pairs and labels to a persistent volume. It sends code and config separately and excludes .env. Run only with data approved for cloud processing. The launcher assumes default paths.

```powershell
python -m venv .modal-cli
.\.modal-cli\Scripts\python.exe -m pip install modal==1.7.1
.\.modal-cli\Scripts\python.exe -m modal setup
.\.modal-cli\Scripts\python.exe -m modal run modal_train.py --stage all
.\.modal-cli\Scripts\python.exe -m modal volume get roman-urdu-models /models/embedder_finetuned models/
.\.modal-cli\Scripts\python.exe -m modal volume get roman-urdu-models /models/rewriter_lora models/
.\.modal-cli\Scripts\python.exe -m modal volume get roman-urdu-models /models/reranker_finetuned models/
.\.modal-cli\Scripts\python.exe -m modal volume get roman-urdu-models /data/processed/faiss_finetuned.index data/processed/
.\.modal-cli\Scripts\python.exe -m modal volume get roman-urdu-models /data/processed/faiss_finetuned.sha256 data/processed/
```

For one job choose embedder, rewriter or reranker. Keep each final model directory directly under models/. Use a fresh volume name for unrelated experiments.

### Week 5 — Benchmark and review

**Primary spelling experiment.** For 120 rows, collect 90 independent clean questions and add one noisy variant for each of 30 randomly selected questions. Keep code-switching and meaning fixed when editing spelling. Use the same 30 pairs across every pipeline. Pick the variants before seeing retrieval results.

The benchmark automatically exports paired_noise.csv. To regenerate it from manual_review.csv run `python -m src.evaluation.paired_noise`. For each intent it computes clean score minus average noisy score. It reports the mean difference, counts of improved, unchanged and degraded intents, and percentile intervals from 10,000 bootstrap samples of the paired intents. A positive drop means worse retrieval under noise. The intervals describe variation across sampled questions, not training runs. Report the full-subset drops separately because unmatched questions can differ in difficulty.

```powershell
python -m src.evaluation.run_benchmark
python -m src.evaluation.plot_results
```

| ID | Retrieval pipeline |
|---|---|
| base-A | E5 cosine search |
| base-B | LLM translation then E5 |
| base-C | English hypothetical passage then E5 |
| A | Fine-tuned E5 |
| B | Local LoRA rewrite then base E5 |
| C | BM25 and base E5 fused by reciprocal rank, then reranked |
| A+C | Same reranking with tuned E5 |

Use --resume after interruptions with unchanged inputs and weights. Each pipeline warms up on five queries. Timing includes query transformation and retrieval, excludes answer generation, judging and loading, and synchronizes CUDA. Results include mean and p95 milliseconds, Recall@1, Recall@5 and MRR truncated at 15, with misses scored zero. Drops subtract noisy from clean scores. The judge rates evidence support independently of reference correctness. Check manual_review.csv against source pages and fill in manual_score.

The results directory holds per-query JSONL, results.csv, results.md, manual_review.csv and three PNG/PDF figure pairs. Preserve run directories before rerunning. Record GPU, provider, model revisions, seed and timing conditions. Remote LLM outputs can vary across runs.

### Week 6 — Demo

```powershell
python -m app.demo_gradio
```

Compare two pipelines in the browser. Answers use Roman Urdu and English with cited evidence. Try “Islamabad campus mein kon se programs offer hotay hain?” The demo runs pipelines sequentially to limit memory. The displayed latency excludes model loading. Before training, select the base pipelines only. Use --mock-llm to inspect local evidence without API calls.
