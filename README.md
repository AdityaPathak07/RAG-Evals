# RAG AI Lab

A PDF question-answering project using LangChain, PostgreSQL/pgvector, OpenAI
embeddings, and Gemini. It includes a small evaluation harness that checks
retrieval quality and uses Groq as an LLM judge for answer correctness and
faithfulness.

## Requirements

- Python 3.10 or later
- PostgreSQL with pgvector, reachable at `localhost:6024`
- API keys for OpenAI, Google Gemini, and Groq

The database URL and vector-store table name are currently configured in
`main.py` and `ingest.py`. The database must be available before ingestion,
querying, or evaluation.

## Setup

Run these commands from the project directory in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root:

```dotenv
OPENAI_API_KEY=your_openai_key
GOOGLE_API_KEY=your_google_key
GROQ_API_KEY=your_groq_key
# Optional; defaults to openai/gpt-oss-120b
GROQ_MODEL=openai/gpt-oss-120b
```

Do not commit `.env` or share its values.

## Add PDFs and ingest

Place PDFs you are authorized to use in `PDF\`. Then, with the database running,
ingest the files:

```powershell
python ingest.py
```

Ingestion uses OpenAI embeddings and creates/populates the configured vector
table. The current script is not designed as a repeatable migration; check the
table before running ingestion again.

## Ask a question

Run the sample query:

```powershell
python main.py
```

The `run_rag(query, k=5)` function in `main.py` can also be imported by other
Python code. It returns an answer, retrieved documents, and their combined
context.

## Run the evaluation

The dataset is `eval_dataset.json`. Expected PDF page numbers use zero-based
page indices, matching the loader metadata.

Start with two questions and save a separate smoke-test report:

```powershell
python -m evaluation.evaluator --limit 2 --output reports\smoke_results.json
```

If that succeeds, run the full dataset:

```powershell
python -m evaluation.evaluator
```

The full report is written to `reports\results.json`. It includes per-question
answers, retrieved PDF/page metadata, retrieval metrics, Groq judge scores and
reasons, plus aggregate metrics:

- **Hit@k**: fraction of questions with an expected PDF/page in the top *k*.
- **MRR@k**: mean reciprocal rank of the first matching PDF/page.
- **Correctness**: semantic comparison of the generated answer to the expected
  answer.
- **Faithfulness**: whether the generated answer is supported by retrieved
  context.

The default pass threshold for correctness and faithfulness is `0.7`; change it
with `--pass-threshold`. The evaluator sends questions, reference answers,
generated answers, and retrieved context to Groq for judging.

## Data and GitHub safety

The `.gitignore` excludes `.env`, the local virtual environment, PDFs, generated
JSON reports, and Python caches. Keep private
or copyrighted PDFs and generated reports local. Review and redact
`eval_dataset.json` before publishing it, since it is not ignored and may
contain information derived from personal documents.

## Project layout

```text
PDF/                         Local source PDFs (ignored by Git)
evaluation/
  evaluator.py               Evaluation runner
  faithfulness.py            Groq correctness/faithfulness judge
  report.py                  Aggregate and per-question report
  retrieval_metrics.py       Hit@k and MRR@k
eval_dataset.json            Evaluation questions and references
ingest.py                    PDF loading, chunking, and vector ingestion
main.py                      RAG retrieval and answer generation
reports/                     Local evaluation output (JSON ignored by Git)
```
