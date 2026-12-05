# RAG Evaluation

Evaluate a RAG API against reference answers grounded in PDFs. The pipeline collects answers and retrieved passages, scores them with Ragas, and reports averages overall and by question type.

The generated test set is in `evals/datasets/generated.jsonl`. In `evals/experiments/`, `raw_responses.jsonl` contains the RAG API responses (along with status codes, elapsed time, and retry details). `scores.jsonl` contains the Ragas scores.

## Source files

- [generate_dataset.py](generate_dataset.py) samples PDFs from the manifest and uses OpenAI to generate questions and reference answers with supporting excerpts.
- [collect_responses.py](collect_responses.py) sends each question to the RAG API and saves the answers as JSONL.
- [evaluate.py](evaluate.py) uses Ragas to score faithfulness, context precision, context recall, and factual correctness.
- [analyze_results.py](analyze_results.py) reads `evals/experiments/scores.jsonl` and prints question counts and average scores by question type and overall.
- [rag_client.py](rag_client.py) handles RAG API communication and caching.

## Setup

Use Python 3.12 or newer and `uv`. For a fresh setup, run the following from the project root.

```sh
uv sync
cp .env.example .env
```

Fill in `RAG_API_URL`, `RAG_API_KEY`, and `OPENAI_API_KEY` in `.env`.

## Run the evaluation

```sh
uv run collect_responses.py
uv run evaluate.py
uv run analyze_results.py
```

The scripts read questions from `evals/datasets/generated.jsonl` and save raw responses and scores under `evals/experiments/`.

Collection and scoring skip questions already in their output files. Both accept `--limit` to process a subset and `--input` and `--output` to use separate files. Use `--help` for more information.

## Generate a question set

Put the source PDFs in `docs/` (Filenames have to be in `001 - Example.pdf` format, and make sure they match the entries in `document_manifest.csv`).

```sh
uv run generate_dataset.py --question-count 100
```

This replaces `evals/datasets/generated.jsonl`. Pass `--output` to save the new dataset separately.
