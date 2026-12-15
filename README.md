 # RAG Evaluation Harness

This repository implements a reproducible LangGraph RAG pipeline with simple, semantic, hybrid RRF, and cross-encoder reranking methods.

## Run with uv

```powershell
cd RAGEval
uv sync
Copy-Item .env.example .env  # optional
uv run python eval/generate_seed_questions.py
uv run python scripts/fetch_docs.py
uv run pytest tests/test_pipeline.py
uv run python -m src.evaluation.runner --methods simple semantic hybrid rerank --thresholds eval/thresholds.json
```

Set `GROQ_API_KEY` in `.env` to enable Groq generation. The default model is `openai/gpt-oss-120b`.

Reports are written to `reports/eval_summary.md`, `reports/eval_results.json`, and `reports/failures.json`. Traces are written to `logs/<trace-id>.jsonl`.