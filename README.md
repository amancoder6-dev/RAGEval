# RAG Evaluation Harness

This repository implements a reproducible LangGraph RAG pipeline with simple, semantic, hybrid RRF, and cross-encoder reranking methods.

See [architecture.md](architecture.md) for the architecture and workflow diagrams, evaluation and safety checks, observability, and the latest verified quality-gate results.

## Run with uv

```powershell
cd "location"
uv sync
uv run python scripts/fetch_geopolitics_docs.py
uv run python eval/generate_geopolitics_questions.py
uv run pytest tests/test_pipeline.py
uv run python -m src.evaluation.runner --methods simple semantic hybrid rerank --thresholds eval/thresholds.json --run-name attempt_011_name
```

The runner creates a new, immutable `reports/attempts/<run-name>/` folder for each attempt. If `--run-name` is omitted, it creates a numbered attempt name. Root-level `reports/eval_summary.md`, `reports/eval_results.json`, and `reports/failures.json` mirror the latest completed run.

Groq generation is opt-in with `--use-llm`. Set `GROQ_API_KEY` in the workspace or parent `.env` file; the model defaults to `openai/gpt-oss-120b`. Provider rate limits can make LLM-enabled evaluations slow. Deterministic extractive generation is used by default. Local Qdrant in-memory mode is the default; set `QDRANT_MODE=cloud` to opt into configured cloud credentials.

See [accuracy_optimization_history.md](reports/accuracy_optimization_history.md) for run-by-run comparisons and [geopolitics_comparison.md](reports/geopolitics_comparison.md) for the latest analysis. Request traces are written to `logs/<trace-id>.jsonl`.

See [decisions.md](decisions.md) for the rationale behind the corpus, chunking and retrieval strategies, model choices, evaluation metrics, and quality gate.

See [project_technical_report.md](reports/project_technical_report.md) for the full implementation walkthrough, method comparison, attempt-by-attempt experiment history, threshold analysis, and limitations.

<!-- See [project_guide.md](reports/project_guide.md) for the recruiter-friendly end-to-end guide, experiment rationales, and line-numbered code walkthrough. -->
See [project_guide.md](reports/project_guide.md) for the end-to-end guide, and experiment rationales.
