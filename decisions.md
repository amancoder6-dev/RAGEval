# Technical Decisions

This document records why the RAGEval implementation uses its current design and what alternatives were considered. The goal is a repeatable comparison of retrieval strategies, with an evaluation gate that reflects the benchmark's intended behavior rather than a favorable but misleading score.

## Benchmark and corpus

**Decision:** Use a pinned, cached corpus of public geopolitical sources and a fixed 50-question answer key with source paths, sections, evidence spans, and answerability labels.

**Why:** Versioned inputs make changes in retrieval and generation measurable across runs. Exact source metadata lets the benchmark distinguish a plausible answer from retrieval of the intended evidence. The out-of-scope questions explicitly test whether the system abstains when the corpus cannot answer.

**Alternative considered:** Fetching live documents during each evaluation would keep the corpus current, but introduces network variability and content drift. Documents are fetched separately and checksummed in the corpus manifest; evaluations use the cached copies.

## Chunking and retrieval strategies

Four methods are evaluated over the same questions:

1. **Simple chunking + dense retrieval** is the fixed-window baseline. It is straightforward and provides a useful control for measuring the value of more involved segmentation and search.
2. **Semantic chunking + dense retrieval** groups sentence sequences using embedding similarity. This aims to keep related context together, at the cost of more complex ingestion and embedding work.
3. **Semantic chunks + hybrid retrieval** fuses dense semantic search and sparse lexical search with reciprocal-rank fusion. Dense search can find paraphrases; sparse search is useful for exact names, article numbers, and domain terms. Fusion avoids depending on either signal alone.
4. **Hybrid candidates + cross-encoder reranking** scores query-candidate pairs jointly, improving query-specific ordering at additional inference latency. This is measured separately rather than assumed to be universally better.

**Why compare instead of selecting one strategy upfront:** Chunking and retrieval trade recall, ranking quality, latency, and implementation cost. Running all methods on the same corpus and ground truth makes those trade-offs visible. In attempt 015, hybrid retrieval led Hit@5 and MRR@5, while reranking led answer accuracy; that evidence supports keeping the alternatives measurable.

## Models and storage

**Decision:** Use `sentence-transformers/all-MiniLM-L6-v2` for dense embeddings and `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking.

**Why:** They provide a consistent local embedding/reranking path for repeatable runs without requiring a hosted inference API for each query. The cross-encoder is only used for the rerank method, so its accuracy and latency costs remain visible.

**Decision:** Use Qdrant's local in-memory mode by default, with cloud mode as an explicit configuration option.

**Why:** A fresh local index keeps evaluation isolated from remote service availability, credentials, and pre-existing collection state. Cloud support remains available for deployments that need it, but should not be a prerequisite for the reproducible benchmark.

## Answer generation and provider use

**Decision:** Make grounded extractive generation the default; make Groq/OpenAI-compatible generation opt-in with `--use-llm`.

**Why:** The extractive path removes provider nondeterminism, rate limits, and cost from the default regression run, and its citations can be traced to retrieved evidence. The optional LLM path remains available to assess production-style synthesis, but its results should be reported as a separate generation mode and not conflated with extractive benchmark scores.

**Trade-off:** Extractive answers can be less fluent and can fail to synthesize incomplete or dispersed evidence. The evaluation reports answer accuracy and hallucination separately so improvements in one do not conceal regressions in the other.

## Metrics and quality gate

**Decision:** Score Hit@5 and MRR@5 over answerable questions only. Continue to score answer correctness and hallucination behavior for all 50 questions, including the five out-of-scope controls.

**Why:** An out-of-scope question has no expected document or evidence location, so treating it as a retrieval miss incorrectly penalizes a valid abstention and distorts both retrieval metrics. The control questions remain essential for evaluating safe abstention; only source-retrieval metrics are not applicable to them.

**Decision:** Require all four methods to meet the configured retrieval, answer-accuracy, and hallucination thresholds, and retain the rerank-vs-simple regression check.

**Why:** A gate that checks only the designated best method can allow a regression in the other benchmarked methods to go unnoticed. The gate should protect the full comparison and ensure reranking provides a measurable improvement over its baseline. Thresholds remain in `eval/thresholds.json`; they are not lowered to make a run pass.

**Decision:** Measure hallucination rate as the share of responses with any detected unsupported content, while preserving the per-answer hallucination score in diagnostics.

**Why:** The threshold is defined as a rate of hallucinated responses. Averaging the amount of unsupported content instead would measure a different quantity and could make the gate appear to pass despite multiple affected answers.

**Evaluation caveat:** The current answer judge is deterministic token/phrase overlap, not human review or a semantic LLM judge. A passing result means the run clears this project's configured and repeatable checks; it is not a claim of 98% general factual accuracy in deployment.

## Reproducibility and observability

**Decision:** Save each complete benchmark under a unique `reports/attempts/` directory and retain per-question diagnostics.

**Why:** Immutable attempt reports make optimization history auditable and allow results to be compared without overwriting prior evidence. The root-level reports are convenient latest-run copies; the attempt directory is the historical record.

**Decision:** Use a typed LangGraph state and record request, retrieval/tool, and optional LLM traces.

**Why:** Explicit state makes node inputs and outputs inspectable and prevents pipeline data from silently disappearing between steps. Trace IDs, timings, retrieved source metadata, token counts, and estimated costs help diagnose failures and operational regressions. Provider credentials are loaded from environment configuration and are not part of reports.

## Current verified outcome

Attempt 015 used the same 50 questions and corpus as the preceding complete attempt. With answerable-only retrieval metrics, it passed the configured gate across all four methods:

| Method | Hit@5 | MRR@5 | Answer accuracy | Hallucination rate |
|---|---:|---:|---:|---:|
| Simple | 0.933 | 0.767 | 0.920 | 0.000 |
| Semantic | 0.911 | 0.767 | 0.900 | 0.000 |
| Hybrid | 0.978 | 0.834 | 0.960 | 0.020 |
| Rerank | 0.956 | 0.764 | 0.980 | 0.000 |

These are deterministic benchmark scores in extractive mode, not human- or LLM-judged production accuracy. See the [attempt 015 summary](reports/attempts/attempt_015_answerable_retrieval_and_all_method_gate/eval_summary.md), the [optimization history](reports/accuracy_optimization_history.md), and the [comparison report](reports/geopolitics_comparison.md) for per-question diagnostics and prior runs.
