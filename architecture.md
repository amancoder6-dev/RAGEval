# Architecture and Workflow

RAGEval is a reproducible retrieval-augmented generation (RAG) benchmark. It builds a local searchable index from a versioned geopolitics corpus, runs four retrieval strategies through one LangGraph workflow, and evaluates retrieval quality, answer quality, safety behavior, and operational signals.

> **Latest verified run:** Attempt 015 passed the configured quality gate. Results use deterministic extractive generation and the project's deterministic answer checker; they are benchmark scores, not human- or LLM-judged production accuracy.

## At a glance

```mermaid
flowchart LR
    Docs[Public source documents] --> Fetch[Fetch and checksum]
    Fetch --> Corpus[Cached Markdown corpus]
    Corpus --> Loader[Markdown loader<br/>preserves path and headings]
    Loader --> Chunkers[Simple and semantic chunkers]
    Chunkers --> Dense[Dense Qdrant collections]
    Chunkers --> Hybrid[Hybrid Qdrant collection<br/>dense + BM25 sparse]

    Query[Question + retrieval method] --> Graph[LangGraph RAG workflow]
    Dense --> Graph
    Hybrid --> Graph
    Graph --> Answer[Grounded answer + citations]
    Graph --> Trace[Per-request JSONL trace]

    Questions[50-question ground truth] --> Eval[Evaluation runner]
    Dense --> Eval
    Hybrid --> Eval
    Eval --> Metrics[Hit@5, MRR@5<br/>Answer accuracy, hallucination]
    Metrics --> Gate[Threshold gate<br/>all four methods]
    Gate --> Reports[Attempt reports]
    Gate --> CI[GitHub Actions pass/fail]
```

## Indexing workflow

1. `scripts/fetch_geopolitics_docs.py` downloads the selected public sources and writes their URLs and SHA-256 hashes to `data/geopolitics_manifest.json`.
2. The fetched Markdown is cached in `data/geopolitics_docs/`. Benchmark runs use these local files rather than fetching live content.
3. `load_markdown_docs` extracts content while keeping document paths and heading hierarchy as chunk metadata.
4. The indexer creates:
   - `rag_simple` from fixed-size, overlapping 500-character chunks.
   - `rag_semantic` from sentence groups segmented using adjacent-sentence embedding distances.
   - `rag_hybrid` from the semantic chunks, with named dense vectors and BM25 sparse vectors.
5. Qdrant runs in local in-memory mode by default. Cloud mode is optional.

The semantic chunks are reused for hybrid retrieval and reranking; the comparison isolates retrieval strategy rather than changing the source corpus between methods.

## Request workflow

```mermaid
flowchart TD
    Start[Question + method] --> Retrieve[Retrieve top 5 chunks]
    Retrieve --> Evidence[Rank sentence-level evidence]
    Evidence --> Guard{Guardrail blocks input?}
    Guard -- Yes --> Refuse[Return refusal]
    Guard -- No --> Generate[Generate grounded answer]
    Generate --> Verify[Check answer terms against retrieved context]
    Refuse --> Trace[Finalize trace and write JSONL]
    Verify --> Trace
    Trace --> Result[Answer, citations, trace ID]
```

The workflow is implemented as a typed LangGraph state with explicit retrieval, guardrail, generation, and verification stages.

### Retrieval methods

| Method | Retrieval path | Why it is included |
|---|---|---|
| `simple` | Fixed-window chunks + dense cosine search | Low-complexity baseline |
| `semantic` | Similarity-based sentence chunks + dense cosine search | Tests whether semantically coherent chunks help |
| `hybrid` | Semantic chunks + dense and BM25 prefetch + reciprocal-rank fusion | Combines paraphrase matching with exact-term matching |
| `rerank` | Hybrid candidate retrieval + cross-encoder scoring | Tests query-specific ordering and its latency cost |

Targeted query expansion and source-diversity logic support questions that name multiple documents or ask for specific geopolitical identifiers. All methods return at most five final chunks; sentence-level evidence ranking then selects answer material from those chunks.

## Checks and controls

| Area | Implemented check | What it does—and does not—guarantee |
|---|---|---|
| Input guardrails | Pattern checks for selected harmful/illegal topics and common instruction-override attempts | Blocks recognized patterns before generation. This is a lightweight regex guardrail, not comprehensive content moderation or prompt-injection detection. |
| Grounded generation | Extractive answer is the default; optional LLM prompt treats retrieved text as untrusted reference data and requests citations | Keeps the default benchmark deterministic. Prompt wording alone cannot guarantee an optional model will always obey. |
| Answer verification | Checks substantial answer words against retrieved chunk text; records `is_grounded` and unsupported terms | A lexical heuristic, not a semantic entailment proof. It can miss paraphrased unsupported claims or flag valid paraphrases. |
| Retrieval evaluation | Hit@5 and MRR@5 use expected source/evidence metadata, over answerable questions only | Out-of-scope questions have no retrieval target; they remain included in answer and abstention evaluation. |
| Answer evaluation | Deterministic normalized token/phrase overlap against expected answers | Reproducible, but less expressive than expert review or a validated semantic judge. |
| Abstention controls | Five out-of-scope questions expect `INSUFFICIENT_CONTEXT` | Tests this benchmark's known out-of-scope cases; does not establish coverage of every unsupported question. |
| Hallucination metric | Measures the fraction of responses with detected unsupported content | Based on the lexical faithfulness heuristic above; not a claim of exhaustive hallucination detection. |
| Quality gate | Requires all four methods to meet configured Hit@5, MRR@5, answer-accuracy, and hallucination thresholds, plus rerank-vs-simple improvement | Fails the runner with exit code 1 when requirements are not met. Thresholds live in `eval/thresholds.json`. |
| Per-run evidence | Saves immutable attempt JSON, Markdown summary, and failure diagnostics | Preserves prior benchmark results instead of replacing the attempt history. |
| Request observability | Writes trace ID, timestamp, user input, tool arguments/results/latency, optional LLM token usage/cost estimate, final answer, and measured latency | Cost is estimated, not billed cost. Traces contain user input and answer previews; protect logs accordingly. |
| CI | Runs the test suite and full 50-question × four-method evaluation on pull requests and pushes to `main` | Uses the same configured gate as local evaluation and publishes the summary in GitHub Actions. |

## Evaluation and CI workflow

```mermaid
flowchart LR
    Change[Code or corpus change] --> Tests[Unit tests]
    Tests --> Run[50 questions × 4 methods]
    Run --> Retrieval[Answerable-only Hit@5 and MRR@5]
    Run --> Generation[Answer accuracy across all questions]
    Run --> Safety[Abstention and hallucination checks]
    Retrieval --> Gate[Configured all-method gate]
    Generation --> Gate
    Safety --> Gate
    Gate -->|Pass| Green[CI succeeds]
    Gate -->|Fail| Red[CI fails with exit 1]
    Run --> Reports[Immutable attempt + diagnostics]
```

The five out-of-scope controls are excluded from Hit@5 and MRR@5 because they have no expected source location. They still count toward answer accuracy and hallucination/abstention checks. This avoids treating a correct abstention as a retrieval miss.

## Attempt 015 result

The latest complete run used the same 50-question benchmark and passed the configured gate:

| Method | Hit@5 | MRR@5 | Answer accuracy | Hallucination rate |
|---|---:|---:|---:|---:|
| Simple | 0.933 | 0.767 | 0.920 | 0.000 |
| Semantic | 0.911 | 0.767 | 0.900 | 0.000 |
| Hybrid | 0.978 | 0.834 | 0.960 | 0.020 |
| Rerank | 0.956 | 0.764 | 0.980 | 0.000 |

See the [attempt 015 summary](reports/attempts/attempt_015_answerable_retrieval_and_all_method_gate/eval_summary.md), the [accuracy history](reports/accuracy_optimization_history.md), and the [technical decisions](decisions.md) for run details and design rationale.

## Run it locally

From the repository root:

```powershell
uv sync
uv run pytest tests/test_pipeline.py
uv run python -m src.evaluation.runner --methods simple semantic hybrid rerank --thresholds eval/thresholds.json
```

See the [README](README.md) for corpus setup, optional Groq generation, and Qdrant configuration.
