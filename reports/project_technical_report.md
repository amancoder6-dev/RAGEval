# RAGEval: Technical and Experiment Report

## Executive summary

RAGEval is a Python 3.11+ retrieval-augmented generation benchmark built with LangGraph, Qdrant, sentence-transformers, and an optional OpenAI-compatible LLM provider. It compares four retrieval pipelines against the same cached geopolitical corpus and 50-question answer key, records per-request traces, checks answer and abstention behavior, and enforces a CI quality gate.

The latest complete run, **attempt 015**, passes the configured quality gate for all four methods. It reports 92% simple, 90% semantic, 96% hybrid, and 98% rerank answer accuracy. These figures come from the deterministic extractive workflow and deterministic token/phrase-overlap judge. They are benchmark scores—not human-reviewed factual accuracy or a claim of equivalent production performance.

The most important evaluation correction was excluding five out-of-scope questions from Hit@5 and MRR@5: those questions have no correct retrieval target. They remain in answer-accuracy and hallucination/abstention evaluation. This corrected the retrieval denominator; it did **not** improve the generated answers or change the answer-accuracy scores.

## What the system does

The pipeline has two related workflows:

1. **Indexing:** fetch public source pages once, cache them as Markdown with URL and SHA-256 metadata, preserve document paths and heading hierarchy, create fixed and semantic chunks, and build dense and hybrid Qdrant collections.
2. **Question answering and evaluation:** run a question through one shared LangGraph workflow using the chosen retrieval method, produce an extractive answer (or optionally call an LLM), attach citations, record a trace, and compare the result with ground truth.

The corpus contains nine public sources covering the UN Charter, WTO trade principles, UN peacekeeping, the Vienna Convention on the Law of Treaties, ICJ, African Union, ICC, and Geneva Conventions. The test set contains 20 factual questions, 15 exact-identifier questions, 10 synthesis questions, and five out-of-scope controls.

See the repository [architecture and workflow](../architecture.md) for Mermaid diagrams and the [technical decisions](../decisions.md) for a shorter decision record.

## The four retrieval methods

All four methods share the corpus, question set, answer pipeline, and top-five result contract. The intention is to compare design choices rather than move the benchmark target.

| Method | Implementation | Why it is included | Attempt 015 result |
|---|---|---|---|
| **Simple** | Fixed 500-character windows with 50-character overlap; `all-MiniLM-L6-v2` embeddings; dense cosine search in `rag_simple`. | Transparent baseline: easy to build and fast to understand, but chunk boundaries may split a fact and dense search may miss exact wording. | Hit@5 0.933; MRR@5 0.767; answer 0.920; 512 ms mean retrieval/evidence latency. |
| **Semantic** | Sentence splitting; embed adjacent sentences; split at distances above the 85th percentile subject to 150-character minimum and 1,200-character maximum; dense cosine search in `rag_semantic`. | Tests whether topic-aware boundaries improve evidence coherence compared with fixed windows. Segmentation costs more work and is not guaranteed to improve every query. | Hit@5 0.911; MRR@5 0.767; answer 0.900; 573 ms. |
| **Hybrid** | Semantic chunks indexed with dense embeddings and `Qdrant/bm25` sparse vectors; dense and sparse prefetch are fused with reciprocal-rank fusion (RRF). | Dense retrieval helps with paraphrase; lexical BM25 helps exact names, article identifiers, and domain terms. RRF combines ranks without assuming scores from different retrieval systems are calibrated alike. | Hit@5 0.978; MRR@5 0.834; answer 0.960; 753 ms. |
| **Rerank** | Retrieve up to 20 hybrid candidates; score question/chunk pairs with `cross-encoder/ms-marco-MiniLM-L-6-v2`; return the top five. | Joint query-document scoring can reorder promising candidates using the complete query. It adds inference latency and can only improve ranking if relevant evidence was in its candidate pool. | Hit@5 0.956; MRR@5 0.764; answer 0.980; 1,990 ms. |

Query expansion and explicit source-diversity logic are applied to targeted query classes. Evidence ranking splits retrieved chunks into sentences, scores them against the expanded query, and selects answer material from the retrieved top five. It does not silently replace the retrieval metrics with evidence from an unmeasured corpus search.

### Why retain all four methods?

There is no single best strategy across all measured dimensions. Attempt 015 shows hybrid has the best retrieval metrics, while rerank has the best answer accuracy and highest latency. Keeping all four allows a reviewer to see accuracy/recall/latency trade-offs and protects against regressions in a baseline or alternative method.

## Code and implementation map

| Area | Key files | Responsibility |
|---|---|---|
| Settings | [`src/config.py`](../src/config.py) | Model IDs, local/cloud Qdrant configuration, provider settings, trace directory, and optional LLM flag. |
| Corpus acquisition | [`scripts/fetch_geopolitics_docs.py`](../scripts/fetch_geopolitics_docs.py), [`data/geopolitics_manifest.json`](../data/geopolitics_manifest.json) | Fetches public source pages, writes cached Markdown, and records checksums. |
| Parsing and chunking | [`src/ingestion/loader.py`](../src/ingestion/loader.py), [`src/ingestion/simple_chunker.py`](../src/ingestion/simple_chunker.py), [`src/ingestion/semantic_chunker.py`](../src/ingestion/semantic_chunker.py) | Preserves source and heading metadata; implements fixed and embedding-driven chunking. |
| Vector index | [`src/retrieval/indexer.py`](../src/retrieval/indexer.py) | Creates local Qdrant collections, computes dense vectors, adds sparse BM25 vectors, and uploads chunk payloads. |
| Search | [`src/retrieval/search.py`](../src/retrieval/search.py) | Query expansion, dense search, hybrid RRF, cross-encoder reranking, explicit-source diversity, and sentence-level evidence ranking. |
| Workflow | [`src/graph/state.py`](../src/graph/state.py), [`src/graph/nodes.py`](../src/graph/nodes.py), [`src/graph/workflow.py`](../src/graph/workflow.py) | Typed state and the retrieve → guardrail → generate → verify graph; answer selection and citations. |
| Safety and traces | [`src/guardrails.py`](../src/guardrails.py), [`src/observability.py`](../src/observability.py) | Pattern-based input blocks; JSONL request traces with tool calls, optional LLM token/cost details, and final answer. |
| Scoring and gate | [`src/evaluation/metrics.py`](../src/evaluation/metrics.py), [`src/evaluation/judge.py`](../src/evaluation/judge.py), [`src/evaluation/runner.py`](../src/evaluation/runner.py), [`eval/thresholds.json`](../eval/thresholds.json) | Hit@5, MRR@5, deterministic answer and support checks, report generation, and CI exit status. |
| Tests and CI | [`tests/test_pipeline.py`](../tests/test_pipeline.py), [`.github/workflows/rag_eval.yml`](../.github/workflows/rag_eval.yml) | Focused regression tests plus pull-request and main-branch evaluation. |

## Additional checks: evaluation, safety, and operations

### Evaluation checks

- **Hit@5:** whether any of the top five chunks matches the expected document and evidence span or expected section.
- **MRR@5:** reciprocal rank of the first matching chunk; earlier relevant evidence receives more credit.
- **Answer accuracy:** deterministic normalized token/phrase overlap with the ground-truth answer. For out-of-scope questions, only the expected `INSUFFICIENT_CONTEXT` abstention passes.
- **Hallucination rate:** fraction of responses with detected unsupported content, based on a lexical support heuristic against retrieved chunks.
- **Per-question diagnostics:** answer, expected answer, retrieved source/section/rank, retrieval correctness, answer correctness, and support result are persisted for failures and review.
- **Latency:** retrieval plus sentence-evidence ranking is measured per query; optional LLM token usage, latency, and estimated cost are recorded separately in traces.

### Safety and guardrails

- The input guardrail checks selected regex patterns for harmful/illegal requests and common attempts to override system/developer/safety instructions.
- The retrieved text is treated as untrusted reference data in the optional LLM prompt; the prompt asks the model to cite sources and abstain if context is not relevant.
- The default extractive path avoids invoking a generative provider during routine benchmark runs.
- Five out-of-scope controls check that the system abstains rather than invents answers.

These are useful defense and measurement layers, **not a comprehensive safety guarantee**. The input filter is pattern-based; the answer support check is lexical rather than semantic entailment; and the benchmark covers only its specified questions. The optional LLM path can still make errors despite its grounding instructions.

### Observability and reproducibility

Each request gets a trace ID and timestamp. JSONL traces capture user input, retrieval tool arguments/results and latency, the final answer, and—when an LLM is used—model, token counts, latency, output preview, and an estimated cost. Cost estimates are not provider billing records. Since traces include user input and output previews, log storage should be treated as potentially sensitive.

Each full benchmark run is saved to a unique `reports/attempts/<run-name>/` directory with JSON results, a Markdown summary, and failure diagnostics. Historical attempts are retained; root-level `reports/` files mirror the latest run. The corpus is cached and checksummed so the evaluator does not depend on fetching changing web pages during the run.

## Experiment history: every attempt

All complete attempts use the same 50-question data set and deterministic answer checker. The accuracy columns below are answer accuracy fractions; e.g. `0.80` means 80%.

| Attempt | Change / question investigated | Simple | Semantic | Hybrid | Rerank | What the run showed |
|---|---|---:|---:|---:|---:|---|
| Baseline (000) | Earlier rerank-only, Groq-enabled baseline. | — | — | — | 0.16 | Generation/provider failures obscured retrieval quality; later runs moved to deterministic extractive generation for reproducibility. |
| 001 | Added grounded extractive fallback. | 0.54 | 0.52 | 0.52 | 0.56 | Reduced reliance on a successful provider response, but answer evidence selection was still weak. |
| 002 | Dense sentence-level evidence ranking. | 0.54 | 0.52 | 0.52 | 0.56 | No answer-accuracy change; evidence scoring alone did not address passage relevance. |
| 003 | Tried semantic-only evidence selection. | 0.52 | 0.52 | 0.58 | 0.58 | Small hybrid/rerank gains, but the change did not consistently improve the dense methods. |
| 004 | Tried a cross-encoder for answer evidence. | 0.52 | 0.52 | 0.58 | 0.58 | Same answer scores as 003; applying a stronger scorer without fixing input/metadata issues was insufficient. |
| 005 | Groq-paced generation experiment. | Incomplete | Incomplete | Incomplete | Incomplete | Stopped after repeated rate limits; there is no valid score and it is not compared as a completed run. |
| 006 | Added section-aware evidence scoring. | 0.74 | 0.74 | 0.76 | 0.76 | Large answer improvement from section-aware selection, even though Hit@5 remained 0.70–0.84 under the old denominator. |
| 007 | Preserved web headings and targeted concise factual answers. | 0.62 | 0.60 | 0.64 | 0.68 | Hit@5 improved, but answer accuracy regressed; more retrieval context alone did not ensure the right sentence was selected. |
| 008 | Filtered headings and added list-answer handling. | 0.62 | 0.60 | 0.64 | 0.68 | Scores did not move from 007, showing that those changes alone did not fix the main ranking/state issue. |
| 009 | Fixed `ranked_evidence` being dropped by LangGraph state. | 0.66 | 0.68 | 0.72 | 0.74 | Making the typed state carry the selected evidence into generation raised all four methods. |
| 010 | Added source metadata and targeted query expansion. | 0.74 | 0.72 | 0.78 | 0.80 | Improved retrieval and answers; rerank first reached 80% answer accuracy. |
| 011 | Used the expanded query for sentence-level evidence ranking too. | 0.82 | 0.80 | 0.86 | 0.88 | Better alignment between retrieval intent and evidence selection produced broad gains. |
| 012 | Added explicit-source diversity and list evidence coverage. | 0.82 | 0.84 | 0.90 | 0.90 | Hybrid and rerank reached 90%; cross-source synthesis still needed better candidate selection. |
| 013 | Added query-aware exact identifiers, authorization queries, and answer coverage. | 0.90 | 0.88 | 0.94 | 0.96 | Fixed several exact-answer cases; rerank reached 96%. |
| 014 | Ranked synthesis evidence for each explicitly named source. | 0.92 | 0.90 | 0.96 | 0.98 | All methods reached 90% or higher answer accuracy. Under the old retrieval denominator rerank MRR still appeared below threshold. |
| 015 | Corrected retrieval metric eligibility; made the gate require all four methods to pass. | 0.92 | 0.90 | 0.96 | 0.98 | Corrected answerable-only retrieval metrics, and the stricter all-method gate passed. No answer-accuracy score changed from 014. |

### What changed across the optimization work

The progression was not simply “add a larger model.” It addressed distinct failure classes:

1. **Generation reliability:** use a grounded extractive fallback after provider rate limits made an LLM-dependent benchmark incomplete.
2. **Evidence selection:** score sentences, preserve heading/source metadata, and include the ranked-evidence field in the LangGraph state so the generator actually receives it.
3. **Query-to-retriever alignment:** expand domain-specific terms and use that expanded intent for evidence ranking as well as retrieval.
4. **Coverage:** reserve evidence for multiple sources named by synthesis questions, rather than letting one source consume the entire answer context.
5. **Exact response forms:** handle article identifiers, veto terminology, and list questions using evidence from the corpus.
6. **Measurement correctness:** exclude questions with no expected source from retrieval metrics, keep them in abstention/answer checks, and make the gate evaluate all methods.

### Why attempt 015 passes when attempt 014 did not

The configured thresholds are Hit@5 ≥ 0.86, MRR@5 ≥ 0.72, answer accuracy ≥ 0.84, and hallucination rate ≤ 0.05. The gate also requires rerank to outperform simple on at least one of Hit@5, answer accuracy, or MRR; attempt 015 extends the metric checks to **all four methods**.

Before attempt 015, Hit@5 and MRR@5 averaged over all 50 questions, including five out-of-scope questions with no expected source. Those controls contributed five zeroes to each retrieval metric. That was inconsistent with the metric definition and depressed scores. Attempt 014 therefore reported rerank MRR as 0.687 and failed the 0.72 threshold. On the 45 answerable questions, the same attempt's rerank MRR was 0.764. Attempt 015 corrected the denominator and measured:

| Method | Hit@5 threshold | MRR@5 threshold | Answer threshold | Hallucination threshold | Result |
|---|---:|---:|---:|---:|---|
| Simple | 0.933 ≥ 0.86 | 0.767 ≥ 0.72 | 0.920 ≥ 0.84 | 0.000 ≤ 0.05 | Pass |
| Semantic | 0.911 ≥ 0.86 | 0.767 ≥ 0.72 | 0.900 ≥ 0.84 | 0.000 ≤ 0.05 | Pass |
| Hybrid | 0.978 ≥ 0.86 | 0.834 ≥ 0.72 | 0.960 ≥ 0.84 | 0.020 ≤ 0.05 | Pass |
| Rerank | 0.956 ≥ 0.86 | 0.764 ≥ 0.72 | 0.980 ≥ 0.84 | 0.000 ≤ 0.05 | Pass |

Rerank beats simple on answer accuracy (0.980 vs. 0.920). The thresholds were not reduced. The five out-of-scope controls still count in answer accuracy and hallucination rate and all four methods abstained correctly.

**Comparability warning:** Attempt 015 Hit@5/MRR@5 values are not directly comparable to attempts 000–014 because the older runs included the five unanswerable controls in those averages. Answer-accuracy values are comparable because the question set and answer checker did not change.

## Limitations and remaining work

- Q41 (treaty law and state consent) remains a shared answer miss. The current cached Vienna Convention source is primarily introductory commentary and does not provide the most direct operative provisions for the benchmark's formulation. Improve the source coverage before adding more query-specific answer rules.
- The answer judge is deterministic token/phrase overlap. It is reproducible and inexpensive, but can award partial semantic matches or reject valid paraphrases. Human-reviewed samples or a separately calibrated semantic judge would give stronger external validity.
- Faithfulness is based on substantial-word overlap, not claim-level entailment. The reported hallucination rate should be interpreted as a regression signal, not exhaustive factual verification.
- Regex guardrails cover selected patterns only. They are not a general-purpose policy engine or an adversarially robust prompt-injection defense.
- Reranking has the strongest answer accuracy but is materially slower in this benchmark; choose it where the measured answer gain justifies the latency.
- Attempt 015 runs in deterministic extractive mode. Optional Groq evaluation is slower, subject to rate limits, and must be reported separately rather than merged into these results.

## Reproduce the latest evaluation

From the repository root, with `uv` installed:

```powershell
uv sync
uv run pytest tests/test_pipeline.py
uv run python -m src.evaluation.runner --methods simple semantic hybrid rerank --thresholds eval/thresholds.json --run-name attempt_016_reproduction
```

The runner writes a new report directory and exits `0` only when the configured quality gate passes; it exits `1` when the gate fails.

## Detailed reports

- [Attempt-by-attempt accuracy history](accuracy_optimization_history.md)
- [Latest method comparison](geopolitics_comparison.md)
- [Attempt 015 summary](attempts/attempt_015_answerable_retrieval_and_all_method_gate/eval_summary.md)
- [Attempt 015 full results](attempts/attempt_015_answerable_retrieval_and_all_method_gate/eval_results.json)
- [Attempt 015 failure diagnostics](attempts/attempt_015_answerable_retrieval_and_all_method_gate/failures.json)
- [Technical decisions](../decisions.md)
- [Architecture and workflow](../architecture.md)
