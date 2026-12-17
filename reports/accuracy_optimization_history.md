# Geopolitics Accuracy Optimization History

The reports below are separate, immutable runs. Each complete attempt contains `eval_summary.md`, `eval_results.json`, and `failures.json`. Attempt 005 was stopped after repeated Groq rate limits and has a status report instead of a partial accuracy score.

| Attempt | Change | Simple | Semantic | Hybrid | Rerank |
|---|---|---:|---:|---:|---:|
| Baseline | Earlier Groq rerank-only run | — | — | — | 0.16 |
| 001 | Grounded extractive fallback | 0.54 | 0.52 | 0.52 | 0.56 |
| 002 | Dense sentence evidence ranking | 0.54 | 0.52 | 0.52 | 0.56 |
| 003 | Semantic-only evidence selection | 0.52 | 0.52 | 0.58 | 0.58 |
| 004 | Cross-encoder evidence selection | 0.52 | 0.52 | 0.58 | 0.58 |
| 005 | Groq-paced generation | Incomplete | Incomplete | Incomplete | Incomplete |
| 006 | Section-aware evidence score | 0.54 | 0.54 | 0.52 | 0.56 |
| 007 | Preserve web headings; concise factual answers | 0.62 | 0.60 | 0.64 | 0.68 |
| 008 | Filter headings and support list answers | 0.62 | 0.60 | 0.64 | 0.68 |
| 009 | Preserve ranked evidence through LangGraph state | 0.66 | 0.68 | 0.72 | 0.74 |
| 010 | Add source metadata and targeted query expansion | 0.74 | 0.72 | 0.78 | **0.80** |
| 011 | Rank evidence with expanded queries | 0.82 | 0.80 | 0.86 | 0.88 |
| 012 | Diversify explicitly named sources and list evidence | 0.82 | 0.84 | 0.90 | 0.90 |
| 013 | Add query-aware identifiers and authorization retrieval | 0.90 | 0.88 | 0.94 | 0.96 |
| 014 | Rank synthesis evidence by source relevance | **0.92** | **0.90** | **0.96** | **0.98** |
| 015 | Exclude unanswerable controls from retrieval metrics; gate all methods | **0.92** | **0.90** | **0.96** | **0.98** |

Accuracy columns are answer accuracy as fractions (for example, `0.80` = 80%). The same 50-question dataset and deterministic answer checker were used for complete attempts. Starting with attempt 015, Hit@5 and MRR@5 exclude the five unanswerable controls, as required by the metric definition; those retrieval metrics are not directly comparable with attempts 001–014. Answer-accuracy scores remain comparable. Do not compare the incomplete attempt 005 with complete runs.

## Latest complete attempt: 015

| Method | Hit@5 | MRR@5 | Answer accuracy | Hallucination rate | Mean latency |
|---|---:|---:|---:|---:|---:|
| Simple | 0.933 | 0.767 | 0.920 | 0.000 | 511.9 ms |
| Semantic | 0.911 | 0.767 | 0.900 | 0.000 | 572.9 ms |
| Hybrid | 0.978 | 0.834 | 0.960 | 0.020 | 753.3 ms |
| Rerank | 0.956 | 0.764 | **0.980** | 0.000 | 1989.9 ms |

All four methods pass the configured Hit@5, MRR@5, answer-accuracy, and hallucination thresholds. The quality gate passes, including the rerank-vs-simple comparison. Retrieval metrics are averaged over 45 answerable questions; the five out-of-scope controls remain evaluated for answer correctness and hallucination, but have no expected retrieval target. Q41, on treaty law and state consent, remains a shared answer miss and is a candidate for improving the source corpus rather than weakening the evaluator.

## Individual attempt reports

- [001 — grounded extractive fallback](attempts/attempt_001_grounded_extractive/eval_summary.md)
- [002 — dense sentence evidence](attempts/attempt_002_dense_sentence_evidence/eval_summary.md)
- [003 — semantic evidence](attempts/attempt_003_semantic_only_evidence/eval_summary.md)
- [004 — cross-encoder answer evidence](attempts/attempt_004_cross_encoder_answer_evidence/eval_summary.md)
- [005 — incomplete Groq attempt](attempts/attempt_005_groq_paced_generation/attempt_status.md)
- [006 — section-aware evidence](attempts/attempt_006_section_aware_evidence/eval_summary.md)
- [007 — preserved headings](attempts/attempt_007_preserved_headings_single_fact/eval_summary.md)
- [008 — heading filtering and list answers](attempts/attempt_008_filter_headings_list_answers/eval_summary.md)
- [009 — ranked evidence state fix](attempts/attempt_009_ranked_evidence_state_fix/eval_summary.md)
- [010 — query expansion and metadata](attempts/attempt_010_query_expansion_and_metadata/eval_summary.md)
- [011 — expanded evidence ranking](attempts/attempt_011_expanded_evidence_ranking/eval_summary.md)
- [012 — explicit source diversity](attempts/attempt_012_explicit_source_diversity/eval_summary.md)
- [013 — source and answer coverage](attempts/attempt_013_explicit_source_and_answer_coverage/eval_summary.md)
- [014 — source-aware synthesis ranking](attempts/attempt_014_source_aware_synthesis_ranking/eval_summary.md)
- [015 — answerable retrieval and all-method gate](attempts/attempt_015_answerable_retrieval_and_all_method_gate/eval_summary.md)
