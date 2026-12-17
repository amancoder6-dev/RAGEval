# Geopolitics RAG Chunking Comparison

**Corpus:** 9 authoritative public geopolitics documents  
**Ground truth:** 50 questions (20 factual, 15 exact identifier, 10 multi-section synthesis, 5 out-of-scope controls)  
**Evaluation:** 50 questions × 4 retrieval methods  
**Latest complete run:** Attempt 015

**Quality gate:** PASS

## Executive summary

All four methods pass the configured quality thresholds on the unchanged 50-question benchmark. Answer accuracy is 92% for simple, 90% for semantic, 96% for hybrid, and 98% for rerank. Hybrid search has the strongest answerable-question Hit@5 and MRR@5; reranking has the strongest answer accuracy. The answer score is from the deterministic benchmark checker, not a human or LLM evaluation.

| Method | Retrieval Hit@5 | MRR@5 | Answer Accuracy | Hallucination Rate | Avg Retrieval Latency |
|---|---:|---:|---:|---:|---:|
| Simple chunking | 0.933 | 0.767 | 0.920 | 0.000 | 511.9 ms |
| Semantic chunking | 0.911 | 0.767 | 0.900 | 0.000 | 572.9 ms |
| Hybrid RRF | 0.978 | 0.834 | 0.960 | 0.020 | 753.3 ms |
| Hybrid RRF + reranking | 0.956 | 0.764 | 0.980 | 0.000 | 1989.9 ms |

## Accuracy by category

| Category | Simple Hit@5 / Answer | Semantic Hit@5 / Answer | Hybrid Hit@5 / Answer | Rerank Hit@5 / Answer |
|---|---:|---:|---:|---:|
| Single-hop factual | 0.950 / 0.950 | 0.950 / 0.900 | 1.000 / 0.950 | 1.000 / 1.000 |
| Exact identifier | 0.933 / 0.933 | 0.933 / 0.933 | 1.000 / 1.000 | 0.933 / 1.000 |
| Multi-section synthesis | 0.900 / 0.800 | 0.800 / 0.800 | 0.900 / 0.900 | 0.900 / 0.900 |
| Out-of-scope control | N/A / 1.000 | N/A / 1.000 | N/A / 1.000 | N/A / 1.000 |

Hit@5 and MRR@5 are averaged over the 45 answerable questions. The five out-of-scope controls have no expected retrieval target; they remain included in answer accuracy and hallucination evaluation.

## Method comparison

- **Simple chunking:** 92% answer accuracy, 93.3% Hit@5, and 0.767 MRR@5.
- **Semantic chunking:** 90% answer accuracy, 91.1% Hit@5, and 0.767 MRR@5.
- **Hybrid RRF:** 96% answer accuracy, the strongest Hit@5 (97.8%) and MRR@5 (0.834).
- **Reranking:** 98% answer accuracy, 95.6% Hit@5, and 0.764 MRR@5.

## Failure analysis

The remaining misses are concentrated in the Vienna Convention question about state consent and treaty obligations, where the cached corpus contains introductory commentary rather than the Convention's operative consent provisions. Semantic search also misses a small number of factual and synthesis questions.

The benchmark therefore demonstrates:

1. **Answer accuracy:** all four methods meet the 90% target.
2. **Retrieval:** hybrid search has the strongest Hit@5 and MRR@5.
3. **Abstention:** all methods passed the out-of-scope controls.
4. **Latency cost:** reranking is materially slower than the non-reranked approaches.

## Quality gate

All four methods clear the configured minimum Hit@5 (0.86), MRR@5 (0.72), and answer accuracy (0.84), and remain under the maximum hallucination rate (0.05). Rerank also exceeds simple on answer accuracy (0.98 vs. 0.92). The all-method quality gate passes.

Run-by-run metrics and separate attempt reports are indexed in [accuracy_optimization_history.md](accuracy_optimization_history.md).

## Corpus and provenance

The corpus is pinned in [geopolitics_manifest.json](../data/geopolitics_manifest.json) and cached under [geopolitics_docs](../data/geopolitics_docs).

- [UN Charter](https://www.un.org/en/about-us/un-charter/full-text)
- [WTO trade principles](https://www.wto.org/english/thewto_e/whatis_e/tif_e/fact2_e.htm)
- [UN peacekeeping principles](https://peacekeeping.un.org/en/principles-of-peacekeeping)
- [UN peacekeeping overview](https://peacekeeping.un.org/en/peacekeeping)
- [Vienna Convention on the Law of Treaties](https://legal.un.org/avl/ha/vclt/vclt.html)
- [International Court of Justice statute](https://www.icj-cij.org/statute)
- [African Union overview](https://au.int/en/overview)
- [International Criminal Court: how the court works](https://www.icc-cpi.int/about/how-the-court-works)
- [Geneva Conventions and Commentaries](https://www.icrc.org/en/law-and-policy/geneva-conventions-and-their-commentaries)

Detailed per-question diagnostics are in [failures.json](failures.json), and machine-readable metrics are in [eval_results.json](eval_results.json).
