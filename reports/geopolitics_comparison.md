# Geopolitics RAG Chunking Comparison

**Corpus:** 9 authoritative public geopolitics documents  
**Ground truth:** 50 questions (20 factual, 15 exact identifier, 10 multi-section synthesis, 5 out-of-scope controls)  
**Evaluation:** 50 questions × 4 retrieval methods  
**Quality gate:** FAIL

## Executive summary

Cross-encoder reranking delivered the strongest retrieval performance. Hybrid search was a close second, and semantic chunking improved over fixed-size chunking. Answer accuracy was low and identical across all four methods at 18%. This indicates that retrieval improved substantially, but answer generation or deterministic grading was the dominant remaining failure mode.

| Method | Retrieval Hit@5 | MRR@5 | Answer Accuracy | Hallucination Rate | Avg Retrieval Latency |
|---|---:|---:|---:|---:|---:|
| Simple chunking | 0.620 | 0.541 | 0.180 | 0.039 | 57.0 ms |
| Semantic chunking | 0.720 | 0.612 | 0.180 | 0.040 | 40.5 ms |
| Hybrid RRF | 0.780 | 0.643 | 0.180 | 0.034 | 67.4 ms |
| Hybrid RRF + reranking | 0.820 | 0.701 | 0.180 | 0.037 | 1199.1 ms |

## Accuracy by category

| Category | Simple Hit@5 / Answer | Semantic Hit@5 / Answer | Hybrid Hit@5 / Answer | Rerank Hit@5 / Answer |
|---|---:|---:|---:|---:|
| Single-hop factual | 0.750 / 0.050 | 0.850 / 0.050 | 0.900 / 0.100 | 0.900 / 0.100 |
| Exact identifier | 0.600 / 0.133 | 0.867 / 0.133 | 1.000 / 0.133 | 1.000 / 0.133 |
| Multi-section synthesis | 0.700 / 0.100 | 0.600 / 0.100 | 0.600 / 0.000 | 0.800 / 0.000 |
| Out-of-scope control | 0.000 / 1.000 | 0.000 / 1.000 | 0.000 / 1.000 | 0.000 / 1.000 |

## Method comparison

- **Simple chunking:** Lowest retrieval Hit@5 and MRR@5. It retrieved the expected source for 62% of answerable questions.
- **Semantic chunking:** Improved retrieval to 72% Hit@5 and 0.612 MRR@5, but showed weaker synthesis retrieval than reranking.
- **Hybrid RRF:** Improved exact-identifier retrieval to 100% Hit@5 and overall retrieval to 78% Hit@5.
- **Reranking:** Best result: 82% Hit@5 and 0.701 MRR@5. It also achieved the strongest synthesis retrieval at 80%.

## Failure analysis

The reranker improved retrieval without improving deterministic answer accuracy. Most generation failures occurred when the model returned `INSUFFICIENT_CONTEXT` despite the expected chunk being present. Synthesis questions were particularly weak: reranking retrieved the right sources 80% of the time, but no synthesis answer passed the answer checker.

The benchmark therefore demonstrates:

1. **Correct-source retrieval:** reranking improves materially over simple chunking.
2. **Low answer correctness:** the generation/judge stage needs improvement.
3. **Strong abstention:** all methods passed the out-of-scope controls.
4. **Latency cost:** reranking was roughly 18–30× slower than the three non-reranked methods.

## Quality gate

The reranker misses the configured retrieval threshold (`0.82 < 0.86`) and MRR threshold (`0.701 < 0.72`). Answer accuracy is also far below the configured 84% threshold (`0.18`). The build remains correctly failed.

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
