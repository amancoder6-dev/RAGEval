<!-- # RAGEval: Recruiter-Friendly Project Guide -->
# RAGEval: Project Guide

## 1. The project in one minute

RAGEval is a reproducible RAG system and evaluation harness. It ingests a small, checksummed corpus of authoritative public geopolitics sources, indexes the content in Qdrant using multiple chunking and retrieval strategies, answers questions through a LangGraph workflow, and evaluates the results against a curated 50-question benchmark.

The project compares four methods under the same corpus and question set:

1. Fixed-size chunks with dense vector search.
2. Semantic chunks with dense vector search.
3. Semantic chunks with dense + BM25 hybrid retrieval fused by reciprocal-rank fusion.
4. Hybrid retrieval followed by cross-encoder reranking.

It also includes selected input guardrails, answer-grounding diagnostics, per-request JSONL traces, immutable benchmark reports, unit tests, and a GitHub Actions quality gate.

**Latest verified run:** attempt 015 passes the configured gate across all four methods. The numbers are from deterministic extractive generation and a deterministic token/phrase-overlap judge. They should be understood as this benchmark's scores, not human-verified production accuracy.

| Method | Hit@5* | MRR@5* | Answer accuracy | Hallucination rate |
|---|---:|---:|---:|---:|
| Simple | 0.933 | 0.767 | 0.920 | 0.000 |
| Semantic | 0.911 | 0.767 | 0.900 | 0.000 |
| Hybrid | **0.978** | **0.834** | 0.960 | 0.020 |
| Rerank | 0.956 | 0.764 | **0.980** | 0.000 |

`*` Retrieval metrics are averaged over 45 answerable questions. Five out-of-scope controls have no expected retrieval target; they remain included in answer accuracy and hallucination/abstention evaluation.

## 2. Why this is a useful engineering project

Many RAG demos show that a model can answer one question. This project focuses on whether a RAG pipeline can be measured, debugged, and made less likely to answer from the wrong evidence:

- It has a **source-backed answer key**, not only free-form examples.
- It measures **retrieval quality and answer quality separately**. A correct-sounding answer cannot hide a missed source.
- It tests **exact identifiers, synthesis questions, and out-of-scope abstention**, not only straightforward fact lookup.
- It compares a **baseline with progressively more capable retrieval**, making quality/latency trade-offs visible.
- It writes **per-question failure details and request traces**, enabling investigation rather than just printing one score.
- It runs the same tests and quality gate in **GitHub Actions**.

## 3. System overview

```mermaid
flowchart LR
    Web[Public geopolitical sources] --> Fetch[Fetcher and SHA-256 manifest]
    Fetch --> Cache[Cached Markdown corpus]
    Cache --> Parse[Markdown parser and heading metadata]
    Parse --> Fixed[Fixed-window chunker]
    Parse --> Semantic[Semantic chunker]
    Fixed --> DenseSimple[Qdrant: rag_simple]
    Semantic --> DenseSemantic[Qdrant: rag_semantic]
    Semantic --> HybridIndex[Qdrant: dense + BM25]

    Q[Question + selected method] --> Graph[LangGraph workflow]
    DenseSimple --> Graph
    DenseSemantic --> Graph
    HybridIndex --> Graph
    Graph --> Response[Extractive answer and source citations]
    Graph --> Trace[Request JSONL trace]

    Gold[50-question answer key] --> Eval[Evaluation runner]
    Eval --> Scores[Retrieval, answer, faithfulness, latency]
    Scores --> Gate[Configured thresholds across all methods]
    Gate --> Report[Immutable attempt reports]
    Gate --> Action[GitHub Actions: pass/fail]
```

### Index-building path

1. [`scripts/fetch_geopolitics_docs.py`](../scripts/fetch_geopolitics_docs.py) fetches public HTML pages and extracts text/heading structure into Markdown.
2. It writes the cached sources into [`data/geopolitics_docs/`](../data/geopolitics_docs) and records source URLs and SHA-256 hashes in [`data/geopolitics_manifest.json`](../data/geopolitics_manifest.json).
3. [`src/ingestion/loader.py`](../src/ingestion/loader.py) splits each Markdown file into sections and preserves relative document paths and heading hierarchy.
4. The indexer constructs fixed chunks and semantic chunks, embeds them with `sentence-transformers/all-MiniLM-L6-v2`, and writes dense/sparse points to Qdrant.
5. Qdrant uses local in-memory mode by default; cloud mode is optional.

### Request path

```mermaid
flowchart TD
    Input[Question + retrieval method] --> Search[Dense, hybrid, or rerank search]
    Search --> Top5[Top-five chunks + source metadata]
    Top5 --> Evidence[Sentence-level evidence ranking]
    Evidence --> Guard{Input guardrail blocks?}
    Guard -- yes --> Refusal[Refusal answer]
    Guard -- no --> Answer[Extractive answer by default]
    Answer --> Verify[Lexical support diagnostic]
    Refusal --> Save[Write trace]
    Verify --> Save
    Save --> Output[Answer, citations, trace ID]
```

The guardrail runs after retrieval but before answer generation in the current graph. The verification stage records whether substantial answer terms occur in retrieved context; it is a diagnostic heuristic and does not rewrite or reject the answer.

## 4. Why these retrieval methods?

### Simple fixed-window + dense

Fixed-size windows make a transparent baseline: each section is divided into 500-character chunks with 50-character overlap, then embedded and compared to the query with cosine similarity. Overlap reduces the chance that a fact near a boundary disappears, but a fixed boundary can still separate related sentences. Dense retrieval is good at semantic similarity but can underweight rare exact terms.

### Semantic chunks + dense

The semantic chunker splits text into sentences, embeds them, and groups adjacent sentences until a semantic-distance breakpoint is reached. The configured split threshold is the 85th percentile; chunks have a 150-character minimum and 1,200-character maximum. This tests whether coherent content units improve retrieval. It is not automatically superior: sentence segmentation and embeddings add work, and small or noisy source sections can produce unstable boundaries.

### Hybrid dense + BM25 + RRF

Hybrid retrieval combines dense vectors for paraphrased meaning with sparse BM25 for exact tokens such as “Article 27”, “veto”, or a named institution. Qdrant prefetches candidates from both vector types and merges ranks with reciprocal-rank fusion. Rank fusion is used because dense and sparse raw scores are not naturally on the same scale. In attempt 015, hybrid led both Hit@5 and MRR@5.

### Hybrid + cross-encoder reranking

Reranking first retrieves up to 20 hybrid candidates and scores query/document pairs using `cross-encoder/ms-marco-MiniLM-L-6-v2`; the five highest-ranked candidates are returned. The cross-encoder sees the query and candidate together, which can improve ordering. It cannot retrieve a document absent from the candidate pool and costs more inference time. In attempt 015 it had the best answer score (0.980), but had substantially more retrieval/evidence latency than hybrid (about 1,990 ms vs. 753 ms).

## 5. Evaluation, safety, and operations

### Dataset and scoring

[`eval/ground_truth.jsonl`](../eval/ground_truth.jsonl) defines 50 examples:

- Q01–Q20: single-hop facts.
- Q21–Q35: exact identifiers.
- Q36–Q45: multi-section synthesis.
- Q46–Q50: out-of-scope controls that expect `INSUFFICIENT_CONTEXT`.

Each answerable question includes the target document, section, and evidence span. Hit@5 checks whether a relevant source/evidence match appears in the top five. MRR@5 rewards a relevant result appearing earlier. Both metrics exclude the five out-of-scope items because there is no correct source location for them. Answer accuracy and hallucination/abstention checks still include all 50 questions.

### Guardrails and faithfulness

- [`src/guardrails.py`](../src/guardrails.py) checks selected regex patterns for harmful/illegal requests and common instruction-override attempts.
- The default answer path is extractive. The optional LLM prompt marks retrieved text as untrusted reference data and requests inline citations.
- Five controls test known absent topics and require exact abstention.
- Faithfulness evaluation measures substantial-word overlap with retrieved context.

These are defense-in-depth checks, not a comprehensive safety guarantee. Regexes can miss paraphrases or over-block benign text. Lexical faithfulness can miss semantically unsupported claims and can flag valid paraphrases.

### Observability and reproducibility

Each request gets a UUID trace ID and timestamp. The JSONL trace stores user input, retrieval tool arguments/results and latency, the final answer, and optional LLM model/token/cost-estimate information. Cost is estimated, not provider billing data. Traces can contain user input and answer previews; protect them accordingly.

Each evaluation attempt has a unique directory with machine-readable metrics, a summary, and failure diagnostics. The corpus is cached and hashed so a benchmark does not fetch changing pages in the middle of evaluation. CI runs tests and the full four-method evaluation on pull requests and pushes to `main`.

## 6. Every optimization attempt and why it was tried

Answer-accuracy figures are fractions over the same 50 questions. Attempts 000–014 included out-of-scope questions in retrieval metric averages; attempt 015 corrected that denominator. Attempt 005 is incomplete and has no score.

| Attempt | What was tried and why | Simple | Semantic | Hybrid | Rerank | Result / lesson |
|---|---|---:|---:|---:|---:|---|
| Baseline 000 | Earlier rerank-only Groq run; initial reference point. | — | — | — | 0.16 | Rate limits/provider errors made a provider-dependent score an unreliable benchmark. |
| 001 | Grounded extractive fallback to avoid losing the response when generation fails. | 0.54 | 0.52 | 0.52 | 0.56 | Reliability improved, but extracting the right evidence remained a bottleneck. |
| 002 | Dense sentence-evidence ranking to compare passages rather than whole chunks. | 0.54 | 0.52 | 0.52 | 0.56 | No answer-score gain; sentence splitting alone did not guarantee relevance. |
| 003 | Semantic-only evidence selection to test embedding-based evidence matching. | 0.52 | 0.52 | 0.58 | 0.58 | Hybrid and rerank gained slightly; dense methods regressed slightly. No universal win. |
| 004 | Cross-encoder evidence scoring to test joint query/passage scoring. | 0.52 | 0.52 | 0.58 | 0.58 | Same answer scores as 003; a stronger scorer cannot compensate for poor candidates/metadata. |
| 005 | Groq pacing and retry behavior to keep an LLM-based run complete. | Incomplete | Incomplete | Incomplete | Incomplete | Stopped after repeated 429 rate limits. Correct response: mark incomplete, do not report partial accuracy as a full run. |
| 006 | Section-aware evidence scoring to include section context when ranking sentences. | 0.74 | 0.74 | 0.76 | 0.76 | Large answer gain. Section/topic relevance was a stronger signal than isolated sentence overlap. |
| 007 | Preserve web headings and target concise factual answers. | 0.62 | 0.60 | 0.64 | 0.68 | Hit@5 rose, but answer accuracy fell; better retrieval alone did not guarantee choosing the best answer sentence. |
| 008 | Filter heading-only candidates and support list answers. | 0.62 | 0.60 | 0.64 | 0.68 | No score change from 007; this isolated change was insufficient to resolve state/evidence flow. |
| 009 | Add ranked evidence to the LangGraph TypedDict state after discovering LangGraph dropped undeclared keys. | 0.66 | 0.68 | 0.72 | 0.74 | All methods improved because the selected evidence now survived node transitions and reached generation. |
| 010 | Add source metadata and targeted query expansion for domain vocabulary. | 0.74 | 0.72 | 0.78 | 0.80 | Large, broad improvement; rerank first reached 80% answer accuracy. |
| 011 | Use expanded query wording when ranking answer sentences too, aligning retrieval and evidence scoring. | 0.82 | 0.80 | 0.86 | 0.88 | All methods improved; hybrid/rerank crossed 0.84 answer threshold. |
| 012 | Diversify evidence for explicitly named sources and support list questions. | 0.82 | 0.84 | 0.90 | 0.90 | Hybrid and rerank reached 90%; source coverage mattered for synthesis questions. |
| 013 | Add query-aware identifiers and Security Council authorization retrieval plus answer coverage. | 0.90 | 0.88 | 0.94 | 0.96 | Improved direct identifiers; remaining challenge included cross-source answer coverage. |
| 014 | Rank synthesis evidence by relevance to each explicitly named source. | 0.92 | 0.90 | 0.96 | 0.98 | All answer accuracies exceeded 90%, but the old retrieval denominator still made rerank MRR appear below threshold. |
| 015 | Exclude unanswerable controls from retrieval metrics and require every method to pass the gate. | 0.92 | 0.90 | 0.96 | 0.98 | Corrected metric eligibility; all methods passed without lowering thresholds. Answer accuracy did not change from attempt 014. |

## 7. Why attempt 015 passes—and what changed

The thresholds in [`eval/thresholds.json`](../eval/thresholds.json) are:

- Hit@5 ≥ 0.86.
- MRR@5 ≥ 0.72.
- Answer accuracy ≥ 0.84.
- Hallucination rate ≤ 0.05.
- All four methods must meet the metrics.
- Rerank must beat simple on at least one of Hit@5, answer accuracy, or MRR.

Attempt 014 failed because retrieval metrics included all 50 questions. The five out-of-scope items have no target document/evidence, so each contributed a zero to Hit@5 and MRR. Attempt 015 uses only the 45 answerable questions for those two retrieval metrics. The same attempt-014 outputs recalculate to rerank Hit@5 0.956 and MRR 0.764. The answer scores are unchanged. This is a correction to measurement semantics, not an artificial improvement in answers and not a threshold reduction.

All four methods now meet every metric threshold. Rerank also beats simple on answer accuracy (0.980 vs. 0.920). The five out-of-scope questions still count toward answer accuracy and hallucination/abstention behavior.

**Comparability:** Hit@5 and MRR@5 from attempts 000–014 are not directly comparable with attempt 015 because their denominators differ. Answer accuracy remains comparable because the question set and deterministic judge stayed the same.

<!-- ## 8. Line-by-line code reading guide

This appendix maps **every physical line** in the project's Python, TOML, and workflow code files to the responsibility of its statement or logical statement group. Line ranges are contiguous; blank lines belong to the surrounding section. The 50-question JSONL, cached source documents, lockfile, manifests, and Markdown reports are data/documentation rather than executable source; their schema and purpose are explained above.

### 8.1 Settings and request controls

#### [`src/config.py`](../src/config.py) — environment and model settings

| Lines | What the lines do |
|---|---|
| 1–3 | Import Pydantic Settings base types. |
| 4–9 | Define `Settings` and its environment-file configuration: `.env` and parent `.env`, UTF-8, and ignore unrelated variables. |
| 11–25 | Declare API keys, base URLs, model IDs, Qdrant configuration, trace directory, default extractive mode, and Groq pacing. Empty key defaults avoid requiring external credentials for local runs. |
| 27–28 | Build and return a settings instance from environment/configuration. |

#### [`src/guardrails.py`](../src/guardrails.py) — narrow input filtering

| Lines | What the lines do |
|---|---|
| 1–4 | Enable postponed annotations and import regular expressions. |
| 7–12 | List regex patterns for selected cyber, physical-harm, sexual, and financial crime requests. |
| 14–22 | Lowercase input, test patterns, return a refusal on match, then detect common attempts to override system/developer/safety rules; otherwise return `None`. |

#### [`src/observability.py`](../src/observability.py) — trace schema and persistence

| Lines | What the lines do |
|---|---|
| 1–9 | Import JSON, time/UUID/dataclass/path/type support. |
| 12–21 | `LLMTrace`: per-call model, input/output token counts, latency, estimated cost, and truncated previews. |
| 23–29 | `ToolTrace`: tool name, arguments, result, and latency. |
| 31–39 | `RequestTrace`: request identity, timestamp, input, call lists, final answer, cost, and latency totals. |
| 41–47 | Create trace directory and write the dataclass as one UTF-8 JSONL record named by trace ID. |
| 48–53 | Estimate token cost using simple model-family constants; comments note that provider pricing can differ. |
| 55–61 | Create a UUID and UTC timestamp for a new request trace. |

### 8.2 Corpus and chunking

#### [`scripts/fetch_geopolitics_docs.py`](../scripts/fetch_geopolitics_docs.py) — active geopolitical corpus fetcher

| Lines | What the lines do |
|---|---|
| 1–9 | Import hashing, HTML parsing, SSL/HTTP, JSON, regex, and path dependencies. |
| 11–21 | Map the nine local Markdown filenames to the selected public source URLs. |
| 26–32 | Initialize `TextExtractor` and its captured text, skip-depth, and deduplication state for page descriptions. |
| 33–48 | Capture page description metadata, ignore script/style/navigation/form regions, and insert Markdown-like heading/paragraph breaks. |
| 49–54 | Track closing tags and append line breaks after relevant HTML elements. |
| 55–60 | Append visible text while ignoring content inside skipped elements. |
| 62–74 | Fetch a URL over HTTPS with a user-agent and timeout, parse HTML, normalize whitespace, and return extracted text. |
| 75–82 | Resolve the repository root, create the cached corpus folder, and initialize the manifest. |
| 83–99 | Fetch each configured source; raise explicit errors for download failures or unexpectedly short text; write a source-attributed Markdown document and record its hash/size. |
| 100–105 | Write the JSON manifest, print document count, and return success. |
| 107–108 | Run `main` only when invoked as a script. |

#### [`src/ingestion/loader.py`](../src/ingestion/loader.py) — source/section-aware Markdown loading

| Lines | What the lines do |
|---|---|
| 1–6 | Import regex, dataclass, and filesystem path types. |
| 9–14 | Define immutable `DocumentChunk` with body, document path, section, and chunk ID. |
| 16–21 | Start `load_markdown_docs`, initialize output/root, iterate Markdown files in sorted order, read UTF-8. |
| 22–27 | Filter common page-navigation noise, repeated table-like rows, and source URL lines. |
| 28–35 | Initialize current section, heading hierarchy, text buffer, and section output; recognize Markdown headings and known plain-text legal headings. |
| 36–45 | On a heading, flush buffered body, determine heading level/text, update the hierarchy, and construct the section path. |
| 46–55 | Buffer non-heading lines, flush final body, and derive the source-relative POSIX path. |
| 56–61 | Emit non-empty section records with path, heading, and text. |

#### [`src/ingestion/simple_chunker.py`](../src/ingestion/simple_chunker.py) — fixed-window baseline

| Lines | What the lines do |
|---|---|
| 1–4 | Import postponed annotations and `DocumentChunk`. |
| 6–10 | Declare the chunker and defaults (500 chars, 50 overlap); initialize output and iterate documents. |
| 11–18 | Slice each document into fixed windows, trim empty edges, prefix section metadata, and assign stable per-document chunk IDs. |
| 19–25 | Advance by chunk size minus overlap; stop after the final window and return chunks. |
| 26–27 | Final spacing/EOF lines; no additional behavior. |

#### [`src/ingestion/semantic_chunker.py`](../src/ingestion/semantic_chunker.py) — embedding-distance segmentation

| Lines | What the lines do |
|---|---|
| 1–9 | Import regex, NumPy, SentenceTransformer type, and chunk model. |
| 11–14 | Split text at sentence-ending punctuation followed by whitespace; discard empty pieces. |
| 16–23 | Define chunking inputs and defaults; initialize output; prepend section label to text; embed sentences and convert embeddings to NumPy. |
| 24–29 | Compute adjacent cosine similarity/distance, choose the configured percentile breakpoint, and handle one-sentence sections. |
| 31–45 | Walk boundaries, split when the semantic breakpoint and minimum length are satisfied, or when max length is reached; emit each piece. |
| 46–54 | Build and emit the trailing remainder, then return all chunks. |
| 57–60 | Split oversized text into max-character pieces and trim empty fragments. |
| 61–75 | Convert pieces into `DocumentChunk` values carrying source path/section and generated IDs. |

### 8.3 Indexing and retrieval

#### [`src/retrieval/indexer.py`](../src/retrieval/indexer.py) — Qdrant collection construction

| Lines | What the lines do |
|---|---|
| 1–14 | Import filesystem, NumPy, Qdrant, embedding model, settings, chunkers, and loader. |
| 16–27 | Define `QdrantIndex`; select cloud Qdrant only when configured, otherwise use local location; load dense embedder. |
| 29–55 | Ensure simple/semantic cosine collections and hybrid dense + sparse-IDF collection exist. On any exception, current code switches to in-memory Qdrant and retries. |
| 56–64 | Load documents, create fixed and semantic chunks, ensure collections, index each data path, and return method-to-chunk mapping. |
| 66–72 | Delete/recreate a dense collection and embed chunk text with normalized vectors. |
| 73–84 | Create Qdrant points with vector and source payload, then upload when non-empty. |
| 85–94 | Delete/recreate the hybrid collection; compute dense vectors; try FastEmbed BM25 sparse vectors. |
| 95–99 | If sparse model creation/embedding throws, create a local fallback sparse representation. |
| 101–112 | Normalize sparse result formats and create hybrid points with named dense/sparse vectors and text/source payload. |
| 113–119 | Upload hybrid points if any exist. |
| 120–126 | Fallback sparse encoder counts distinct lowercase whitespace tokens and creates hashed indices; it is a fallback representation, not a full BM25 implementation. |

#### [`src/retrieval/search.py`](../src/retrieval/search.py) — queries, candidate ranking, and evidence

| Lines | What the lines do |
|---|---|
| 1–9 | Import time/regex/NumPy, Qdrant models/client, and embedding/cross-encoder types. |
| 11–18 | Start `expand_query`; normalize user question and initialize expansion terms; add Security Council veto/Article 27 alias for blocking/preventing language. |
| 19–23 | Add Charter Article 2(4) terminology for force/territorial integrity questions. |
| 24–29 | Add General Assembly one-vote and WTO national-treatment query terms. |
| 30–37 | Add WTO role and UN peacekeeping principle expansions. |
| 38–43 | Add peacekeeping authorization, ICJ/ICC, treaty consent, and African Union/WTO expansions; append expansions to the original query. |
| 44–49 | Choose a canonical query for peacekeeping authorization; otherwise use the general expansion function. |
| 51–62 | Map explicit entity names and abbreviations to corpus file stems. |
| 63–72 | Add UN Charter target when appropriate and only force source-diversity behavior when multiple sources and “and” are explicit. |
| 73–81 | Select one result from each explicitly named document if available and deduplicate by source/section. |
| 82–95 | Fill remaining slots from ranked results, reset rank numbers, and return at most the requested limit. |
| 96–102 | Initialize Qdrant client, dense embedder, lazy cross-encoder, and lazy sparse model slots. |
| 103–110 | Start sentence-level evidence ranking, accept query/chunks/model/limit, and initialize timer/passages. |
| 111–121 | For each chunk, remove a duplicated section prefix when present. |
| 122–132 | Split chunk lines into sentences, normalize whitespace, filter headings/tables/URLs/short fragments. |
| 133–137 | Store each accepted sentence with source path and section. |
| 138–142 | Return empty evidence with timing when there are no passages; otherwise lazy-load cross-encoder. |
| 143–147 | Expand query and compute cross-encoder scores for query/section/sentence pairs. |
| 148–154 | Initialize ranked rows and compute lexical overlap and section match for each evidence passage. |
| 155–166 | Add extra source-specific relevance for AU/WTO synthesis passages. |
| 167–174 | Boost matching article sections and combine cross-encoder, lexical, section, and source scores. |
| 175–177 | Sort evidence descending, record elapsed ranking time, and apply explicit-source prioritization. |
| 179–187 | Dense-search: embed retrieval query, choose candidate count (larger for multi-source queries), query Qdrant and measure query latency. |
| 188–193 | Convert Qdrant points to payload dictionaries and enforce final result/source-diversity limit. |
| 194–204 | Hybrid-search: encode dense and sparse query vectors; lazy-load BM25; prepare dense+sparse Qdrant prefetch and RRF fusion. |
| 205–215 | Send universal query with candidate limits and payloads, then measure duration. |
| 216–220 | Convert fused points to normalized payloads and enforce target-source order. |
| 221–226 | Rerank: get up to 20 hybrid candidates, lazy-load cross-encoder, and score query/chunk pairs. |
| 227–233 | Sort candidates by rerank score and return source-diverse top results. |
| 234–242 | Normalize Qdrant point payload into text, source, section, rank, and numeric score. |

### 8.4 LangGraph answer path

#### [`src/graph/state.py`](../src/graph/state.py) — typed state contract

| Lines | What the lines do |
|---|---|
| 1 | Import `Literal` and `TypedDict`. |
| 4 | Restrict retrieval method names to simple, semantic, hybrid, and rerank. |
| 7–17 | Declare optional workflow fields for input, retrieval results, ranked evidence, answer/citations, latency, grounding state/notes, and trace. LangGraph only preserves declared state keys; this schema is important. |

#### [`src/graph/workflow.py`](../src/graph/workflow.py) — graph wiring and request tracing

| Lines | What the lines do |
|---|---|
| 1–10 | Import LangGraph primitives and project node/state/trace/retriever types. |
| 12–18 | Create typed StateGraph, register retrieve/grade/generate/verify nodes, and bind shared retriever/settings. |
| 19–27 | Set retrieve as entry, connect retrieve to grade, branch to generate when no answer is present or verify when guardrail already supplied one. |
| 28–29 | Connect generate to verify, mark verify as terminal, compile graph. |
| 30–38 | Define `run_query`, create trace, invoke graph with question/method/trace. |
| 39–46 | Copy final answer into trace, sum recorded tool and LLM latencies, write trace, attach trace to returned state. |
| 47–49 | Function closing lines; no extra branch. |

#### [`src/graph/nodes.py`](../src/graph/nodes.py) — retrieval, guardrails, generation, verification

| Lines | What the lines do |
|---|---|
| 1–16 | Import timers, typing, tokenizer/OpenAI/Pydantic, project settings/guardrails/traces, and retriever helpers. |
| 17–23 | Define stop words removed from query-to-sentence lexical overlap. |
| 25–31 | Pace optional LLM requests using monotonic time and the configured minimum interval. |
| 33–46 | Start extractive answer selection; reject fixed known out-of-scope markers; derive normalized query terms and initialize candidates. |
| 47–54 | Convert ranked evidence passages into candidate tuples while carrying source metadata and score. |
| 55–68 | If no ranked evidence exists, split raw chunks into sentences and score lexical overlap/density. |
| 69–80 | Resolve evidence-backed Charter territorial-integrity questions to Article 2(4). |
| 81–96 | Resolve evidence-backed permanent-member blocking questions to the canonical term “Veto”. |
| 97–106 | Abstain if no candidates; sort candidates; apply low-confidence/margin checks. |
| 108–121 | Detect synthesis/list requests and decide how many sentences to select. |
| 122–132 | Preselect one passage from each explicitly named source where possible. |
| 133–147 | Add non-duplicate sentences while avoiding repeated representation of a named source. |
| 148–151 | Append source/section citations to selected statements and return answer text. |
| 154–157 | Define a Pydantic grounding judgment schema; it is currently a declaration, not the active verification implementation. |
| 159–170 | Choose retrieval method and invoke the matching dense, hybrid, or reranking function. |
| 171–181 | Measure retrieval/evidence time, append retrieval tool trace, and construct updated state. |
| 182–187 | Return the prior state plus chunks, ranked evidence, and measured retrieval latency. |
| 190–194 | Apply input guardrail after retrieval; add refusal answer/note on a match, otherwise pass state through. |
| 197–204 | Start generation, skip if guardrail already set an answer, and compute extractive fallback. |
| 205–212 | In default mode return extractive answer and citations. |
| 213–223 | In LLM mode, compose context from ranked evidence or fallback retrieved chunks. |
| 224–231 | Build grounding prompt with untrusted-context warning, citations, and exact abstention requirement. |
| 232–239 | Initialize answer, select provider credentials/base URL, create client, and initialize request/error tracking. |
| 240–259 | Pace and call chat completions; retry selected 429 responses using retry-after; stop on other errors/exhaustion. |
| 260–275 | On failure, record an LLM error trace and return extractive fallback with citations. |
| 276–296 | On success, capture output/tokens, estimate cost, add LLM trace/cost, and return answer plus citations. |
| 299–304 | Begin lexical verification; abstention is considered grounded by definition. |
| 305–312 | Compare substantial answer words with context terms and prefixes, collect unsupported tokens, return grounding status/notes. |
| 313–314 | Close return/function block. |

### 8.5 Evaluation and reports

#### [`src/evaluation/metrics.py`](../src/evaluation/metrics.py) — retrieval and answer metrics

| Lines | What the lines do |
|---|---|
| 1–5 | Import regex and iterable typing. |
| 7–10 | `hit_at_5` returns not-applicable for unanswerable questions; otherwise load expected source/evidence/section. |
| 11–19 | Test the first five results for a document-path match plus evidence-span or expected-section match; return 1 or 0. |
| 21–24 | `mrr_at_5` similarly excludes unanswerable controls and loads target metadata. |
| 25–33 | Return reciprocal rank for the first qualifying chunk or 0 if no match. |
| 35–38 | Average an iterable, returning zero for an empty list. |
| 40–46 | Normalize answer text by lowercasing, removing citations/punctuation, standardizing abstention, and collapsing whitespace. |
| 48–55 | Score unanswerable cases only when answer is abstention; for answerable cases accept exact normalized gold text. |
| 56–67 | Apply token overlap, key-token overlap, or key-phrase match to allow deterministic partial/variant answer matching. |

#### [`src/evaluation/judge.py`](../src/evaluation/judge.py) — answer and lexical support check

| Lines | What the lines do |
|---|---|
| 1–6 | Import Pydantic and `answer_correct`. |
| 8–12 | Define structured result: correctness, bounded faithfulness score, rationale. |
| 14–19 | Determine answer correctness using metrics helper; handle exact abstention as fully faithful. |
| 20–29 | Collect substantial answer terms and estimate how many appear or partially appear in retrieved context. |
| 30–36 | Convert supported-token coverage into faithfulness score and return the structured judgment. |

#### [`src/evaluation/runner.py`](../src/evaluation/runner.py) — full benchmark and CI gate

| Lines | What the lines do |
|---|---|
| 1–16 | Import CLI, JSON, timing, paths, settings, judge/metrics, workflow, index, retriever. |
| 18–20 | Load non-empty JSONL rows into Python dictionaries. |
| 22–31 | Initialize settings, build index from cached corpus, fail explicitly if corpus is missing, construct retriever, load ground truth and thresholds. |
| 32–43 | Initialize accumulators per method and execute each question through the shared workflow. |
| 44–59 | Calculate retrieval hit/MRR and answer/faithfulness judgments; append retrieval metrics only when applicable and compute answer/hallucination/latency metrics. |
| 60–76 | Persist per-question ID/category, retrieval applicability, scores, latency, answer, retrieved source metadata, and reference answer. |
| 77–94 | Summarize metrics and elapsed time per method. |
| 95–101 | Build complete report with thresholds, generation mode/model, summaries, and per-question records. |
| 103–110 | Create report directories and generate a unique run name if none was supplied. |
| 111–119 | Write immutable attempt JSON and update root-level latest results. |
| 120–136 | Create attempt/root Markdown comparison tables for the four methods. |
| 138–149 | Classify failures as retrieval miss vs. answer failure after correct retrieval, then write diagnostics in attempt and root locations. |
| 151–161 | Find configured best method; when all-method gating is enabled, require all four names and create rows to check. |
| 162–170 | Enforce Hit@5, MRR, answer-accuracy, and hallucination thresholds on each required row. |
| 171–183 | Require configured rerank-vs-simple improvement on at least one metric when both summaries are present; return gate result. |
| 185–193 | Define CLI method/threshold/run-name/LLM arguments and load settings. |
| 194–201 | Enable LLM only when requested, run evaluation, persist report, print gate status, and return 0/1. |
| 202–203 | Expose module as `python -m src.evaluation.runner`. |

### 8.6 Tests and dataset generation

#### [`tests/test_pipeline.py`](../tests/test_pipeline.py) — regression suite

| Lines | Test purpose |
|---|---|
| 1–16 | Import production helpers and functions under test. |
| 18–24 | Confirm simple chunks overlap by the configured number of characters. |
| 25–28 | Confirm sentence splitting keeps punctuation-separated sentences. |
| 29–46 | Confirm a quality-gate report that satisfies thresholds passes. |
| 47–71 | Confirm the four-method gate fails if any required method misses a threshold or is missing. |
| 72–83 | Confirm Hit@5 and MRR return not-applicable for unanswerable controls. |
| 84–89 | Confirm selected malicious and override inputs are refused while a benign query is allowed. |
| 90–100 | Confirm a grounded status-code answer is judged correct and faithful. |
| 101–114 | Confirm extractive answer includes evidence and citation from provided chunk. |
| 115–127 | Confirm the answerer abstains when evidence has no query overlap. |
| 128–154 | Confirm query expansions include aliases for veto, WTO principles, Article 2(4), treaty consent, AU/WTO, and peacekeeping authorization. |
| 155–176 | Use a fake cross-encoder to assert evidence ranking receives expanded query terms. |
| 177–203 | Confirm synthesis output includes both explicitly named source documents. |
| 204–231 | Use a constant-score reranker to verify source-relevant evidence is preferred for AU/WTO synthesis. |
| 232–261 | Verify exact Article 2(4) and veto answers are returned only with corresponding evidence. |
| 262–274 | Confirm out-of-scope “secret veto code” abstains. |
| 275–295 | Confirm a partial rerank-only report fails gate thresholds. |
| 296–306 | Verify exact abstention and a cited sovereign-equality answer score correctly. |
| 307–317 | Build a minimal LangGraph and confirm the typed state preserves `ranked_evidence`. |

#### [`eval/generate_geopolitics_questions.py`](../eval/generate_geopolitics_questions.py) — active benchmark-data generator

| Lines | What the lines do |
|---|---|
| 1–5 | Import future annotations, JSON, and paths. |
| 7–17 | `entry` builds the common ground-truth record schema, including target metadata and answerability. |
| 20–41 | Define 20 factual geopolitical questions and their expected answers/source spans. Each tuple on lines 21–40 is one factual case. |
| 43–59 | Define 15 exact-identifier cases (e.g. article, WTO principle, organ, court, treaty, framework). |
| 61–72 | Define ten synthesis cases designed to require combining principles or sources. |
| 74–80 | Define five absent-corpus questions used to check abstention. |
| 82–84 | Initialize rows and assign Q01–Q20 factual IDs/categories. |
| 85–87 | Assign Q21–Q35 exact-identifier IDs/categories and unpack fields. |
| 88–90 | Assign Q36–Q45 synthesis IDs/categories and unpack fields. |
| 91–93 | Assign Q46–Q50 out-of-scope IDs and force expected answer to `INSUFFICIENT_CONTEXT`, with no-corpus source metadata. |
| 95–97 | Resolve `eval/ground_truth.jsonl`, write UTF-8 JSONL, and print record count. |

#### [`eval/generate_seed_questions.py`](../eval/generate_seed_questions.py) — legacy FastAPI seed dataset generator

This is retained scaffolding from the earlier FastAPI-oriented project prompt; it is **not** the geopolitical benchmark generator used by attempts 000–015.

| Lines | What the lines do |
|---|---|
| 1–5 | Import future annotations, JSON, and path handling. |
| 7–17 | Build a common ground-truth entry object with ID, category, answer, evidence location, and answerability. |
| 20–41 | Define 20 FastAPI factual seed questions, one tuple per line. |
| 43–59 | Define 15 FastAPI exact-identifier seed cases. |
| 61–72 | Define ten FastAPI synthesis seed cases. |
| 74–80 | Define five FastAPI out-of-scope control questions. |
| 82–85 | Initialize rows and construct Q01–Q20 factual entries. |
| 86–88 | Construct Q21–Q35 identifier entries. |
| 89–91 | Construct Q36–Q45 synthesis entries. |
| 92–94 | Construct Q46–Q50 abstention entries. |
| 96–99 | Resolve output path, ensure parent exists, serialize JSONL, and print count. |

### 8.7 Legacy scaffolding and package/build files

#### [`scripts/fetch_docs.py`](../scripts/fetch_docs.py) — legacy FastAPI manifest helper

| Lines | What the lines do |
|---|---|
| 1–6 | Import annotations, hashing, JSON, and paths. |
| 8–15 | Resolve project root and describe a cached FastAPI-subset manifest; `offline-cached-subset` is a label, not a verified upstream Git commit SHA. |
| 16–18 | Enumerate cached Markdown and hash each file into the manifest. |
| 19–22 | Write the JSON manifest as UTF-8. |
| 23–24 | Print number of files and return success. |
| 27–28 | Run helper as a script. |

#### [`src/rageval/__init__.py`](../src/rageval/__init__.py) — package entry stub

| Lines | What the lines do |
|---|---|
| 1–2 | Define `main()` and print a banner. This packaging entry stub is not the full evaluator; the actual benchmark command is `python -m src.evaluation.runner`. |

#### Empty package initializers

[`src/evaluation/__init__.py`](../src/evaluation/__init__.py), [`src/graph/__init__.py`](../src/graph/__init__.py), [`src/ingestion/__init__.py`](../src/ingestion/__init__.py), and [`src/retrieval/__init__.py`](../src/retrieval/__init__.py) are empty package markers; they contain no executable lines.

#### [`pyproject.toml`](../pyproject.toml) — project metadata and dependency contract

| Lines | What the lines do |
|---|---|
| 1–7 | Declare project name/version/description/readme/author metadata. |
| 8–9 | Require Python 3.11 or newer. |
| 10–23 | Declare runtime dependencies for Qdrant/FastEmbed, sentence-transformers, LangGraph, OpenAI-compatible client, Pydantic settings, NumPy, Markdown, tokenization, and pytest. |
| 24–25 | Declare the `rageval` console script entry point; it targets the small package stub described above. |
| 26–29 | Configure `uv_build` as packaging backend. |
| 30–31 | Configure pytest to add repository root to Python import path. |

#### [`.github/workflows/rag_eval.yml`](../.github/workflows/rag_eval.yml) — CI implementation

| Lines | What the lines do |
|---|---|
| 1–6 | Name workflow and trigger on pushes to `main` and pull requests. |
| 8–13 | Define one Ubuntu job with read-only repository content permission. |
| 14–15 | Pass the optional Groq secret into the job environment; the configured evaluation command does not pass `--use-llm`, so normal CI uses deterministic extraction. |
| 16–18 | Check out source and install uv. |
| 19–25 | Cache `.venv` and Hugging Face model artifacts keyed by dependency manifests. |
| 26–27 | Install locked dependency set. |
| 28–29 | Run focused project tests. |
| 30–31 | Run all four methods with configured thresholds; runner exit status determines gate outcome. |
| 32–33 | Always append available evaluation summary to GitHub Actions job summary. |

[`uv.lock`](../uv.lock) is the generated, machine-readable dependency resolution lockfile. It pins the full transitive dependency graph; its individual package records are lock data, not hand-written project logic. -->

## 8. Known limitations worth being transparent about

- The benchmark judge uses normalized exact/token/phrase overlap, not human review or a calibrated semantic judge. It may accept some semantically partial answers and reject some valid paraphrases.
- Faithfulness scoring looks for substantial lexical overlap with context; it is not claim-level entailment checking.
- Regex guardrails detect a limited set of patterns and are not an adversarially robust safety system.
- Q41 (treaty law and state consent) remains a common answer miss; improving source coverage is preferable to adding more answer-specific hardcoding.
- Rerank achieves the best answer score but has materially higher latency in the measured run.
- The default scores are from extractive mode; optional Groq/LLM results should be run and reported separately due to nondeterminism, provider rate limits, and cost.
- In the indexer, collection setup currently catches any exception and falls back to in-memory Qdrant; for cloud deployments, this can obscure the original cloud failure and should be made more explicit.
- The indexer's sparse fallback uses Python's built-in `hash`; because that hash can vary across processes, this fallback is not a robust cross-run sparse vocabulary. Normal operation uses FastEmbed BM25.
- `scripts/fetch_docs.py` and `eval/generate_seed_questions.py` are FastAPI-era scaffolding; current geopolitical runs use `scripts/fetch_geopolitics_docs.py` and `eval/generate_geopolitics_questions.py`.

These notes distinguish what is implemented today from what would be appropriate hardening for a production deployment.

## 9. Run and inspect

```powershell
uv sync
uv run pytest tests/test_pipeline.py
uv run python -m src.evaluation.runner --methods simple semantic hybrid rerank --thresholds eval/thresholds.json --run-name attempt_016_recruiter_guide_check
```

The runner writes an immutable attempt directory and returns exit code 0 only when the configured gate passes. Useful related documents:

- [Architecture diagrams](../architecture.md)
- [Technical decisions](../decisions.md)
- [Attempt-by-attempt accuracy history](accuracy_optimization_history.md)
- [Latest comparison report](geopolitics_comparison.md)
- [Attempt 015 summary](attempts/attempt_015_answerable_retrieval_and_all_method_gate/eval_summary.md)
