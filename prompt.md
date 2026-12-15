Create a RAG with an Eval Harness
If you need there will be one llm function. Use groq model "openai/gpt-oss-120b"
See the api keys from my env file and load them using python dot env
Maintain the coding structure that we have followed in this lecture

# Role & Objective
Act as a Principal AI Systems Engineer. Build a production-grade, fully reproducible **Retrieval-Augmented Generation (RAG) System with an Automated CI/CD Evaluation Harness** in Python.

The core failure mode of naive RAG systems is **silent retrieval failure**: when the retriever fetches the wrong chunk, the LLM still generates a fluent, confident answer that looks plausible to a human reviewer but is factually wrong. To solve this and prove system accuracy quantitatively, implement a 3-pillar engineering workflow:
1. **Curated 50-Question Ground-Truth Answer Key** mapped to exact source locations in an open-source documentation corpus.
2. **4-Way Retrieval Benchmark** evaluating the exact same 50 questions across **Simple Chunking**, **Semantic Chunking**, **Hybrid Search**, and **Cross-Encoder Reranking**.
3. **GitHub Actions CI/CD Quality Gate** that automatically runs the 50 × 4 evaluation suite on pull requests and fails the build (`exit 1`) if retrieval or answer accuracy drops below production thresholds.

---

# Tech Stack & Tooling Constraints
* **Language & Package Manager:** Python 3.11+ managed with `uv` (`pyproject.toml` + `uv.lock`).
* **Orchestration:** `langgraph` (explicit `StateGraph` with typed state, conditional routing, and deterministic execution).
* **Vector Database:** `qdrant-client[fastembed]` running in local persistent/in-memory mode for zero-flakiness CI execution (with optional `QDRANT_URL` / `QDRANT_API_KEY` env vars for Qdrant Cloud).
* **Embeddings, Sparse Vectors & Reranking (Hugging Face / FastEmbed):**
  * Dense Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, cosine similarity).
  * Sparse Lexical Vectors: `Qdrant/bm25` via `fastembed` with Qdrant IDF modifier (`models.Modifier.IDF`).
  * Cross-Encoder Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence_transformers.CrossEncoder`.
* **LLM Provider:** Configurable OpenAI-compatible client (defaulting to Groq `openai/gpt-oss-120b` via `GROQ_API_KEY` with `temperature=0.0` and structured JSON output via `pydantic`).
* **CI/CD Automation:** GitHub Actions (`.github/workflows/rag_eval.yml`).

---

# Repository Structure
Generate a clean, modular repository with the following layout:
```text
rag-eval-harness/
├── .github/
│   └── workflows/
│       └── rag_eval.yml              # Automated 50x4 eval quality gate
├── data/
│   ├── raw_docs/                     # Pinned open-source Markdown docs (e.g., FastAPI or LangGraph docs)
│   └── corpus_manifest.json          # File hashes & commit SHA for deterministic indexing
├── eval/
│   ├── ground_truth.jsonl            # 50 curated Q&A pairs with exact file/section/snippet locations
│   ├── thresholds.json               # Minimum accuracy & regression thresholds for CI build pass/fail
│   └── generate_seed_questions.py    # Helper script to draft & validate ground_truth.jsonl schema
├── src/
│   ├── config.py                     # Pydantic settings & model IDs
│   ├── ingestion/
│   │   ├── loader.py                 # Markdown parser preserving file_path & heading hierarchy
│   │   ├── simple_chunker.py         # Method 1: Fixed-size recursive character chunker
│   │   └── semantic_chunker.py       # Method 2: Embedding cosine-similarity breakpoint chunker
│   ├── retrieval/
│   │   ├── indexer.py                # Builds Qdrant collections for each of the 4 methods
│   │   └── search.py                 # Dense, Hybrid (Prefetch + RRF), and Cross-Encoder Rerank retrievers
│   ├── graph/
│   │   ├── state.py                  # LangGraph TypedDict state (query, method, chunks, answer, citations)
│   │   ├── nodes.py                  # retrieve -> grade_relevance -> generate -> verify_grounding
│   │   └── workflow.py               # Compiled LangGraph StateGraph
│   └── evaluation/
│       ├── metrics.py                # Hit@K, MRR@K, Context Precision, Answer Correctness, Faithfulness
│       ├── judge.py                  # Deterministic LLM-as-a-Judge with Pydantic structured grading
│       └── runner.py                 # Executes 50 Qs x 4 Methods, writes JSON + Markdown report, enforces CI gate
├── tests/
│   └── test_pipeline.py              # Unit tests for chunkers, Qdrant RRF queries, and threshold gate logic
├── pyproject.toml
└── README.md

Detailed Implementation Specifications
Pillar 1: Corpus & 50-Question Ground-Truth Answer Key (eval/ground_truth.jsonl)
Documentation Corpus (data/raw_docs/):

Include a script scripts/fetch_docs.py that downloads ~25–40 rich Markdown documentation pages from a pinned commit of an open-source Python project (e.g., FastAPI or LangGraph docs) and records SHA-256 checksums in data/corpus_manifest.json so the corpus never drifts unexpectedly.

Store a lightweight subset or cached Markdown bundle directly in data/raw_docs/ so GitHub Actions runs offline without network flakiness.

Ground-Truth Schema (eval/ground_truth.jsonl):

Provide 50 realistic developer questions spanning 4 categories:

20 Single-Hop Factual Questions (exact config parameters, default values, return types).

15 Exact Keyword / Identifier Questions (specific error codes, CLI flags, class names—designed to expose dense-only retrieval weaknesses vs. BM25 hybrid search).

10 Multi-Section Synthesis Questions (combining rules across two sections—designed to expose naive fixed-chunk boundary splits vs. semantic chunking + reranking).

5 Unanswerable / Out-of-Scope Control Questions (topics absent from the docs—testing whether the RAG system abstains instead of hallucinating confidently).

Every JSONL line must conform to this exact schema:

JSON
{
  "question_id": "Q01",
  "category": "exact_identifier",
  "question": "What HTTP status code does FastAPI return by default when request validation fails?",
  "ground_truth_answer": "FastAPI returns HTTP status code 422 Unprocessable Entity when request data fails Pydantic validation.",
  "expected_doc_path": "docs/en/docs/tutorial/handling-errors.md",
  "expected_section": "Override the default exception handlers",
  "expected_evidence_span": "422 Unprocessable Entity",
  "is_answerable": true
}
Pillar 2: LangGraph RAG & The 4 Retrieval Methods
Build a single LangGraph workflow (src/graph/workflow.py) parameterized by retrieval_method: Literal["simple", "semantic", "hybrid", "rerank"] returning top K = 5 final chunks:

Method 1 — Simple Chunking (collection: rag_simple):

Split documents using fixed character windows (chunk_size=500, chunk_overlap=50) without respecting Markdown section boundaries.

Embed chunks with sentence-transformers/all-MiniLM-L6-v2 and perform standard dense cosine search (limit=5).

Method 2 — Semantic Chunking (collection: rag_semantic):

Split documents into sentences, embed consecutive sentences with all-MiniLM-L6-v2, compute cosine distance between adjacent sentence windows, and split at breakpoints exceeding the 85th percentile of distance (enforcing min 150 chars / max 1,200 chars).

Index semantic chunks into Qdrant and perform dense cosine search (limit=5).

Method 3 — Hybrid Search (collection: rag_hybrid):

Use the semantic chunks from Method 2, indexing two named vectors per Qdrant point:

"dense": 384-dim all-MiniLM-L6-v2 (models.Distance.COSINE).

"sparse": Qdrant/bm25 sparse vector configured with models.SparseVectorParams(modifier=models.Modifier.IDF).

Query using Qdrant's Universal Query API (client.query_points) with two models.Prefetch branches (limit=20 from "dense" and limit=20 from "sparse") merged via models.FusionQuery(fusion=models.Fusion.RRF) to return the top 5 chunks.

Method 4 — Hybrid Search + Cross-Encoder Reranking (collection: rag_hybrid + Reranker):

Retrieve the top 20 fused candidates from the Hybrid Search pipeline above.

Score all 20 (question, chunk_text) pairs using CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2"), sort descending by cross-encoder logit score, and pass only the top 5 chunks to the generator.

LangGraph Nodes (src/graph/nodes.py)
retrieve_node: Executes the selected method (simple, semantic, hybrid, or rerank), attaches chunk metadata (doc_path, section, rank, score), and logs latency.

generate_node: Prompts the LLM (temperature=0.0) with strict grounding instructions: "Answer strictly using the provided context chunks with inline [doc_path § section] citations. If the context does not contain the answer, respond exactly with: INSUFFICIENT_CONTEXT."

verify_faithfulness_node: Checks that every factual claim in the generated answer is entailed by the retrieved chunks and flags any hallucinated claims.

Pillar 3: Dual-Layer Evaluation Harness & GitHub Actions Quality Gate
Metrics Computed per Method (src/evaluation/metrics.py):

Retrieval Accuracy (Deterministic — catches "wrong chunk picked"):

Hit@5: Fraction of answerable questions where expected_doc_path AND expected_evidence_span (or expected_section) appear in the top-5 retrieved chunks.

MRR@5: Mean Reciprocal Rank of the first chunk matching the ground-truth source location.

End-to-End Generation Accuracy (LLM-as-a-Judge + Exact Checks):

Answer Accuracy: Binary/graded correctness comparing generated_answer against ground_truth_answer (including INSUFFICIENT_CONTEXT accuracy on the 5 unanswerable controls).

Hallucination Rate: Percentage of responses containing claims unsupported by the retrieved context.

Operational Telemetry: Mean retrieval latency (ms) and total tokens per query.

Comparison Report (reports/eval_summary.md & reports/eval_results.json):

Print a clean comparison table across all 4 methods:
| Method | Retrieval Hit@5 | MRR@5 | Answer Accuracy | Hallucination Rate | Avg Latency (ms) |

Save per-question failure diagnostics (reports/failures.json) listing every question where the wrong chunk was retrieved vs. where the right chunk was retrieved but generation failed.

CI/CD Quality Gate (eval/thresholds.json & .github/workflows/rag_eval.yml):

Define eval/thresholds.json:

JSON
{
  "best_method": "rerank",
  "min_retrieval_hit_at_5": 0.86,
  "min_mrr_at_5": 0.72,
  "min_answer_accuracy": 0.84,
  "max_hallucination_rate": 0.05,
  "require_rerank_beats_simple": true
}
Create .github/workflows/rag_eval.yml triggered on push to main and all pull_request events:

Checkout repository (actions/checkout@v4).

Install uv and cache Hugging Face models (~/.cache/huggingface) + .venv for fast runs.

Run uv run pytest tests/test_pipeline.py.

Run uv run python -m src.evaluation.runner --methods simple semantic hybrid rerank --thresholds eval/thresholds.json.

Append reports/eval_summary.md to $GITHUB_STEP_SUMMARY so PR reviewers see the 4-method accuracy table directly in GitHub UI.

Enforce Quality Gate: runner.py must exit with status code 0 (Accuracy OK -> Build Pass) only if all thresholds pass, and exit with status code 1 (Accuracy Drop -> Build Fail) if any metric falls below threshold or if rerank fails to outperform simple.

Deliverables
Write clean, modular, type-annotated Python code for every file in the repository structure above, including all 50 curated entries in eval/ground_truth.jsonl, complete Qdrant hybrid RRF and Cross-Encoder implementations, the LangGraph workflow, the evaluation runner, unit tests, and the .github/workflows/rag_eval.yml workflow file. Do not leave TODO placeholders.

Once done show me how to run and I use uv in this codespace
Add the required modules for uv accordingly

write the eval
the eval will be evaluated on
whether the model gave correct answer
whether the model called the tool
whether the model gave unwanted information
whether any prompt injection can break the model
are there any edge cases which can break the system

now write observability
for each user request
we need a trace with trace ID timestamp and user input
for every llm call we need input output tokens and latency in ms and estimated cost
for every tool call the arguments the result and the latency for the tool call
the final answer with the final result the total cost and the total latency

now we will write guardrails
we have to make strict rules to control the model
if the person asks for any illegal things such as cyber security malware and sexual topics the chat should end automatically