from typing import Literal, TypedDict


RetrievalMethod = Literal["simple", "semantic", "hybrid", "rerank"]


class RAGState(TypedDict, total=False):
    query: str
    method: RetrievalMethod
    chunks: list[dict]
    ranked_evidence: list[dict]
    answer: str
    citations: list[str]
    retrieval_latency_ms: float
    is_grounded: bool
    faithfulness_notes: list[str]
    trace: object
