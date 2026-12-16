from __future__ import annotations

import time
import re

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer


class Retriever:
    def __init__(self, client: QdrantClient, dense_model: SentenceTransformer):
        self.client = client
        self.dense_model = dense_model
        self._reranker: CrossEncoder | None = None
        self._sparse_model = None

    def rank_evidence(
        self,
        query: str,
        chunks: list[dict],
        reranker_model: str,
        limit: int = 12,
    ) -> list[dict]:
        started = time.perf_counter()
        passages: list[dict] = []
        for chunk in chunks:
            for line in chunk["text"].splitlines():
                for sentence in re.split(r"(?<=[.!?])\s+", line):
                    text = " ".join(sentence.split()).strip(" .")
                    if len(text) < 25 or "http://" in text or "https://" in text:
                        continue
                    passages.append({
                        "text": text,
                        "doc_path": chunk["doc_path"],
                        "section": chunk["section"],
                    })
        if not passages:
            self.last_evidence_latency_ms = (time.perf_counter() - started) * 1000
            return []
        if self._reranker is None:
            self._reranker = CrossEncoder(reranker_model)
        scores = self._reranker.predict(
            [(query, passage["text"]) for passage in passages],
            show_progress_bar=False,
        )
        ranked: list[dict] = []
        for passage, score in zip(passages, scores):
            ranked.append({
                **passage,
                "semantic_score": float(score),
                "evidence_score": float(score),
            })
        ranked.sort(key=lambda item: item["evidence_score"], reverse=True)
        self.last_evidence_latency_ms = (time.perf_counter() - started) * 1000
        return ranked[:limit]

    def dense_search(self, collection: str, query: str, limit: int = 5) -> tuple[list[dict], float]:
        vector = self.dense_model.encode(query, normalize_embeddings=True, show_progress_bar=False)
        start = time.perf_counter()
        result = self.client.query_points(
            collection_name=collection,
            query=np.asarray(vector).tolist(),
            using="dense" if collection == "rag_hybrid" else None,
            limit=limit,
            with_payload=True,
        )
        latency = (time.perf_counter() - start) * 1000
        return [self._payload(point, rank) for rank, point in enumerate(result.points, 1)], latency

    def hybrid_search(self, query: str, limit: int = 5) -> tuple[list[dict], float]:
        dense = self.dense_model.encode(query, normalize_embeddings=True, show_progress_bar=False)
        if self._sparse_model is None:
            from fastembed import SparseTextEmbedding
            self._sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
        sparse = next(iter(self._sparse_model.embed([query])))
        start = time.perf_counter()
        result = self.client.query_points(
            collection_name="rag_hybrid",
            prefetch=[
                models.Prefetch(query=np.asarray(dense).tolist(), using="dense", limit=20),
                models.Prefetch(
                    query=models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
                    using="sparse",
                    limit=20,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        latency = (time.perf_counter() - start) * 1000
        return [self._payload(point, rank) for rank, point in enumerate(result.points, 1)], latency

    def rerank_search(self, query: str, reranker_model: str, limit: int = 5) -> tuple[list[dict], float]:
        candidates, latency = self.hybrid_search(query, limit=20)
        if self._reranker is None:
            self._reranker = CrossEncoder(reranker_model)
        scores = self._reranker.predict([(query, chunk["text"]) for chunk in candidates])
        reranked = sorted(
            (dict(chunk, rerank_score=float(score)) for chunk, score in zip(candidates, scores)),
            key=lambda item: item["rerank_score"],
            reverse=True,
        )
        top = reranked[:limit]
        for rank, chunk in enumerate(top, 1):
            chunk["rank"] = rank
        return top, latency

    @staticmethod
    def _payload(point: object, rank: int) -> dict:
        payload = getattr(point, "payload", {}) or {}
        return {
            "text": payload.get("text", ""),
            "doc_path": payload.get("doc_path", ""),
            "section": payload.get("section", ""),
            "rank": rank,
            "score": float(getattr(point, "score", 0.0) or 0.0),
        }
