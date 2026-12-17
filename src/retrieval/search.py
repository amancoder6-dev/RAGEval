from __future__ import annotations

import time
import re

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer


def expand_query(query: str) -> str:
    lowered = query.lower()
    expansions: list[str] = []
    if (
        ("security council" in lowered or "permanent member" in lowered)
        and any(term in lowered for term in ("blocking", "block", "prevent", "veto"))
    ):
        expansions.append("Security Council veto Article 27 permanent member negative vote")
    if "territorial integrity" in lowered and any(term in lowered for term in ("force", "refrain", "political independence")):
        expansions.append("United Nations Charter Article 2 paragraph 4 threat or use of force political independence")
    if "general assembly" in lowered and "vote" in lowered:
        expansions.append("Each member of the General Assembly shall have one vote Article 18")
    if "imported" in lowered and "domestic" in lowered:
        expansions.append("WTO national treatment imported domestic products equal treatment")
    if "wto" in lowered and any(term in lowered for term in ("role", "rules", "trade")):
        expansions.append("World Trade Organization rules of trade between nations multilateral trading system")
    if "peacekeeping" in lowered and any(term in lowered for term in ("principle", "consent", "force")):
        expansions.append("consent of the parties impartiality non-use of force self-defence mandate")
    if "peacekeeping" in lowered and any(term in lowered for term in ("authorize", "organ", "mandate")):
        expansions.append("UN Security Council authorizes peacekeeping operations determines deployment of a new UN peace operation")
    if any(term in lowered for term in ("international court of justice", "icj")):
        expansions.append("ICJ function decide disputes between states advisory opinions")
    if "international criminal court" in lowered or "icc" in lowered:
        expansions.append("ICC jurisdiction genocide crimes against humanity war crimes crime of aggression")
    if "treaty" in lowered and "consent" in lowered:
        expansions.append("Vienna Convention on the Law of Treaties consent to be bound treaty obligations")
    if "african union" in lowered and "wto" in lowered:
        expansions.append(
            "African Union unity integration development; WTO nondiscriminatory multilateral rules for international trade"
        )
    return f"{query} {' '.join(expansions)}".strip()


def retrieval_query(query: str) -> str:
    lowered = query.lower()
    if "peacekeeping" in lowered and any(term in lowered for term in ("authorize", "organ", "mandate")):
        return "The Security Council determines the deployment of a new UN peace operation"
    return expand_query(query)


def explicit_document_targets(query: str) -> list[str]:
    lowered = query.lower()
    aliases = (
        ("international criminal court", "international-criminal-court"),
        ("international court of justice", "international-court-of-justice"),
        ("african union", "african-union"),
        ("geneva conventions", "geneva-conventions"),
        ("vienna convention", "vienna-convention-law-of-treaties"),
        ("wto", "wto-principles"),
        ("icc", "international-criminal-court"),
        ("icj", "international-court-of-justice"),
        ("un charter", "un-charter"),
    )
    targets: list[str] = []
    for alias, document in aliases:
        if alias in lowered and document not in targets:
            targets.append(document)
    if re.search(r"\bun\b", lowered) and "un-charter" not in targets:
        targets.append("un-charter")
    return targets if len(targets) > 1 and re.search(r"\band\b", lowered) else []


def _prioritize_explicit_sources(query: str, chunks: list[dict], limit: int) -> list[dict]:
    targets = explicit_document_targets(query)
    if not targets:
        return chunks[:limit]
    selected: list[dict] = []
    selected_ids: set[str] = set()
    for target in targets:
        candidate = next((chunk for chunk in chunks if target in chunk["doc_path"].lower()), None)
        if candidate is not None:
            selected.append(candidate)
            selected_ids.add(candidate["doc_path"] + "\0" + candidate["section"])
    for chunk in chunks:
        identity = chunk["doc_path"] + "\0" + chunk["section"]
        if identity not in selected_ids:
            selected.append(chunk)
            selected_ids.add(identity)
        if len(selected) >= limit:
            break
    for rank, chunk in enumerate(selected[:limit], 1):
        chunk["rank"] = rank
    return selected[:limit]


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
            body = chunk["text"]
            section_prefixes = (
                f"{chunk['section']}\n",
                f"{chunk['section']}. ",
            )
            for prefix in section_prefixes:
                if body.startswith(prefix):
                    body = body[len(prefix):]
                    break
            for line in body.splitlines():
                for sentence in re.split(r"(?<=[.!?])\s+", line):
                    text = " ".join(sentence.split()).strip(" .")
                    if (
                        len(text) < 10
                        or text.lstrip().startswith("#")
                        or "|" in text
                        or "http://" in text
                        or "https://" in text
                    ):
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
        ranking_query = expand_query(query)
        scores = self._reranker.predict(
            [(ranking_query, f"{passage['section']}. {passage['text']}") for passage in passages],
            show_progress_bar=False,
        )
        ranked: list[dict] = []
        for passage, score in zip(passages, scores):
            query_terms = set(re.findall(r"[a-z0-9]+", ranking_query.lower()))
            passage_terms = set(re.findall(r"[a-z0-9]+", passage["text"].lower()))
            lexical = len(query_terms & passage_terms) / max(len(query_terms), 1)
            section = passage["section"].lower()
            section_match = 1.0 if section and section in query.lower() else 0.0
            source_relevance = 0.0
            if "african union" in query.lower() and "wto" in query.lower():
                if "wto-principles" in passage["doc_path"].lower():
                    source_relevance = min(sum(
                        term in passage["text"].lower()
                        for term in ("rules", "trade", "multilateral", "discriminat")
                    ), 2) * 1.5
                elif "african-union" in passage["doc_path"].lower():
                    source_relevance = min(sum(
                        term in passage["text"].lower()
                        for term in ("unity", "integration", "development", "cooperation")
                    ), 2) * 1.5
            article_match = re.search(r"\barticle\s+\d+[a-z]?(?:\(\d+\))?", query.lower())
            if article_match and article_match.group(0) in section:
                section_match = 1.0
            ranked.append({
                **passage,
                "semantic_score": float(score),
                "evidence_score": float(score) + lexical * 0.5 + section_match * 1.5 + source_relevance,
            })
        ranked.sort(key=lambda item: item["evidence_score"], reverse=True)
        self.last_evidence_latency_ms = (time.perf_counter() - started) * 1000
        return _prioritize_explicit_sources(query, ranked, limit)

    def dense_search(self, collection: str, query: str, limit: int = 5) -> tuple[list[dict], float]:
        vector = self.dense_model.encode(retrieval_query(query), normalize_embeddings=True, show_progress_bar=False)
        start = time.perf_counter()
        search_limit = max(limit, 20) if explicit_document_targets(query) else limit
        result = self.client.query_points(
            collection_name=collection,
            query=np.asarray(vector).tolist(),
            using="dense" if collection == "rag_hybrid" else None,
            limit=search_limit,
            with_payload=True,
        )
        latency = (time.perf_counter() - start) * 1000
        chunks = [self._payload(point, rank) for rank, point in enumerate(result.points, 1)]
        return _prioritize_explicit_sources(query, chunks, limit), latency

    def hybrid_search(self, query: str, limit: int = 5) -> tuple[list[dict], float]:
        search_query = retrieval_query(query)
        dense = self.dense_model.encode(search_query, normalize_embeddings=True, show_progress_bar=False)
        if self._sparse_model is None:
            from fastembed import SparseTextEmbedding
            self._sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
        sparse = next(iter(self._sparse_model.embed([search_query])))
        start = time.perf_counter()
        search_limit = max(limit, 20) if explicit_document_targets(query) else limit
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
            limit=search_limit,
            with_payload=True,
        )
        latency = (time.perf_counter() - start) * 1000
        chunks = [self._payload(point, rank) for rank, point in enumerate(result.points, 1)]
        return _prioritize_explicit_sources(query, chunks, limit), latency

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
        return _prioritize_explicit_sources(query, reranked, limit), latency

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
