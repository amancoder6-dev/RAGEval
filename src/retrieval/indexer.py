from __future__ import annotations

from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from src.config import Settings
from src.ingestion.loader import DocumentChunk
from src.ingestion.semantic_chunker import chunk_semantic
from src.ingestion.simple_chunker import chunk_simple
from src.ingestion.loader import load_markdown_docs


class QdrantIndex:
    def __init__(self, settings: Settings):
        if settings.qdrant_mode.lower() == "cloud" and settings.qdrant_url:
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                check_compatibility=False,
            )
        else:
            self.client = QdrantClient(location=settings.qdrant_location, check_compatibility=False)
        self.settings = settings
        self.embedder = SentenceTransformer(settings.embedding_model)

    def ensure_collections(self) -> None:
        try:
            exists = lambda name: self.client.collection_exists(name)
            if not exists("rag_simple"):
                self.client.create_collection(
                    collection_name="rag_simple",
                    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
                )
            if not exists("rag_semantic"):
                self.client.create_collection(
                    collection_name="rag_semantic",
                    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
                )
            if not exists("rag_hybrid"):
                self.client.create_collection(
                    collection_name="rag_hybrid",
                    vectors_config={
                        "dense": models.VectorParams(size=384, distance=models.Distance.COSINE),
                    },
                    sparse_vectors_config={
                        "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF),
                    },
                )
        except Exception:
            self.client = QdrantClient(location=":memory:", check_compatibility=False)
            self.ensure_collections()

    def build(self, raw_docs: str | Path) -> dict[str, list[DocumentChunk]]:
        documents = load_markdown_docs(raw_docs)
        simple = chunk_simple(documents)
        semantic = chunk_semantic(documents, self.embedder)
        self.ensure_collections()
        self._index_dense("rag_simple", simple)
        self._index_dense("rag_semantic", semantic)
        self._index_hybrid("rag_hybrid", semantic)
        return {"simple": simple, "semantic": semantic, "hybrid": semantic, "rerank": semantic}

    def _index_dense(self, collection: str, chunks: list[DocumentChunk]) -> None:
        self.client.delete_collection(collection)
        self.ensure_collections()
        vectors = self.embedder.encode(
            [chunk.text for chunk in chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        points = [
            models.PointStruct(
                id=index,
                vector=np.asarray(vector).tolist(),
                payload={"text": chunk.text, "doc_path": chunk.doc_path, "section": chunk.section},
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]
        if points:
            self.client.upload_points(collection_name=collection, points=points)

    def _index_hybrid(self, collection: str, chunks: list[DocumentChunk]) -> None:
        self.client.delete_collection(collection)
        self.ensure_collections()
        dense_vectors = self.embedder.encode(
            [chunk.text for chunk in chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        try:
            from fastembed import SparseTextEmbedding
            sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
            sparse_vectors = list(sparse_model.embed([chunk.text for chunk in chunks]))
        except Exception:
            sparse_vectors = [self._fallback_sparse(chunk.text) for chunk in chunks]

        points: list[models.PointStruct] = []
        for index, (chunk, dense, sparse) in enumerate(zip(chunks, dense_vectors, sparse_vectors)):
            if hasattr(sparse, "indices"):
                indices = sparse.indices.tolist()
                values = sparse.values.tolist()
            else:
                indices = sparse["indices"]
                values = sparse["values"]
            points.append(models.PointStruct(
                id=index,
                vector={
                    "dense": np.asarray(dense).tolist(),
                    "sparse": models.SparseVector(indices=indices, values=values),
                },
                payload={"text": chunk.text, "doc_path": chunk.doc_path, "section": chunk.section},
            ))
        if points:
            self.client.upload_points(collection_name=collection, points=points)

    @staticmethod
    def _fallback_sparse(text: str) -> dict[str, list]:
        indices: list[int] = []
        values: list[float] = []
        for token_index, token in enumerate(sorted(set(text.lower().split()))):
            indices.append(abs(hash(token)) % 100000)
            values.append(float(text.lower().split().count(token)))
        return {"indices": indices, "values": values}
