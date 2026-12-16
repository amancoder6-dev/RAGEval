from __future__ import annotations

import re

import numpy as np
from sentence_transformers import SentenceTransformer

from .loader import DocumentChunk


def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def chunk_semantic(
    documents: list[dict[str, str]],
    embedding_model: SentenceTransformer,
    percentile: float = 85,
    min_chars: int = 150,
    max_chars: int = 1200,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for document_index, document in enumerate(documents):
        sentences = split_sentences(f"{document['section']}. {document['text']}")
        if not sentences:
            continue
        embeddings = embedding_model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
        embeddings = np.asarray(embeddings)
        if len(sentences) > 1:
            similarities = np.sum(embeddings[:-1] * embeddings[1:], axis=1)
            distances = 1.0 - similarities
            breakpoint = float(np.percentile(distances, percentile))
        else:
            distances = np.array([])
            breakpoint = 1.0

        start = 0
        for index in range(len(sentences) - 1):
            candidate = " ".join(sentences[start:index + 1])
            is_break = distances[index] > breakpoint
            if is_break and len(candidate) >= min_chars:
                pieces = _enforce_max(candidate, max_chars)
                chunks.extend(_make_chunks(pieces, document, document_index, chunks))
                start = index + 1
            elif len(candidate) >= max_chars:
                pieces = _enforce_max(candidate, max_chars)
                chunks.extend(_make_chunks(pieces, document, document_index, chunks))
                start = index + 1
        remainder = " ".join(sentences[start:])
        if remainder:
            pieces = _enforce_max(remainder, max_chars)
            chunks.extend(_make_chunks(pieces, document, document_index, chunks))
    return chunks


def _enforce_max(text: str, max_chars: int) -> list[str]:
    return [text[i:i + max_chars].strip() for i in range(0, len(text), max_chars) if text[i:i + max_chars].strip()]


def _make_chunks(
    pieces: list[str],
    document: dict[str, str],
    document_index: int,
    existing: list[DocumentChunk],
) -> list[DocumentChunk]:
    return [
        DocumentChunk(
            text=piece,
            doc_path=document["doc_path"],
            section=document["section"],
            chunk_id=f"{document_index}:{len(existing) + offset}",
        )
        for offset, piece in enumerate(pieces)
    ]
