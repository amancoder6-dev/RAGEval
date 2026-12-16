from __future__ import annotations

from .loader import DocumentChunk


def chunk_simple(documents: list[dict[str, str]], chunk_size: int = 500, overlap: int = 50) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for document_index, document in enumerate(documents):
        text = document["text"]
        start = 0
        chunk_index = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                piece = f"{document['section']}\n{piece}"
                chunks.append(DocumentChunk(
                    text=piece,
                    doc_path=document["doc_path"],
                    section=document["section"],
                    chunk_id=f"{document_index}:{chunk_index}",
                ))
                chunk_index += 1
            if end == len(text):
                break
            start = end - overlap
    return chunks
