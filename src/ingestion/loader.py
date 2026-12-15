from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    doc_path: str
    section: str
    chunk_id: str


def load_markdown_docs(raw_docs: str | Path) -> list[dict[str, str]]:
    documents: list[dict[str, str]] = []
    root = Path(raw_docs)
    for path in sorted(root.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        current = "Introduction"
        buffer: list[str] = []
        sections: list[tuple[str, str]] = []
        for line in text.splitlines():
            heading = re.match(r"^#{1,6}\s+(.*)$", line)
            if heading:
                if buffer:
                    sections.append((current, "\n".join(buffer).strip()))
                    buffer = []
                current = heading.group(1).strip()
            else:
                buffer.append(line)
        if buffer:
            sections.append((current, "\n".join(buffer).strip()))
        relative = path.relative_to(root).as_posix()
        for section, body in sections:
            if body:
                documents.append({"doc_path": relative, "section": section, "text": body})
    return documents
