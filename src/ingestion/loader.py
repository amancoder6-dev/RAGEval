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
        lines = [
            line for line in text.splitlines()
            if "skip to main content" not in line.lower()
            and line.count(" | ") < 2
            and not line.strip().startswith(("Source: http://", "Source: https://"))
        ]
        current = "Introduction"
        hierarchy: list[str] = []
        buffer: list[str] = []
        sections: list[tuple[str, str]] = []
        for line in lines:
            heading = re.match(r"^#{1,6}\s+(.*)$", line)
            plain_heading = re.match(
                r"^(Preamble|Chapter [IVX]+: .+|Article \d+[a-z]?|COMPOSITION|FUNCTIONS AND POWERS|VOTING|PROCEDURE)$",
                line.strip(),
                re.IGNORECASE,
            )
            is_heading = heading or plain_heading
            if is_heading:
                if buffer:
                    sections.append((current, "\n".join(buffer).strip()))
                    buffer = []
                if heading:
                    level = len(line) - len(line.lstrip("#"))
                    heading_text = heading.group(1).strip()
                else:
                    level = 2
                    heading_text = line.strip()
                if level <= len(hierarchy):
                    hierarchy = hierarchy[:level - 1]
                hierarchy.append(heading_text)
                current = " § ".join(hierarchy)
            else:
                buffer.append(line)
        if buffer:
            sections.append((current, "\n".join(buffer).strip()))
        relative = path.relative_to(root).as_posix()
        for section, body in sections:
            if body:
                documents.append({"doc_path": relative, "section": section, "text": body})
    return documents
