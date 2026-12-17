from __future__ import annotations

import hashlib
import html
import json
import re
import ssl
import urllib.request
from html.parser import HTMLParser
from pathlib import Path


SOURCES = {
    "un-charter.md": "https://www.un.org/en/about-us/un-charter/full-text",
    "wto-principles.md": "https://www.wto.org/english/thewto_e/whatis_e/tif_e/fact2_e.htm",
    "un-peacekeeping-principles.md": "https://peacekeeping.un.org/en/principles-of-peacekeeping",
    "un-peacekeeping-mandates.md": "https://peacekeeping.un.org/en/peacekeeping",
    "vienna-convention-law-of-treaties.md": "https://legal.un.org/avl/ha/vclt/vclt.html",
    "international-court-of-justice.md": "https://www.icj-cij.org/statute",
    "african-union-overview.md": "https://au.int/en/overview",
    "international-criminal-court.md": "https://www.icc-cpi.int/about/how-the-court-works",
    "geneva-conventions.md": "https://www.icrc.org/en/law-and-policy/geneva-conventions-and-their-commentaries",
}


class TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip_depth = 0
        self.metadata_seen: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "meta":
            metadata = {key: value for key, value in attrs if value}
            name = (metadata.get("name") or metadata.get("property") or "").lower()
            content = metadata.get("content", "")
            if name in {"description", "og:description"} and content and content not in self.metadata_seen:
                self.metadata_seen.add(content)
                self.parts.append(f"\nSource description: {content}\n")
        if tag in {"script", "style", "nav", "header", "footer", "form"}:
            self.skip_depth += 1
        if not self.skip_depth:
            if tag in {"h1", "h2", "h3", "h4"}:
                self.parts.append("\n" + "#" * int(tag[1]) + " ")
            elif tag in {"p", "li", "tr", "td"}:
                self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "nav", "header", "footer", "form"} and self.skip_depth:
            self.skip_depth -= 1
        if not self.skip_depth and tag in {"p", "h1", "h2", "h3", "h4", "li"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            text = html.unescape(data)
            if text.strip():
                self.parts.append(text.strip() + " ")


def fetch_text(url: str) -> str:
    context = ssl.create_default_context()
    request = urllib.request.Request(url, headers={"User-Agent": "RAGEval/1.0 research benchmark"})
    with urllib.request.urlopen(request, context=context, timeout=30) as response:
        raw = response.read().decode("utf-8", errors="replace")
    parser = TextExtractor()
    parser.feed(raw)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    output = root / "data" / "geopolitics_docs"
    output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "source": "authoritative public geopolitics documentation",
        "access_method": "HTTPS download",
        "files": {},
    }
    for filename, url in SOURCES.items():
        try:
            text = fetch_text(url)
        except Exception as error:
            raise RuntimeError(f"Could not fetch {url}: {error}") from error
        if len(text) < 500:
            raise RuntimeError(f"Fetched content was unexpectedly short: {url}")
        document = f"# {filename.replace('-', ' ').replace('.md', '').title()}\n\nSource: {url}\n\n{text}\n"
        path = output / filename
        path.write_text(document, encoding="utf-8")
        manifest["files"][filename] = {
            "source_url": url,
            "sha256": hashlib.sha256(document.encode("utf-8")).hexdigest(),
            "characters": len(document),
        }
    (root / "data" / "geopolitics_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Fetched {len(SOURCES)} geopolitical documents")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
