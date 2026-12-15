from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    docs = root / "data" / "raw_docs"
    manifest = {
        "source": "cached FastAPI documentation subset",
        "commit_sha": "offline-cached-subset",
        "files": {},
    }
    for path in sorted(docs.rglob("*.md")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["files"][path.relative_to(docs).as_posix()] = digest
    (root / "data" / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Recorded {len(manifest['files'])} documentation files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
