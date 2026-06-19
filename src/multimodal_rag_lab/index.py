from __future__ import annotations

import json
from pathlib import Path

from .models import PageRecord
from .pdf import render_pdf


INDEX_VERSION = 1


def ingest_pdf(pdf_path: Path, artifacts_dir: Path, dpi: int = 120) -> list[PageRecord]:
    pages = render_pdf(pdf_path, artifacts_dir / "pages", dpi=dpi)
    save_index(pages, artifacts_dir / "index.json")
    return pages


def save_index(pages: list[PageRecord], index_path: Path) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": INDEX_VERSION,
        "representation": ["page_text", "page_image"],
        "pages": [page.to_dict() for page in pages],
    }
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_index(index_path: Path) -> list[PageRecord]:
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Index not found: {index_path}. Run the ingest command first."
        )
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != INDEX_VERSION:
        raise ValueError(f"Unsupported index schema: {payload.get('schema_version')}")
    return [PageRecord.from_dict(value) for value in payload["pages"]]

