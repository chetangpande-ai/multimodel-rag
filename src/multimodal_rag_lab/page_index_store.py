"""Persistence for the small, inspectable JSON page manifest."""

from __future__ import annotations

import json
from pathlib import Path

from .pdf_page_processing import render_pdf
from .pipeline_data_models import PageRecord


INDEX_VERSION = 1


def ingest_pdf(pdf_path: Path, artifacts_dir: Path, dpi: int = 120) -> list[PageRecord]:
    """Render a PDF and save its stable page metadata to `index.json`."""

    pages = render_pdf(pdf_path, artifacts_dir / "pages", dpi=dpi)
    save_index(pages, artifacts_dir / "index.json")
    return pages


def save_index(pages: list[PageRecord], index_path: Path) -> None:
    """Persist page metadata in a human-readable, versioned JSON document."""

    index_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": INDEX_VERSION,
        "representation": ["page_text", "page_image"],
        "pages": [page.to_dict() for page in pages],
    }
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_index(index_path: Path) -> list[PageRecord]:
    """Load the page manifest and reject incompatible schema versions."""

    if not index_path.is_file():
        raise FileNotFoundError(
            f"Index not found: {index_path}. Run the ingest command first."
        )
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != INDEX_VERSION:
        raise ValueError(f"Unsupported index schema: {payload.get('schema_version')}")
    return [PageRecord.from_dict(value) for value in payload["pages"]]

