"""PDF-specific ingestion: stable page IDs, native text, and PNG rendering."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pymupdf

from .pipeline_data_models import PageRecord


def _page_id(pdf_path: Path, page_number: int) -> str:
    """Create a deterministic ID from the source path and page number."""

    key = f"{pdf_path.resolve()}::{page_number}".encode("utf-8")
    return hashlib.sha1(key).hexdigest()[:16]


def render_pdf(pdf_path: Path, pages_dir: Path, dpi: int = 120) -> list[PageRecord]:
    """Extract native page text and render every PDF page as a PNG.

    The text branch supports local BM25 retrieval. The image branch is retained
    for visual retrieval and vision-language generation. This function does not
    OCR scanned pages; those pages simply have an empty native-text field.
    """

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if dpi < 72:
        raise ValueError("dpi must be at least 72")

    pages_dir.mkdir(parents=True, exist_ok=True)
    records: list[PageRecord] = []
    safe_stem = "".join(
        character if character.isalnum() or character in "-_" else "-"
        for character in pdf_path.stem
    )

    with pymupdf.open(pdf_path) as document:
        if not document.is_pdf:
            raise ValueError(f"Not a PDF: {pdf_path}")

        for zero_based_number, page in enumerate(document):
            page_number = zero_based_number + 1
            image_path = pages_dir / f"{safe_stem}-page-{page_number:03d}.png"

            # alpha=False produces a normal RGB-like PNG that downstream vision
            # processors can open without special transparency handling.
            pixmap = page.get_pixmap(dpi=dpi, alpha=False)
            pixmap.save(image_path)

            records.append(
                PageRecord(
                    id=_page_id(pdf_path, page_number),
                    source=str(pdf_path.resolve()),
                    page_number=page_number,
                    text=page.get_text("text").strip(),
                    image_path=str(image_path.resolve()),
                )
            )
    return records

