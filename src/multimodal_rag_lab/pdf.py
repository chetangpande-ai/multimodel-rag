from __future__ import annotations

import hashlib
from pathlib import Path

import pymupdf

from .models import PageRecord


def _page_id(pdf_path: Path, page_number: int) -> str:
    key = f"{pdf_path.resolve()}::{page_number}".encode("utf-8")
    return hashlib.sha1(key).hexdigest()[:16]


def render_pdf(pdf_path: Path, pages_dir: Path, dpi: int = 120) -> list[PageRecord]:
    """Extract page text and render every page as a PNG."""

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if dpi < 72:
        raise ValueError("dpi must be at least 72")

    pages_dir.mkdir(parents=True, exist_ok=True)
    records: list[PageRecord] = []
    safe_stem = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in pdf_path.stem)

    with pymupdf.open(pdf_path) as document:
        if not document.is_pdf:
            raise ValueError(f"Not a PDF: {pdf_path}")
        for zero_based_number, page in enumerate(document):
            page_number = zero_based_number + 1
            image_path = pages_dir / f"{safe_stem}-page-{page_number:03d}.png"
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


def create_sample_pdf(output_path: Path) -> Path:
    """Create a small PDF containing prose, a chart, a table, and a diagram."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()

    page = document.new_page(width=595, height=842)
    _heading(page, "Northwind FY2025 Results", "A visual-document retrieval sample")
    page.insert_text((55, 145), "Quarterly cloud revenue (USD millions)", fontsize=14)
    quarters = [("Q1", 18, (0.25, 0.55, 0.85)), ("Q2", 24, (0.2, 0.7, 0.55)),
                ("Q3", 21, (0.95, 0.65, 0.2)), ("Q4", 32, (0.75, 0.35, 0.65))]
    x = 75
    for label, value, color in quarters:
        height = value * 8
        page.draw_rect(pymupdf.Rect(x, 530 - height, x + 75, 530), color=color, fill=color)
        page.insert_text((x + 23, 553), label, fontsize=12)
        page.insert_text((x + 24, 520 - height), str(value), fontsize=12)
        x += 115
    page.insert_textbox(
        pymupdf.Rect(55, 600, 540, 720),
        "Summary: Q4 was the strongest quarter at $32M. Annual cloud revenue was $95M, "
        "up 19% year over year. The chart is deliberately part of the page image so a "
        "visual retriever can use layout and graphics as well as text.",
        fontsize=12,
        lineheight=1.35,
    )

    page = document.new_page(width=595, height=842)
    _heading(page, "Multimodal RAG Architecture", "Page-level indexing pattern")
    boxes = [
        (pymupdf.Rect(45, 210, 165, 285), "PDF\npages", (0.9, 0.95, 1.0)),
        (pymupdf.Rect(235, 210, 355, 285), "Visual\nencoder", (0.9, 1.0, 0.92)),
        (pymupdf.Rect(425, 210, 550, 285), "Vector\nindex", (1.0, 0.95, 0.85)),
        (pymupdf.Rect(235, 410, 355, 485), "Reranker", (1.0, 0.9, 0.92)),
        (pymupdf.Rect(425, 410, 550, 485), "Vision\nLLM", (0.95, 0.9, 1.0)),
    ]
    for rect, label, color in boxes:
        page.draw_rect(rect, color=(0.2, 0.25, 0.35), fill=color, width=1.5)
        page.insert_textbox(rect + (0, 18, 0, 0), label, fontsize=13, align=pymupdf.TEXT_ALIGN_CENTER)
    for start, end in [((165, 247), (235, 247)), ((355, 247), (425, 247)),
                       ((487, 285), (295, 410)), ((355, 447), (425, 447))]:
        page.draw_line(start, end, color=(0.2, 0.25, 0.35), width=2)
    page.insert_textbox(
        pymupdf.Rect(55, 570, 540, 720),
        "The vector index stores page embeddings and metadata. At query time, a fast "
        "retriever produces candidates. A reranker is optional but normally improves "
        "precision before selected page images are sent to a vision-language generator.",
        fontsize=12,
        lineheight=1.35,
    )

    page = document.new_page(width=595, height=842)
    _heading(page, "Expense Approval Policy", "Policy FIN-042")
    rows = [
        ("Expense amount", "Required approval"),
        ("Up to $5,000", "Line manager"),
        ("$5,001 to $50,000", "Department head"),
        ("Above $50,000", "Finance director"),
    ]
    top, left, row_height = 190, 65, 58
    widths = (215, 250)
    for row_number, row in enumerate(rows):
        y = top + row_number * row_height
        fill = (0.88, 0.92, 0.98) if row_number == 0 else (1, 1, 1)
        page.draw_rect(pymupdf.Rect(left, y, left + sum(widths), y + row_height),
                       color=(0.25, 0.3, 0.4), fill=fill)
        page.draw_line((left + widths[0], y), (left + widths[0], y + row_height),
                       color=(0.25, 0.3, 0.4))
        page.insert_textbox(pymupdf.Rect(left + 10, y + 18, left + widths[0] - 5, y + row_height),
                            row[0], fontsize=11)
        page.insert_textbox(pymupdf.Rect(left + widths[0] + 10, y + 18,
                                         left + sum(widths) - 5, y + row_height), row[1], fontsize=11)
    page.insert_textbox(
        pymupdf.Rect(65, 500, 530, 660),
        "All invoices above $50,000 require Finance Director approval before a purchase "
        "order is issued. Emergency purchases still require retrospective approval within "
        "two business days.",
        fontsize=12,
        lineheight=1.4,
    )

    document.set_metadata({"title": "Multimodal RAG Lab Sample", "author": "multimodal-rag-lab"})
    document.save(output_path)
    document.close()
    return output_path


def _heading(page: pymupdf.Page, title: str, subtitle: str) -> None:
    page.draw_rect(pymupdf.Rect(0, 0, 595, 105), color=(0.12, 0.2, 0.35), fill=(0.12, 0.2, 0.35))
    page.insert_text((45, 50), title, fontsize=24, color=(1, 1, 1))
    page.insert_text((45, 78), subtitle, fontsize=12, color=(0.82, 0.9, 1.0))

