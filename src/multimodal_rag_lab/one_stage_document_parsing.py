"""One-stage document parsing example.

A production one-stage parser normally sends a page to one unified OCR/VLM and
receives structured output in one call. This credential-free teaching example
uses PyMuPDF's single structured-text pass instead. It preserves the same
orchestration shape without pretending to provide OCR or VLM understanding.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf

from .pipeline_data_models import DocumentElement, ParsedPage


def parse_pdf_one_stage(pdf_path: Path) -> list[ParsedPage]:
    """Parse each PDF page in one structured extraction pass.

    Text and image regions come from one `page.get_text("dict")` result. Scanned
    text remains unrecognized because this local example does not run OCR.
    """

    _validate_pdf_path(pdf_path)
    parsed_pages: list[ParsedPage] = []

    with pymupdf.open(pdf_path) as document:
        for zero_based_page, page in enumerate(document):
            # One call returns the page-level structure. No separate layout
            # detector, region crops, or specialist recognition stage follows.
            page_dictionary = page.get_text("dict")
            elements = tuple(_elements_from_page_dictionary(page_dictionary))
            page_text = "\n".join(
                element.text for element in elements if element.text
            ).strip()
            parsed_pages.append(
                ParsedPage(
                    source=str(pdf_path.resolve()),
                    page_number=zero_based_page + 1,
                    strategy="one-stage-native-structured-pass",
                    text=page_text,
                    elements=elements,
                )
            )
    return parsed_pages


def _elements_from_page_dictionary(
    page_dictionary: dict[str, Any],
) -> list[DocumentElement]:
    """Convert PyMuPDF blocks into the project's neutral element model."""

    elements: list[DocumentElement] = []
    for block in page_dictionary.get("blocks", []):
        bounding_box = tuple(float(value) for value in block["bbox"])
        block_type = int(block.get("type", 0))

        if block_type == 0:
            # Text is nested as blocks -> lines -> spans in PyMuPDF's dictionary.
            spans = [
                str(span.get("text", "")).strip()
                for line in block.get("lines", [])
                for span in line.get("spans", [])
                if str(span.get("text", "")).strip()
            ]
            text = " ".join(spans)
            element_type = "text"
        else:
            # The structured pass identifies an image region, but recognition of
            # its contents would require an OCR/VLM model.
            text = ""
            element_type = "image"

        elements.append(
            DocumentElement(
                element_type=element_type,
                text=text,
                bounding_box=bounding_box,
                recognition_stage="unified-structured-pass",
            )
        )
    return elements


def _validate_pdf_path(pdf_path: Path) -> None:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

