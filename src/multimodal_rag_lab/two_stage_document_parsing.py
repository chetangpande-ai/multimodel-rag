"""Two-stage document parsing example: detect regions, then recognize them.

Stage 1 uses native PDF blocks as a lightweight stand-in for a layout detector.
Stage 2 re-reads each detected region independently. Real deployments can swap
those functions for YOLO/PP-DocLayout and specialist OCR/table/formula models.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

from .pipeline_data_models import BoundingBox, DocumentElement, ParsedPage


@dataclass(frozen=True)
class DetectedRegion:
    """Stage-1 layout result before text or visual recognition."""

    region_type: str
    bounding_box: BoundingBox


def parse_pdf_two_stage(pdf_path: Path) -> list[ParsedPage]:
    """Detect page regions first, then recognize and assemble their contents."""

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    parsed_pages: list[ParsedPage] = []
    with pymupdf.open(pdf_path) as document:
        for zero_based_page, page in enumerate(document):
            detected_regions = detect_layout_regions(page)
            recognized_elements = tuple(
                recognize_region(page, region) for region in detected_regions
            )

            # Reading order is reconstructed explicitly after recognition. The
            # local proxy uses top-to-bottom, then left-to-right ordering.
            ordered_elements = tuple(
                sorted(
                    recognized_elements,
                    key=lambda element: (
                        element.bounding_box[1],
                        element.bounding_box[0],
                    ),
                )
            )
            page_text = "\n".join(
                element.text for element in ordered_elements if element.text
            ).strip()
            parsed_pages.append(
                ParsedPage(
                    source=str(pdf_path.resolve()),
                    page_number=zero_based_page + 1,
                    strategy="two-stage-layout-then-recognition",
                    text=page_text,
                    elements=ordered_elements,
                )
            )
    return parsed_pages


def detect_layout_regions(page: pymupdf.Page) -> list[DetectedRegion]:
    """Stage 1: locate text and image blocks without retaining recognized text."""

    regions: list[DetectedRegion] = []
    for block in page.get_text("blocks"):
        x0, y0, x1, y1 = (float(value) for value in block[:4])
        block_type = int(block[6]) if len(block) > 6 else 0
        regions.append(
            DetectedRegion(
                region_type="image" if block_type == 1 else "text",
                bounding_box=(x0, y0, x1, y1),
            )
        )
    return regions


def recognize_region(
    page: pymupdf.Page,
    region: DetectedRegion,
) -> DocumentElement:
    """Stage 2: recognize one detected region with a type-specific path."""

    if region.region_type == "text":
        clip = pymupdf.Rect(region.bounding_box)
        text = page.get_text("text", clip=clip).strip()
        recognition_stage = "native-text-region-recognition"
    else:
        # A real two-stage pipeline would crop this rectangle and call a chart,
        # table, image-captioning, or OCR model selected by region type.
        text = ""
        recognition_stage = "visual-region-awaiting-specialist-model"

    return DocumentElement(
        element_type=region.region_type,
        text=text,
        bounding_box=region.bounding_box,
        recognition_stage=recognition_stage,
    )

