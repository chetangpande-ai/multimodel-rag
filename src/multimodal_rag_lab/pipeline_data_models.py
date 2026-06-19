"""Shared data structures passed between parsing, retrieval, and generation.

Keeping these records in one plainly named module makes the pipeline boundaries
easy to inspect. Model-specific tensors are intentionally stored elsewhere.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


BoundingBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class DocumentElement:
    """A text or visual region produced by a document parsing approach."""

    element_type: str
    text: str
    bounding_box: BoundingBox
    recognition_stage: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return asdict(self)


@dataclass(frozen=True)
class ParsedPage:
    """Structured output from a one-stage or two-stage page parser."""

    source: str
    page_number: int
    strategy: str
    text: str
    elements: tuple[DocumentElement, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return asdict(self)


@dataclass(frozen=True)
class PageRecord:
    """One retrievable PDF page and its text/image representations."""

    id: str
    source: str
    page_number: int
    text: str
    image_path: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the stable page metadata, not model-specific vectors."""

        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PageRecord":
        """Rebuild a page record loaded from the JSON manifest."""

        return cls(
            id=str(value["id"]),
            source=str(value["source"]),
            page_number=int(value["page_number"]),
            text=str(value["text"]),
            image_path=str(value["image_path"]),
        )


@dataclass(frozen=True)
class SearchHit:
    """A ranked page plus enough scoring detail to debug retrieval."""

    page: PageRecord
    score: float
    method: str
    candidate_score: float | None = None

