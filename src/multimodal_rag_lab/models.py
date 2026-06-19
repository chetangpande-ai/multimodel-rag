from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PageRecord:
    """One retrievable PDF page and its two representations."""

    id: str
    source: str
    page_number: int
    text: str
    image_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PageRecord":
        return cls(
            id=str(value["id"]),
            source=str(value["source"]),
            page_number=int(value["page_number"]),
            text=str(value["text"]),
            image_path=str(value["image_path"]),
        )


@dataclass(frozen=True)
class SearchHit:
    page: PageRecord
    score: float
    method: str
    candidate_score: float | None = None

