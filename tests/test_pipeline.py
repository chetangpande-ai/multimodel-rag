from pathlib import Path
from zipfile import is_zipfile

from PIL import Image
from pptx import Presentation

from multimodal_rag_lab.answer_generation import evidence_answer
from multimodal_rag_lab.one_stage_document_parsing import parse_pdf_one_stage
from multimodal_rag_lab.page_index_store import ingest_pdf, load_index
from multimodal_rag_lab.retrieval_strategies import LocalRetriever
from multimodal_rag_lab.sample_multimodal_documents import (
    create_multimodal_examples,
    create_sample_pdf,
)
from multimodal_rag_lab.two_stage_document_parsing import parse_pdf_two_stage


def _sample_index(tmp_path: Path):
    pdf_path = create_sample_pdf(tmp_path / "sample.pdf")
    artifacts = tmp_path / "artifacts"
    pages = ingest_pdf(pdf_path, artifacts, dpi=72)
    return pages, artifacts


def test_ingest_keeps_text_and_page_images(tmp_path: Path) -> None:
    pages, artifacts = _sample_index(tmp_path)

    assert len(pages) == 3
    assert "Q4 was the strongest quarter" in pages[0].text
    assert all(Path(page.image_path).is_file() for page in pages)
    assert load_index(artifacts / "index.json") == pages


def test_single_stage_finds_finance_page(tmp_path: Path) -> None:
    pages, _ = _sample_index(tmp_path)

    hit = LocalRetriever(pages).search(
        "Which quarter had the highest cloud revenue?", mode="single", top_k=1
    )[0]

    assert hit.page.page_number == 1
    assert hit.method == "bm25-single-stage"


def test_multistage_finds_policy_page_and_tracks_candidate_score(tmp_path: Path) -> None:
    pages, _ = _sample_index(tmp_path)

    hit = LocalRetriever(pages).search(
        "Who approves invoices above $50,000?", mode="multi", top_k=1
    )[0]

    assert hit.page.page_number == 3
    assert hit.candidate_score is not None


def test_late_interaction_demo_exposes_maxsim_shape(tmp_path: Path) -> None:
    pages, _ = _sample_index(tmp_path)

    hit = LocalRetriever(pages).search(
        "Where are page embeddings stored?", mode="late-demo", top_k=1
    )[0]

    assert hit.page.page_number == 2
    assert hit.method == "toy-token-maxsim-not-colpali"


def test_evidence_answer_has_page_citation(tmp_path: Path) -> None:
    pages, _ = _sample_index(tmp_path)
    hits = LocalRetriever(pages).search(
        "Who approves invoices above $50,000?", mode="multi", top_k=1
    )

    answer = evidence_answer("Who approves invoices above $50,000?", hits)

    assert "Finance Director" in answer
    assert "page 3" in answer


def test_one_stage_and_two_stage_examples_are_inspectable(tmp_path: Path) -> None:
    pdf_path = create_sample_pdf(tmp_path / "sample.pdf")

    one_stage = parse_pdf_one_stage(pdf_path)
    two_stage = parse_pdf_two_stage(pdf_path)

    assert len(one_stage) == len(two_stage) == 3
    assert one_stage[0].strategy == "one-stage-native-structured-pass"
    assert two_stage[0].strategy == "two-stage-layout-then-recognition"
    assert one_stage[0].elements
    assert two_stage[0].elements
    assert "Northwind FY2025 Results" in one_stage[0].text
    assert "Northwind FY2025 Results" in two_stage[0].text


def test_multimodal_example_bundle_contains_valid_file_types(tmp_path: Path) -> None:
    examples = create_multimodal_examples(tmp_path / "examples")

    assert set(examples) == {"pdf", "pptx", "png", "jpeg"}
    assert all(path.is_file() and path.stat().st_size > 0 for path in examples.values())
    assert is_zipfile(examples["pptx"])
    assert len(Presentation(examples["pptx"]).slides) == 2

    with Image.open(examples["png"]) as png_image:
        assert png_image.format == "PNG"
    with Image.open(examples["jpeg"]) as jpeg_image:
        assert jpeg_image.format == "JPEG"
