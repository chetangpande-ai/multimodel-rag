from pathlib import Path

from multimodal_rag_lab.answer import evidence_answer
from multimodal_rag_lab.index import ingest_pdf, load_index
from multimodal_rag_lab.pdf import create_sample_pdf
from multimodal_rag_lab.retrievers import LocalRetriever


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
