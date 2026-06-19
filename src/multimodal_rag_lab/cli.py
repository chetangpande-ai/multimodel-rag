from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from .answer import evidence_answer, vision_answer
from .colpali_backend import DEFAULT_MODEL, build_colpali_index, search_colpali_index
from .index import ingest_pdf, load_index
from .models import SearchHit
from .pdf import create_sample_pdf
from .retrievers import LocalRetriever


DEFAULT_ARTIFACTS = Path("artifacts")
DEFAULT_SAMPLE = Path("data/sample_finance_report.pdf")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="multimodal-rag-lab",
        description="Learn PDF multimodal RAG through runnable retrieval checkpoints.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample = subparsers.add_parser("make-sample", help="Create the three-page sample PDF")
    sample.add_argument("--output", type=Path, default=DEFAULT_SAMPLE)

    ingest = subparsers.add_parser("ingest", help="Render a PDF and create the page manifest")
    ingest.add_argument("pdf", type=Path)
    ingest.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    ingest.add_argument("--dpi", type=int, default=120)

    search = subparsers.add_parser("search", help="Search the local page manifest")
    search.add_argument("query")
    _add_retrieval_arguments(search)

    ask = subparsers.add_parser("ask", help="Retrieve pages and produce a cited answer")
    ask.add_argument("query")
    _add_retrieval_arguments(ask)
    ask.add_argument("--generator", choices=("evidence", "vision"), default="evidence")

    lesson = subparsers.add_parser("lesson", help="Run lesson 1-5 or all local lessons")
    lesson.add_argument("number", choices=("1", "2", "3", "4", "5", "all"))
    lesson.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)

    colpali_index = subparsers.add_parser(
        "colpali-index", help="Build real multi-vector image embeddings (optional GPU path)"
    )
    colpali_index.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    colpali_index.add_argument("--model", default=DEFAULT_MODEL)

    colpali_search = subparsers.add_parser(
        "colpali-search", help="Search the real ColPali page-image index"
    )
    colpali_search.add_argument("query")
    colpali_search.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    colpali_search.add_argument("--top-k", type=int, default=3)

    subparsers.add_parser("doctor", help="Show available local and optional capabilities")
    return parser


def _add_retrieval_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--mode", choices=("single", "multi", "late-demo"), default="single")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--candidate-k", type=int, default=10)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _dispatch(args)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


def _dispatch(args: argparse.Namespace) -> None:
    if args.command == "make-sample":
        path = create_sample_pdf(args.output)
        print(f"Created sample PDF: {path.resolve()}")
    elif args.command == "ingest":
        pages = ingest_pdf(args.pdf, args.artifacts, dpi=args.dpi)
        print(f"Indexed {len(pages)} pages at {(args.artifacts / 'index.json').resolve()}")
    elif args.command in {"search", "ask"}:
        pages = load_index(args.artifacts / "index.json")
        hits = LocalRetriever(pages).search(
            args.query, mode=args.mode, top_k=args.top_k, candidate_k=args.candidate_k
        )
        if args.command == "search":
            _print_hits(hits)
        elif args.generator == "vision":
            print(vision_answer(args.query, hits))
        else:
            print(evidence_answer(args.query, hits))
    elif args.command == "lesson":
        _run_lessons(args.number, args.artifacts)
    elif args.command == "colpali-index":
        pages = load_index(args.artifacts / "index.json")
        path = build_colpali_index(pages, args.artifacts, model_name=args.model)
        print(f"Saved ColPali page embeddings: {path.resolve()}")
    elif args.command == "colpali-search":
        pages = load_index(args.artifacts / "index.json")
        hits = search_colpali_index(args.query, pages, args.artifacts, top_k=args.top_k)
        _print_hits(hits)
    elif args.command == "doctor":
        _doctor()
    else:
        raise ValueError(f"Unsupported command: {args.command}")


def _run_lessons(number: str, artifacts: Path) -> None:
    selected = {"1", "2", "3", "4", "5"} if number == "all" else {number}
    if "1" in selected:
        path = create_sample_pdf(DEFAULT_SAMPLE)
        print(f"Lesson 1 - PDF with text, chart, table, diagram: {path.resolve()}")
    if selected.intersection({"2", "3", "4", "5"}) and not DEFAULT_SAMPLE.is_file():
        create_sample_pdf(DEFAULT_SAMPLE)
    if "2" in selected:
        pages = ingest_pdf(DEFAULT_SAMPLE, artifacts)
        print(f"Lesson 2 - extracted text + rendered images for {len(pages)} pages")
    if selected.intersection({"3", "4", "5"}) and not (artifacts / "index.json").is_file():
        ingest_pdf(DEFAULT_SAMPLE, artifacts)
    if "3" in selected:
        print("Lesson 3 - single-stage BM25 retrieval")
        _print_hits(_search_lesson(artifacts, "Which quarter had the highest cloud revenue?", "single"))
    if "4" in selected:
        print("Lesson 4 - multistage retrieval: broad candidate search, then reranking")
        _print_hits(_search_lesson(artifacts, "Who approves invoices above $50,000?", "multi"))
        print("Lesson 4b - toy token MaxSim (mechanics only; this is not visual ColPali)")
        _print_hits(_search_lesson(artifacts, "Where are page embeddings stored?", "late-demo"))
    if "5" in selected:
        print("Lesson 5 - retrieval-augmented, cited local answer")
        hits = _search_lesson(artifacts, "Who approves invoices above $50,000?", "multi")
        print(evidence_answer("Who approves invoices above $50,000?", hits))


def _search_lesson(artifacts: Path, query: str, mode: str) -> list[SearchHit]:
    pages = load_index(artifacts / "index.json")
    return LocalRetriever(pages).search(query, mode=mode, top_k=2)


def _print_hits(hits: list[SearchHit]) -> None:
    rows = []
    for rank, hit in enumerate(hits, start=1):
        rows.append(
            {
                "rank": rank,
                "page": hit.page.page_number,
                "score": round(hit.score, 4),
                "candidate_score": (
                    round(hit.candidate_score, 4) if hit.candidate_score is not None else None
                ),
                "method": hit.method,
                "image": hit.page.image_path,
                "text_preview": " ".join(hit.page.text.split())[:160],
            }
        )
    print(json.dumps(rows, indent=2))


def _doctor() -> None:
    capabilities = {
        "local_pdf_pipeline": True,
        "colpali_extra_installed": _module_available("colpali_engine"),
        "vision_generator_extra_installed": _module_available("openai"),
        "azure_search_extra_installed": _module_available("azure.search.documents"),
        "python": sys.version.split()[0],
    }
    print(json.dumps(capabilities, indent=2))


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False
