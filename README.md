# PDF Multimodal RAG Lab

A hands-on Python lab for understanding how PDF text, page images, retrieval, reranking, and vision-language generation fit together.

The project starts with a small offline baseline that runs on any machine. Heavyweight ColPali retrieval, a vision generator, and Azure services are optional extensions.

## Run the complete local lab

```powershell
uv sync
uv run multimodal-rag-lab lesson all
```

This command:

1. creates a three-page sample PDF;
2. extracts each page's native text;
3. renders each page as a PNG;
4. compares single-stage and multistage retrieval;
5. demonstrates token-level MaxSim; and
6. produces a cited local evidence answer.

No API key or GPU is required for this path.

## What is implemented?

| Capability | Status | What it means |
|---|---|---|
| PDF text extraction and page rendering | Working locally | PyMuPDF creates paired text and image representations |
| One-stage parsing example | Working locally | One structured PDF pass returns text and image regions |
| Two-stage parsing example | Working locally | Layout regions are detected, recognized, and reassembled |
| Multimodal sample bundle | Working locally | Generates PDF, PPTX, PNG, and JPEG test files |
| Single-stage retrieval | Working locally | BM25 directly ranks PDF pages |
| Multistage retrieval | Working locally | BM25 candidates are passed through a transparent reranker |
| Late-interaction lesson | Working locally | A toy text MaxSim implementation explains the mechanics |
| Local cited answer | Working locally | Extractive evidence answer; no LLM required |
| Real ColPali retrieval | Optional | Requires `uv sync --extra colpali` and model weights |
| Vision-language generation | Optional | Requires `uv sync --extra vision` and provider configuration |
| Azure AI Search adapter | Design documented | The index boundary is defined; cloud deployment is not executed |

The local MaxSim lesson is not visual ColPali. It is deliberately labeled `toy-token-maxsim-not-colpali` in command output.

## System at a glance

```mermaid
flowchart LR
    A[PDF] --> B[Page text]
    A --> C[Page image]
    B --> D[Text retrieval]
    C --> E[Visual retrieval]
    D --> F[Candidate pages]
    E --> F
    F --> G[Optional reranker]
    G --> H[Top text and page images]
    H --> I[Vision-language generator]
    I --> J[Answer with page citations]
```

A parser such as MinerU, Mistral OCR, Azure AI Document Intelligence, or GLM-OCR belongs near the left side. ColPali and Nemotron Embed VL belong in retrieval. They solve different stages and can be used together.

## Choose your reading path

| If you want to... | Start here |
|---|---|
| Understand multimodal vs multi-model | [1. Foundations](docs/01-foundations.md) |
| Compare OCR, parsers, and visual retrieval approaches | [2. Architectures and tool options](docs/02-architectures-and-tools.md) |
| Follow the code one checkpoint at a time | [3. Implementation walkthrough](docs/03-implementation.md) |
| Compare ColPali and NVIDIA Nemotron | [4. ColPali vs Nemotron](docs/04-colpali-vs-nemotron.md) |
| Build a meaningful benchmark | [5. Evaluation guide](docs/05-evaluation.md) |

The [documentation guide](docs/README.md) provides the recommended order and expected outcome of each chapter.

## Common commands

```powershell
# Show installed capabilities
uv run multimodal-rag-lab doctor

# Create and ingest the included sample
uv run multimodal-rag-lab make-sample
uv run multimodal-rag-lab ingest .\data\sample_finance_report.pdf

# Generate more multimodal file examples
uv run multimodal-rag-lab make-examples

# Compare one-stage and two-stage PDF parsing
uv run multimodal-rag-lab parse-one-stage .\data\sample_finance_report.pdf
uv run multimodal-rag-lab parse-two-stage .\data\sample_finance_report.pdf

# Compare retrieval modes
uv run multimodal-rag-lab search "Which quarter had the highest revenue?" --mode single
uv run multimodal-rag-lab search "Who approves invoices above $50,000?" --mode multi
uv run multimodal-rag-lab search "Where are page embeddings stored?" --mode late-demo

# Retrieve and return cited local evidence
uv run multimodal-rag-lab ask "Who approves invoices above $50,000?" --mode multi
```

Use your own PDF:

```powershell
uv run multimodal-rag-lab ingest .\path\to\document.pdf
uv run multimodal-rag-lab search "Your question" --mode multi
```

## Project map

```text
.
|-- README.md                     Project entry point
|-- data/
|   |-- README.md                 Sample catalogue and questions
|   |-- sample_finance_report.pdf Included visual test document
|   `-- examples/
|       |-- quarterly_report.pdf
|       |-- architecture_overview.pptx
|       |-- service_health_dashboard.png
|       `-- scanned_invoice.jpg
|-- docs/
|   |-- README.md                 Guided documentation index
|   |-- 01-foundations.md         Concepts and terminology
|   |-- 02-architectures-and-tools.md
|   |-- 03-implementation.md      Code and command walkthrough
|   |-- 04-colpali-vs-nemotron.md Model and market comparison
|   `-- 05-evaluation.md          Benchmark design
|-- src/multimodal_rag_lab/
|   |-- README.md                 Source code map
|   |-- sample_multimodal_documents.py
|   |-- one_stage_document_parsing.py
|   |-- two_stage_document_parsing.py
|   |-- image_based_retrieval_colpali.py
|   |-- pdf_page_processing.py
|   |-- page_index_store.py
|   |-- retrieval_strategies.py
|   |-- answer_generation.py
|   |-- pipeline_data_models.py
|   `-- cli.py
`-- tests/test_pipeline.py        End-to-end local checks
```

Generated files are written under `artifacts/` and are intentionally ignored by Git.

## Optional real-model paths

Real ColPali page-image retrieval:

```powershell
uv sync --extra colpali
uv run multimodal-rag-lab colpali-index
uv run multimodal-rag-lab colpali-search "Which page contains the revenue chart?"
```

Vision-language generation:

```powershell
Copy-Item .env.example .env
uv sync --extra vision
uv run multimodal-rag-lab ask "Explain the revenue chart" --mode multi --generator vision
```

Configure `.env` before using the second command. Only retrieved page images are sent to the configured provider.

## Verify the project

```powershell
uv run pytest
uv run python -m compileall src
uv run multimodal-rag-lab lesson all
```
