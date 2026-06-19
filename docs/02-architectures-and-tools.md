# 2. Architectures and tool options

[Previous: foundations](01-foundations.md) | [Documentation guide](README.md) | [Next: implementation](03-implementation.md)

## Start with the pipeline stage

The easiest way to compare tools is to ask which job they perform:

```text
source document
  -> parse or preserve visual page
  -> create searchable representations
  -> retrieve candidates
  -> rerank candidates
  -> generate a cited answer
```

MinerU and ColPali are not direct alternatives. MinerU parses documents; ColPali retrieves page images. One system can use both.

## Three document-processing architectures

```mermaid
flowchart LR
    S["PDF / PPTX / PNG / JPEG"]

    subgraph C1["Category 1: Visual retrieval"]
        direction TB
        V1["Render full page image"]
        V2["Visual encoder<br/>ColPali / ColQwen / Nemotron Embed VL"]
        V3["Page embeddings<br/>single-vector or multi-vector"]
        V4["Retrieve top-k page images"]
        V1 --> V2 --> V3 --> V4
    end

    subgraph C2["Category 2: End-to-end parsing"]
        direction TB
        E1["Feed page or document"]
        E2["Unified document VLM/OCR<br/>Mistral OCR / PaddleOCR-VL / GLM-OCR model"]
        E3["Structured output<br/>Markdown / HTML / JSON"]
        E4["Chunk and create standard embeddings"]
        E1 --> E2 --> E3 --> E4
    end

    subgraph C3["Category 3: Pipeline parsing"]
        direction TB
        P1["Detect layout"]
        P2["Crop and classify regions<br/>text / table / figure / formula"]
        P3["Specialist models<br/>OCR / table / formula / chart"]
        P4["Reconstruct reading order and hierarchy"]
        P5["Structured text and spatial metadata"]
        P1 --> P2 --> P3 --> P4 --> P5
    end

    S --> V1
    S --> E1
    S --> P1

    V4 --> H["Hybrid candidate set"]
    E4 --> H
    P5 --> H
    H --> R["Optional text or visual reranker"]
    R --> G["Vision-language generator<br/>answer with page citations"]

    classDef visual fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef endtoend fill:#ffedd5,stroke:#ea580c,color:#431407
    classDef pipeline fill:#dcfce7,stroke:#16a34a,color:#052e16
    classDef shared fill:#f3e8ff,stroke:#7e22ce,color:#3b0764
    class V1,V2,V3,V4 visual
    class E1,E2,E3,E4 endtoend
    class P1,P2,P3,P4,P5 pipeline
    class H,R,G shared
```

| Category | What it preserves | Best fit | Main cost |
|---|---|---|---|
| Visual retrieval | Complete page pixels and layout | Charts, diagrams, complex tables, slide decks | GPU and visual-index cost |
| End-to-end parsing | Model-generated structured text | Fast conversion to Markdown/JSON | Less control over intermediate decisions |
| Pipeline parsing | Layout regions, specialist outputs, reading order | Forms, tables, formulas, auditability | More components and reconstruction logic |

These categories can be combined. A production pipeline often uses Category 2 or 3 for searchable text and Category 1 for visual evidence.

### Runnable code examples in this repository

| Architecture | Source file | Local behavior |
|---|---|---|
| One-stage parsing | [`one_stage_document_parsing.py`](../src/multimodal_rag_lab/one_stage_document_parsing.py) | One structured PDF pass returns text and image regions |
| Two-stage parsing | [`two_stage_document_parsing.py`](../src/multimodal_rag_lab/two_stage_document_parsing.py) | Detect regions, recognize them independently, then reconstruct reading order |
| Image-based retrieval | [`image_based_retrieval_colpali.py`](../src/multimodal_rag_lab/image_based_retrieval_colpali.py) | Real ColPali patch embeddings and query-to-page MaxSim |

The local parsing examples use native PDF structure so they run without credentials. Comments identify where production layout detectors, OCR, table, formula, chart, and VLM components would replace the teaching stand-ins.

## Local and self-hosted parsing options

### PyMuPDF

- **Role:** native PDF text extraction and page rendering.
- **Used here:** yes; it powers the default local ingestion path.
- **Choose it when:** PDFs have a good text layer and you need a fast baseline.
- **Limitation:** it is not an OCR or rich layout-understanding system.

### MinerU

- **Role:** broad document conversion with VLM and OCR paths.
- **Inputs:** PDF, DOCX, PPTX, XLSX, images, and web pages.
- **Outputs:** structured Markdown/JSON, tables, formulas, and layout.
- **Choose it when:** you need a self-hostable parser for mixed business documents.
- **Reference:** [MinerU repository](https://github.com/opendatalab/MinerU).

### Docling

- **Role:** document parsing and conversion with local model options.
- **Inputs:** PDF, Office formats, HTML, images, and other formats.
- **Outputs:** Markdown, HTML, lossless JSON, layout, tables, formulas, and OCR.
- **Choose it when:** broad format support and inspectable local output matter.
- **Reference:** [Docling repository](https://github.com/docling-project/docling).

### PaddleOCR

- **Role:** multilingual OCR and document structure extraction.
- **Inputs:** PDFs and images.
- **Outputs:** Markdown/JSON, text, tables, coordinates, and document structure.
- **Choose it when:** scanned, multilingual, table-heavy, or seal-heavy documents matter.
- **Reference:** [PaddleOCR repository](https://github.com/PaddlePaddle/PaddleOCR).

### GLM-OCR

- **Role:** compact multimodal OCR for complex documents.
- **Shape:** open 0.9B model, with local serving and API paths.
- **Strengths:** text, tables, formulas, code-heavy pages, seals, and information extraction.
- **Choose it when:** you want a relatively small open document VLM.
- **Nuance:** the core model looks end-to-end, while the documented full system also uses layout detection. It can therefore participate in Category 2 or 3 depending on deployment.
- **Reference:** [GLM-OCR repository](https://github.com/zai-org/GLM-OCR).

## Managed parsing options

### Mistral Document AI OCR

- **Role:** managed document OCR and structured extraction.
- **Inputs:** PDF, PPTX, DOCX, and common image formats.
- **Outputs:** per-page Markdown, tables, images/bounding boxes, and metadata.
- **Choose it when:** speed to a managed proof of concept matters more than self-hosting.
- **Trade-off:** external API cost, data governance, and provider dependency.
- **Reference:** [Mistral OCR documentation](https://docs.mistral.ai/capabilities/document_ai/basic_ocr/).

### Azure AI Document Intelligence

- **Role:** managed extraction of text, reading order, headings, tables, selections, and layout.
- **Inputs:** PDF, images, DOCX, PPTX, XLSX, and HTML for supported models.
- **Choose it when:** Azure governance, identity, networking, and enterprise integration are priorities.
- **Trade-off:** service cost and the risk of losing visual meaning if page images are discarded after extraction.
- **Architecture note:** treat it as a managed parsing boundary. Its internal model stages are not exposed and should not be guessed from the public API.
- **Reference:** [Document Intelligence layout model](https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/prebuilt/layout?view=doc-intel-4.0.0).

### LlamaParse

- **Role:** managed agentic OCR and document parsing.
- **Outputs:** LLM-ready Markdown and structured data.
- **Choose it when:** you want a RAG-oriented managed parsing workflow.
- **Trade-off:** external platform dependency and usage cost.
- **Reference:** [LlamaParse documentation](https://developers.llamaindex.ai/python/cloud/llamaparse/).

### NVIDIA NeMo Retriever Parse

- **Role:** page-image parsing into text, metadata, and table-aware structured content.
- **Deployment:** NVIDIA NIM/API or downloadable deployment.
- **Choose it when:** the production stack already uses NVIDIA GPUs and NIM services.
- **Trade-off:** GPU and NVIDIA-platform operational footprint.
- **Reference:** [NeMo Retriever Parse](https://build.nvidia.com/nvidia/nemoretriever-parse).

## Retrieval and generation options

| Stage | Approach | Example options | Design note |
|---|---|---|---|
| Text retrieval | Sparse or dense retrieval over parsed chunks | BM25, BGE, E5, Sentence Transformers, Azure OpenAI embeddings | Strong for exact terms, prose, and scalable search |
| Visual retrieval | One vector per page | Nemotron Embed VL | Natural fit for standard ANN vector databases |
| Visual retrieval | Many patch vectors per page | ColPali and ColVision models | Fine-grained MaxSim; higher storage/search cost |
| Search platform | Keyword, vector, or hybrid index | Azure AI Search, Qdrant, Milvus, Weaviate, Vespa, pgvector | Confirm support for the chosen vector representation |
| Reranking | Re-score a candidate set | Nemotron Rerank VL, ColPali shortlist scoring, text cross-encoders, Azure semantic ranker | Apply only after a cheaper retriever |
| Generation | Answer from selected text and page images | Azure OpenAI or another vision-language model | Require page citations and evidence-only prompts |

## Common solution recipes

### Azure-native enterprise path

```text
Blob Storage
  -> Azure AI Document Intelligence
  -> retain extracted text, metadata, and rendered page images
  -> Azure AI Search hybrid retrieval
  -> optional external ColPali or Nemotron visual stage
  -> optional visual reranker
  -> Azure OpenAI vision-language generator
```

### Local and private path

```text
MinerU / Docling / PaddleOCR / GLM-OCR
  -> local text and page-image representations
  -> Qdrant / Milvus / Vespa
  -> ColPali visual retrieval
  -> local vision-language generator
```

### High-scale path

```text
parser or OCR
  -> keyword + single-vector candidates from millions of pages
  -> top 20-100 candidates
  -> visual cross-encoder or ColPali shortlist scoring
  -> top 3-8 pages
  -> generator
```

## How to choose

1. **Start with source quality.** Native text PDFs need less OCR than scans or photographs.
2. **Identify visual questions.** Charts and diagrams justify retaining page images.
3. **Choose deployment boundaries.** Decide whether documents may leave your network.
4. **Choose the retrieval representation.** Text chunks, one visual vector, or many patch vectors have different index requirements.
5. **Add reranking only after measuring the first stage.** Complexity should address a demonstrated ranking problem.
6. **Benchmark on your documents.** Do not select a parser or retriever from a generic leaderboard alone.

For this lab, the recommended progression is:

```text
PyMuPDF baseline
  -> one richer parser
  -> real ColPali visual retrieval
  -> hybrid candidate fusion
  -> multistage reranking
```

[Previous: foundations](01-foundations.md) | [Next: implementation](03-implementation.md)
