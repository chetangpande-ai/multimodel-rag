# 1. Foundations

[Documentation guide](README.md) | [Next: architectures and tools](02-architectures-and-tools.md)

## Multimodal vs multi-model

These terms describe different properties:

- **Multimodal** means the system uses more than one kind of information, such as text, images, tables, diagrams, audio, or video.
- **Multi-model** means the system uses more than one model, such as an embedding model, a reranker, and a generator.

A system can be one, both, or neither.

### Are PDF, PPTX, PNG, and JPEG multimodal?

They are file formats, not modalities:

- PDF and PPTX are containers that can include text, photographs, charts, diagrams, and tables.
- PNG and JPEG are image formats and therefore carry a visual modality.

The pipeline determines whether the solution is multimodal:

| Processing choice | Classification |
|---|---|
| Extract only PDF text | Text RAG |
| Embed only rendered PDF pages | Visual RAG |
| Retain text, page images, tables, and metadata | Multimodal RAG |
| Use one retriever and one generator | Multi-model system |

## The three jobs in RAG

Retrieval-augmented generation has three core jobs:

1. **Index:** convert source documents into searchable representations.
2. **Retrieve:** identify evidence relevant to a question.
3. **Generate:** answer from the retrieved evidence.

For visually rich documents, a useful evidence unit is a page record containing:

```text
page ID
source document
page number
extracted text
rendered page image
optional table/layout metadata
optional text or visual embeddings
```

## Main document RAG families

| Family | Indexed representation | Strength | Limitation |
|---|---|---|---|
| Extraction-first text RAG | Native/OCR text chunks | Cheap, mature, easy to search | Loses charts and some layout relationships |
| Layout-aware text RAG | Text, sections, tables, bounding boxes | Strong for forms and structured documents | More complex ingestion pipeline |
| Caption-enriched RAG | Text plus generated image/chart descriptions | Works with standard text indexes | Captions can omit or invent details |
| Visual page RAG | Page-image embeddings | Preserves layout, tables, diagrams, and typography | Higher GPU, index, and search cost |
| Hybrid multimodal RAG | Text, page images, and metadata | Broadest coverage | More components to operate and evaluate |

A strong enterprise default is hybrid: keep text for exact names, IDs, filters, and auditability, and keep page images for questions that depend on visual structure.

## Three retrieval model shapes

### 1. Single-vector bi-encoder

The query becomes one vector and every page becomes one vector. Approximate-nearest-neighbor search is straightforward and scales well.

Example: NVIDIA Nemotron Embed VL produces a fixed-size page embedding.

### 2. Multi-vector late interaction

The query becomes a sequence of token vectors and the page becomes a sequence of visual-patch vectors. Each query token selects its strongest matching page patch:

```text
score(query, page) = sum_i max_j (query_token_i dot page_patch_j)
```

ColPali uses this ColBERT-style MaxSim interaction. It preserves fine-grained evidence but stores and compares many vectors per page.

### 3. Cross-encoder reranker

The query and one candidate page are processed together to produce a relevance score. This deeper interaction is accurate but expensive, so it is normally used only after an initial retriever.

Example: NVIDIA Nemotron Rerank VL scores query-page pairs.

## Single-stage vs multistage retrieval

The word "stage" describes the retrieval pipeline, not how many vectors a model produces.

### Single-stage

```text
query -> one retriever -> top-k pages -> generator
```

Examples:

- BM25 directly returns the final pages.
- Nemotron Embed VL searches a vector index and returns the final pages.
- ColPali directly ranks page images using MaxSim.

This is simple and fast, but one model must balance recall and precision.

### Multistage

```text
query -> fast retriever -> candidate pages -> expensive reranker -> top pages -> generator
```

Examples:

- BM25 or dense retrieval followed by a cross-encoder;
- hybrid keyword and vector retrieval followed by semantic ranking;
- Nemotron Embed VL followed by Nemotron Rerank VL; or
- cheap text retrieval followed by ColPali scoring on the shortlist.

This separates high-recall candidate generation from high-precision ranking, at the cost of additional latency and components.

## Retrieval is not generation

ColPali, Nemotron Embed VL, and Nemotron Rerank VL do not write the final answer. They select or order evidence. A separate language or vision-language model consumes the evidence and produces a cited answer.

## Chapter summary

- File formats and modalities are not the same thing.
- Parsers create useful document representations.
- Retrievers select evidence.
- Rerankers improve the order of a small candidate set.
- Generators create the final response.
- A production system can be both multimodal and multi-model.

## Primary references

- [ColPali paper](https://arxiv.org/abs/2407.01449)
- [ColPali engine](https://github.com/illuin-tech/colpali)
- [Nemotron Embed VL model card](https://huggingface.co/nvidia/llama-nemotron-embed-vl-1b-v2)
- [Nemotron Rerank VL model card](https://huggingface.co/nvidia/llama-nemotron-rerank-vl-1b-v2)

[Next: architectures and tools](02-architectures-and-tools.md)
