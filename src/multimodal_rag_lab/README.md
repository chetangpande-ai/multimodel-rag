# Source code map

Python module names use underscores because hyphens cannot be imported.

## Approach examples

| File | Architecture represented |
|---|---|
| `one_stage_document_parsing.py` | One unified page/document parsing pass |
| `two_stage_document_parsing.py` | Layout detection followed by region recognition and assembly |
| `image_based_retrieval_colpali.py` | Page-image embeddings and ColPali late-interaction retrieval |

ColPali is named **retrieval**, not parsing, because it ranks page images rather than converting documents to Markdown or JSON.

## Shared pipeline files

| File | Responsibility |
|---|---|
| `sample_multimodal_documents.py` | Generate PDF, PPTX, PNG, and JPEG examples |
| `pdf_page_processing.py` | Extract PDF text and render page PNG files |
| `page_index_store.py` | Save and load the page manifest |
| `retrieval_strategies.py` | BM25, transparent multistage reranking, and toy MaxSim |
| `answer_generation.py` | Local cited evidence and optional vision-model answers |
| `pipeline_data_models.py` | Stable records exchanged between stages |
| `cli.py` | Public commands and pipeline orchestration |
| `__main__.py` | `python -m multimodal_rag_lab` entry point |

## Local data flow

```text
sample_multimodal_documents
  -> pdf_page_processing
  -> page_index_store
  -> retrieval_strategies
  -> answer_generation
```

The parsing approach examples are separate so their outputs can be inspected without confusing parsing stages with retrieval stages.
