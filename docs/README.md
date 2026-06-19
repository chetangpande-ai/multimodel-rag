# Documentation guide

This documentation is arranged as a short course. Read it in order the first time; later, use each chapter as a reference.

## Recommended learning path

| Chapter | Question it answers | Practical outcome |
|---|---|---|
| [1. Foundations](01-foundations.md) | What is multimodal RAG, and how is it different from multi-model? | You can identify modalities, pipeline stages, and retrieval model shapes |
| [2. Architectures and tools](02-architectures-and-tools.md) | Where do MinerU, Mistral OCR, Azure Document Intelligence, GLM-OCR, ColPali, and Nemotron fit? | You can select a parsing and retrieval approach without comparing unrelated components |
| [3. Implementation](03-implementation.md) | How does this repository turn a PDF into searchable evidence? | You can run, inspect, and modify every local checkpoint |
| [4. ColPali vs Nemotron](04-colpali-vs-nemotron.md) | Which visual retriever or reranker should I use? | You can choose between multi-vector, single-vector, and cross-encoder models |
| [5. Evaluation](05-evaluation.md) | How do I know whether the additional complexity helps? | You can build a golden set and measure retrieval, answer quality, latency, and cost |

## Suggested sessions

### Session 1: concepts and local baseline

1. Read Chapters 1 and 2.
2. Run `uv run multimodal-rag-lab lesson all`.
3. Inspect `artifacts/index.json` and the PNG files under `artifacts/pages/`.

### Session 2: retrieval experiments

1. Follow Chapter 3.
2. Generate PDF, PPTX, PNG, and JPEG inputs with `make-examples`.
3. Compare the `parse-one-stage` and `parse-two-stage` outputs.
4. Compare `single`, `multi`, and `late-demo` retrieval modes.
5. Replace the sample question or ingest your own PDF.

### Session 3: real visual retrieval

1. Read Chapter 4.
2. Install the `colpali` extra on a GPU-capable machine.
3. Compare real ColPali results against the local text baseline.

### Session 4: production decision

1. Build the evaluation set from Chapter 5.
2. Test at least one extraction-first and one visual-retrieval path.
3. Select an architecture using measured quality, latency, cost, and governance constraints.

## Ground rules used throughout the project

- A file format is not itself a modality. A PDF or PPTX can contain text and visual modalities.
- OCR/parser tools and retrieval models occupy different pipeline stages.
- Retrieval quality should be evaluated before generator quality.
- Page images should be retained when charts, tables, diagrams, typography, or layout can affect the answer.
- The local baseline is intentionally small and explainable; optional extras provide real heavyweight model paths.

[Back to the project README](../README.md)
