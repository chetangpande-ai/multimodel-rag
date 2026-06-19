# 5. Evaluation guide

[Previous: ColPali vs Nemotron](04-colpali-vs-nemotron.md) | [Documentation guide](README.md)

## Why evaluation comes before architecture selection

A multimodal pipeline can be slower and more expensive while producing no benefit if the test questions are answerable from plain text. Evaluate each stage independently so fluent generation cannot hide poor retrieval.

The central question is:

> Does the additional parser, visual retriever, or reranker find evidence that the simpler baseline misses?

## Build a golden set

Start with 20-50 representative documents and manually create questions with known evidence pages.

Include these question types:

| Type | Example | What it tests |
|---|---|---|
| Exact text | What is policy FIN-042? | Keyword and text extraction |
| Semantic prose | What approval is needed for a large invoice? | Dense or semantic retrieval |
| Table lookup | Who approves amounts above $50,000? | Table extraction and page ranking |
| Chart lookup | Which quarter has the tallest bar? | Visual page understanding |
| Chart comparison | How much larger is Q4 than Q1? | Visual retrieval plus generation reasoning |
| Diagram relationship | What component follows the visual encoder? | Layout and diagram understanding |
| Spatial question | What warning appears below the table? | Page layout and reading order |
| Scanned text | What date appears on the scanned form? | OCR quality |
| Negative question | Does the policy define travel limits? | Abstention and hallucination resistance |

Each golden record should contain:

```text
question_id
question
source_document
relevant_page_numbers
reference_answer
question_type
requires_visual_evidence
notes
```

## Evaluate parsing separately

Before retrieval, compare parser output against the source page:

- text recognition accuracy;
- reading order;
- heading and section hierarchy;
- table rows, columns, and merged cells;
- formula preservation;
- bounding-box accuracy;
- chart/figure preservation;
- supported languages;
- latency per page; and
- cost per page.

For structured fields, use exact-match or field-level precision/recall. For tables, compare cells and structure, not only flattened text.

## Evaluate retrieval separately

### Recall@k

Did at least one relevant page appear in the first `k` results?

```text
Recall@k = questions with a relevant page in top-k / total questions
```

Measure at `k = 1, 3, 5, 10`.

### Mean Reciprocal Rank

How high was the first relevant page?

```text
RR(question) = 1 / rank of first relevant page
MRR = mean RR across questions
```

### nDCG@k

Use nDCG when several pages have different relevance levels. It rewards placing highly relevant pages earlier.

### Slice results by question type

An overall average can hide the reason to use multimodal retrieval. Report separate results for:

- text-only questions;
- tables;
- charts;
- diagrams;
- scanned pages; and
- layout-dependent questions.

## Evaluate generation separately

For each answer, record:

- **Correctness:** does it match the reference answer?
- **Faithfulness:** is every claim supported by retrieved evidence?
- **Citation accuracy:** does every citation point to the correct page?
- **Completeness:** were all requested parts answered?
- **Abstention:** does the system say the answer is absent when necessary?

Evaluate with the same retrieved pages when comparing generators. Otherwise retrieval differences contaminate the generator comparison.

## Measure operational cost

Record both index-time and query-time measurements:

| Measurement | Why it matters |
|---|---|
| Parsing seconds/page | Ingestion throughput |
| Embedding seconds/page | GPU capacity required for indexing |
| Bytes/page in index | Storage and memory cost |
| First-stage query latency | User-facing baseline latency |
| Reranker latency/candidate | Cost of increasing candidate count |
| Generator latency and tokens | Final response cost |
| Peak CPU/GPU memory | Deployment feasibility |
| API cost/document and query | Managed-service budget |

## Recommended experiment matrix

Keep the corpus and golden set constant:

| Experiment | Ingestion | Retrieval | Reranking | Purpose |
|---|---|---|---|---|
| A: baseline | PyMuPDF native text | BM25 | None | Minimum-cost reference |
| B: rich parser | MinerU, Docling, Azure DI, or another parser | BM25/dense | None | Measure extraction benefit |
| C: visual | Page images | ColPali | None | Measure visual retrieval benefit |
| D: pooled visual | Page images | Nemotron Embed VL | None | Measure scalable visual embedding quality |
| E: multistage | Text/hybrid or pooled visual | Candidate retrieval | Nemotron Rerank VL or ColPali | Measure precision gain from reranking |
| F: hybrid | Rich text + page images | Fused text and visual candidates | Optional | Measure combined coverage |

## Decision gates

Adopt a more complex component only if it passes a predefined gate. Example gates:

- visual Recall@3 improves by at least 10 points on chart/diagram questions;
- text Recall@3 does not fall by more than 2 points;
- p95 retrieval latency stays under the application target;
- cost remains within the document/query budget; and
- every answer includes a correct page citation.

The exact thresholds depend on the application, but deciding them before testing reduces model-selection bias.

## First experiments in this repository

1. Run `uv run multimodal-rag-lab lesson all` and capture the local baseline.
2. Remove the prose summary beneath the sample revenue chart.
3. Ask "Which quarter has the tallest bar?" using BM25 and real ColPali.
4. Add a second, visually similar approval table with different thresholds.
5. Compare single-stage and multistage ranks.
6. Record Recall@1, Recall@3, latency, and index size.

The current automated tests validate pipeline behavior, not model quality. A golden-set evaluation harness is the next major implementation milestone.

[Back to the documentation guide](README.md) | [Back to the project README](../README.md)
