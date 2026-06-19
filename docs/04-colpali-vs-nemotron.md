# 4. ColPali vs NVIDIA Nemotron

[Previous: implementation](03-implementation.md) | [Documentation guide](README.md) | [Next: evaluation](05-evaluation.md)

Checked against primary model and platform documentation on **2026-06-19**.

## The short answer

ColPali and Nemotron are not single, directly comparable products:

- **ColPali** is a visual-document retrieval architecture and model family based on multi-vector late interaction.
- **Nemotron** is a broad NVIDIA model family. Multimodal RAG uses specific embedding and reranking models from that family.

Always name both the model and its pipeline role.

## The three relevant choices

### ColPali

- Input document: rendered page image.
- Output: many visual-patch vectors per page.
- Query: multiple query-token vectors.
- Score: token-to-patch MaxSim late interaction.
- Natural role: direct visual retrieval or fine-grained scoring of a shortlist.

ColPali can preserve information that text extraction loses, including layout, charts, tables, diagrams, and typography. The trade-off is a larger and more specialized index.

### Nemotron Embed VL

- Input document: page image, text, or combined image and text.
- Output: one fixed-size vector per document/page.
- Query: one fixed-size vector.
- Score: vector similarity in an ANN index.
- Natural role: scalable first-stage retrieval.

The single-vector representation fits conventional vector databases and Azure AI Search-style vector fields more naturally than a variable ColPali patch matrix.

### Nemotron Rerank VL

- Input: a query and one candidate page together.
- Output: one relevance score.
- Architecture: visual cross-encoder.
- Natural role: second-stage reranking.

It provides deeper query-page interaction but should be run only on candidates, not every page in a large corpus.

## Side-by-side comparison

| Choice | Page representation | Pipeline role | Scaling profile | Best fit |
|---|---|---|---|---|
| ColPali | Many patch vectors | Direct retrieval or shortlist scoring | Rich matching, higher index/search cost | Layout-sensitive and visually rich pages |
| Nemotron Embed VL | One pooled vector | First-stage ANN retrieval | Standard vector-database integration | Large corpora and high query throughput |
| Nemotron Rerank VL | Joint query-page score | Second-stage reranking | Expensive per pair; use a shortlist | Precision-sensitive production pipelines |
| OCR/layout + text retrieval | Text chunks and metadata | First-stage sparse/dense/hybrid retrieval | Mature and operationally efficient | Exact names, IDs, filters, and auditability |

## Single-stage deployments

Use a single retriever when simplicity and latency are the priority:

```text
query
  -> ColPali OR Nemotron Embed VL
  -> top page images
  -> vision-language generator
```

This works well for smaller corpora or when the selected retriever already meets Recall@k and ranking targets.

## Multistage deployments

Use multiple stages when the corpus is large or first-stage results contain false positives:

```text
query
  -> BM25 / hybrid text / Nemotron Embed VL
  -> top 20-100 candidate pages
  -> Nemotron Rerank VL or ColPali shortlist scoring
  -> top 3-8 pages
  -> vision-language generator
```

This separates cheap recall from expensive precision.

## What is used in production?

There is no credible public market-share dataset showing the number of deployments using ColPali, Nemotron, or proprietary alternatives. Avoid claims such as "most companies use X."

The defensible observable patterns are:

1. **Extraction-first retrieval remains common.** Keyword, dense-vector, metadata filtering, and semantic ranking are mature and easy to operate.
2. **Hybrid retrieval is a practical default.** Text handles exact terms and filters; page images recover charts and layout.
3. **Visual page retrieval is growing.** ColPali and ViDoRe made direct page-image retrieval easier to evaluate and reproduce.
4. **Multistage pipelines control cost.** A fast retriever narrows the corpus before visual reranking.
5. **Supported deployment matters.** NVIDIA positions its embedding/reranking models within NeMo Retriever and NIM; ColPali has a strong open-source research and engineering ecosystem.

## Selection rules

Choose **ColPali** first when:

- questions depend heavily on charts, diagrams, tables, or layout;
- the page corpus is manageable or a multi-vector index is available;
- GPU capacity is available; and
- fine-grained retrieval quality is more important than index simplicity.

Choose **Nemotron Embed VL** first when:

- one-vector-per-page ANN search is operationally attractive;
- the corpus is large;
- NVIDIA deployment tooling fits the platform; and
- the first stage needs high throughput.

Add **Nemotron Rerank VL** when:

- Recall@k is good but the best page is ranked too low;
- visually similar false positives appear in candidate results; and
- additional per-query GPU latency is acceptable.

Keep **text and layout extraction** when:

- exact IDs, names, legal clauses, and filters matter;
- citations need searchable text spans;
- auditability or accessibility is required; or
- pages contain a reliable native text layer.

## Recommendation for this project

Use the lab in this order:

1. establish the PyMuPDF + BM25 baseline;
2. run real ColPali on the same page set;
3. measure where visual retrieval improves Recall@k;
4. add a scalable text or pooled-vector first stage; and
5. apply ColPali or a visual cross-encoder only to candidates if full-corpus cost is too high.

This creates evidence for an architecture choice instead of selecting a model family from reputation alone.

## Sources

- [ColPali paper](https://arxiv.org/abs/2407.01449)
- [Official ColPali engine and supported models](https://github.com/illuin-tech/colpali)
- [ColPali v1.3 model card](https://huggingface.co/vidore/colpali-v1.3)
- [NVIDIA Nemotron Embed VL 1B v2 model card](https://huggingface.co/nvidia/llama-nemotron-embed-vl-1b-v2)
- [NVIDIA Nemotron Rerank VL 1B v2 model card](https://huggingface.co/nvidia/llama-nemotron-rerank-vl-1b-v2)
- [Azure AI Search multimodal search overview](https://learn.microsoft.com/en-us/azure/search/multimodal-search-overview)
- [Azure AI Search hybrid search overview](https://learn.microsoft.com/en-us/azure/search/hybrid-search-overview)

[Previous: implementation](03-implementation.md) | [Next: evaluation](05-evaluation.md)
