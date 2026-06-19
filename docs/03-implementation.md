# 3. Implementation walkthrough

[Previous: architectures and tools](02-architectures-and-tools.md) | [Documentation guide](README.md) | [Next: ColPali vs Nemotron](04-colpali-vs-nemotron.md)

## What this repository implements

The default path is small enough to inspect and runs without credentials:

```text
sample PDF
  -> extract native page text
  -> render each page as PNG
  -> persist a page manifest
  -> retrieve pages with one of three local modes
  -> return ranked evidence or an extractive cited answer
```

The repository also contains optional adapters for real ColPali retrieval and vision-language generation.

## Code map

| Module | Responsibility | Read it when... |
|---|---|---|
| [`pdf.py`](../src/multimodal_rag_lab/pdf.py) | Creates the sample PDF, extracts text, and renders PNG pages | You want to change ingestion or the sample document |
| [`models.py`](../src/multimodal_rag_lab/models.py) | Defines `PageRecord` and `SearchHit` | You want to understand data passed between stages |
| [`index.py`](../src/multimodal_rag_lab/index.py) | Saves and loads `artifacts/index.json` | You want to add index fields or another storage backend |
| [`retrievers.py`](../src/multimodal_rag_lab/retrievers.py) | Implements BM25, transparent reranking, and toy MaxSim | You want to compare retrieval algorithms |
| [`colpali_backend.py`](../src/multimodal_rag_lab/colpali_backend.py) | Implements the optional real ColPali index and search path | You have a GPU and want visual multi-vector retrieval |
| [`answer.py`](../src/multimodal_rag_lab/answer.py) | Implements local evidence and optional vision answers | You want to change generation or prompting |
| [`cli.py`](../src/multimodal_rag_lab/cli.py) | Connects commands to pipeline functions | You want to add a command or trace an end-to-end run |

## Data model

Every indexed page becomes a `PageRecord`:

```text
PageRecord
|-- id             Stable page identifier
|-- source         Absolute source-document path
|-- page_number    One-based page number
|-- text           Native text extracted from the page
`-- image_path     Rendered PNG used by visual retrieval/generation
```

Search returns `SearchHit` values containing the page, final score, method name, and optional first-stage candidate score.

## Generated artifacts

After ingestion:

```text
artifacts/
|-- index.json
`-- pages/
    |-- sample_finance_report-page-001.png
    |-- sample_finance_report-page-002.png
    `-- sample_finance_report-page-003.png
```

After real ColPali indexing:

```text
artifacts/
|-- colpali_embeddings.pt
`-- colpali_manifest.json
```

`artifacts/` is generated and excluded from Git.

## Checkpoint 1: create and inspect the sample

```powershell
uv run multimodal-rag-lab make-sample
```

Open `data/sample_finance_report.pdf`. It contains:

- a revenue bar chart;
- a RAG architecture diagram; and
- an approval-policy table.

These provide text, chart, diagram, table, and layout test cases in one small file.

## Checkpoint 2: create paired page representations

```powershell
uv run multimodal-rag-lab ingest .\data\sample_finance_report.pdf
```

The call path is:

```text
cli.py
  -> index.ingest_pdf
  -> pdf.render_pdf
  -> PageRecord list
  -> index.save_index
```

Inspect `artifacts/index.json`, then open each PNG under `artifacts/pages/`.

This baseline uses the PDF's native text layer. A scanned PDF needs OCR for the text branch, but its pages can still be rendered for the visual branch.

## Checkpoint 3: single-stage retrieval

```powershell
uv run multimodal-rag-lab search "Which quarter had the highest cloud revenue?" --mode single
```

Flow:

```text
query
  -> tokenize
  -> BM25 score every page
  -> return final top-k pages
```

There is no reranker. This is a cheap text baseline, not multimodal retrieval.

## Checkpoint 4: multistage retrieval

```powershell
uv run multimodal-rag-lab search "Who approves invoices above $50,000?" --mode multi
```

Flow:

```text
query
  -> Stage 1: BM25 candidate retrieval
  -> Stage 2: token coverage + bigram coverage reranking
  -> final top-k pages
```

The JSON result includes both `candidate_score` and final `score`, so ranking changes remain visible. The second stage is deliberately transparent and deterministic. It teaches the control flow; it is not a learned cross-encoder.

## Checkpoint 5: understand late interaction

```powershell
uv run multimodal-rag-lab search "Where are page embeddings stored?" --mode late-demo
```

The local lesson:

1. hashes character n-grams into a vector for each text token;
2. computes query-token against document-token similarity;
3. selects the strongest document match for every query token; and
4. averages those maximum similarities.

This explains MaxSim mechanics but does not inspect pixels. Command output labels it `toy-token-maxsim-not-colpali` to prevent confusion.

## Checkpoint 6: produce a cited local answer

```powershell
uv run multimodal-rag-lab ask "Who approves invoices above $50,000?" --mode multi
```

The default `evidence` generator selects the most query-relevant sentence from each retrieved page and adds a source/page citation. It is useful for retrieval debugging because it cannot hide a bad retrieval result behind fluent model output.

## Checkpoint 7: real ColPali retrieval

A CUDA GPU is strongly recommended. The first run downloads model weights.

```powershell
uv sync --extra colpali
uv run multimodal-rag-lab colpali-index
uv run multimodal-rag-lab colpali-search "Which page contains the tallest revenue bar?"
```

Index-time flow:

```text
page PNGs
  -> ColPali visual encoder
  -> patch vectors for every page
  -> artifacts/colpali_embeddings.pt
```

Query-time flow:

```text
text query
  -> ColPali query vectors
  -> token-to-patch MaxSim
  -> ranked page images
```

The first adapter intentionally supports the documented `vidore/colpali-v1.3` class. Other ColVision variants can require a different model and processor class.

## Checkpoint 8: vision-language generation

Copy the configuration template:

```powershell
Copy-Item .env.example .env
uv sync --extra vision
```

Set the provider, key, vision model/deployment, and endpoint values in `.env`, then run:

```powershell
uv run multimodal-rag-lab ask "Explain the revenue chart" --mode multi --generator vision
```

The answer path sends at most the top three retrieved PNG pages to the configured OpenAI-compatible or Azure OpenAI client. The prompt requires page citations and an explicit "answer not present" response when evidence is missing.

## Ingest your own PDF

```powershell
uv run multimodal-rag-lab ingest .\path\to\your-document.pdf
uv run multimodal-rag-lab search "Your question" --mode single
uv run multimodal-rag-lab search "Your question" --mode multi
```

Always inspect the returned `image` path. Confirm that retrieval selected the correct page before judging the answer.

## Azure AI Search boundary

`PageRecord` separates stable page metadata from model-specific vectors. A future Azure AI Search document can map to:

```text
id              Edm.String (key)
source          Edm.String (filterable)
page_number     Edm.Int32  (filterable/sortable)
content         Edm.String (searchable)
image_uri       Edm.String
image_vector    Collection(Edm.Single)
```

Install the SDK boundary with:

```powershell
uv sync --extra azure
```

For Nemotron Embed VL, the vector field should match the model's fixed dimension. Do not flatten a complete ColPali patch matrix into one normal vector field. Use a late-interaction index/service or apply ColPali only to candidates returned by Azure AI Search.

## Known limitations

- The local parser does not OCR scanned PDFs.
- The local `multi` reranker is a teaching heuristic, not a trained model.
- The local `late-demo` mode uses text tokens, not image patches.
- ColPali model weights are not installed by default.
- No vector database or Azure resource is provisioned by the local lab.
- Evaluation data is intentionally separate from the sample; build it using Chapter 5.

## Verify after changes

```powershell
uv run pytest
uv run python -m compileall src
uv run multimodal-rag-lab lesson all
```

[Previous: architectures and tools](02-architectures-and-tools.md) | [Next: ColPali vs Nemotron](04-colpali-vs-nemotron.md)
