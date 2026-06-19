# Multimodal sample files

These synthetic files are safe local inputs for parsing and retrieval experiments.

Generate or refresh them with:

```powershell
uv run multimodal-rag-lab make-examples
```

## Included samples

| File | Modalities and structures | Example questions |
|---|---|---|
| `sample_finance_report.pdf` | Native text, bar chart, architecture diagram, policy table | Which quarter had the highest revenue? Who approves invoices above $50,000? |
| `examples/quarterly_report.pdf` | Same three-page PDF content in the generated bundle | Compare text retrieval with page-image retrieval |
| `examples/architecture_overview.pptx` | Slide text, colored process shapes, and bar-like metrics | Which stage follows parsing? Which approach has the highest quality? |
| `examples/service_health_dashboard.png` | Status cards, labels, colors, and a line chart | Which service is degraded? On which day is latency highest? |
| `examples/scanned_invoice.jpg` | Scan-like text, line-item table, total, and approval note | What is the invoice total? Who must approve it? |

## Why several formats?

- **PDF** can expose native text while still containing visual relationships.
- **PPTX** is a structured container with text, shapes, and slide layout.
- **PNG** is a clean visual-only input unless OCR or a VLM interprets it.
- **JPEG** demonstrates lossy, scan-like visual input that requires OCR/VLM processing.

The local one-stage and two-stage parser examples currently accept PDF because they use PyMuPDF as a credential-free teaching backend. Use the PPTX and image samples when evaluating MinerU, Docling, Mistral OCR, Azure AI Document Intelligence, GLM-OCR, or another multimodal parser.
