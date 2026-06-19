"""Generate deterministic multimodal files for local parsing experiments.

The sample bundle deliberately includes different containers and modalities:

* PDF: native text, vector shapes, chart, diagram, and table.
* PPTX: slide text, shapes, and a chart-like visual.
* PNG: a clean dashboard/infographic image.
* JPEG: a noisy scan-like invoice image.

These files are synthetic and contain no external or sensitive data.
"""

from __future__ import annotations

import random
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.slide import Slide
from pptx.util import Inches, Pt


def create_multimodal_examples(output_dir: Path) -> dict[str, Path]:
    """Create a PDF, PPTX, PNG, and JPEG example and return their paths."""

    output_dir.mkdir(parents=True, exist_ok=True)
    examples = {
        "pdf": create_sample_pdf(output_dir / "quarterly_report.pdf"),
        "pptx": create_sample_pptx(output_dir / "architecture_overview.pptx"),
        "png": create_sample_png(output_dir / "service_health_dashboard.png"),
        "jpeg": create_sample_jpeg(output_dir / "scanned_invoice.jpg"),
    }
    return examples


def create_sample_pdf(output_path: Path) -> Path:
    """Create a three-page PDF containing a chart, diagram, and policy table."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()

    page = document.new_page(width=595, height=842)
    _pdf_heading(page, "Northwind FY2025 Results", "A visual-document retrieval sample")
    page.insert_text((55, 145), "Quarterly cloud revenue (USD millions)", fontsize=14)
    quarters = [
        ("Q1", 18, (0.25, 0.55, 0.85)),
        ("Q2", 24, (0.2, 0.7, 0.55)),
        ("Q3", 21, (0.95, 0.65, 0.2)),
        ("Q4", 32, (0.75, 0.35, 0.65)),
    ]
    x_position = 75
    for label, value, color in quarters:
        bar_height = value * 8
        page.draw_rect(
            pymupdf.Rect(x_position, 530 - bar_height, x_position + 75, 530),
            color=color,
            fill=color,
        )
        page.insert_text((x_position + 23, 553), label, fontsize=12)
        page.insert_text((x_position + 24, 520 - bar_height), str(value), fontsize=12)
        x_position += 115
    page.insert_textbox(
        pymupdf.Rect(55, 600, 540, 720),
        "Summary: Q4 was the strongest quarter at $32M. Annual cloud revenue was $95M, "
        "up 19% year over year. The chart is deliberately part of the page image so a "
        "visual retriever can use layout and graphics as well as text.",
        fontsize=12,
        lineheight=1.35,
    )

    page = document.new_page(width=595, height=842)
    _pdf_heading(page, "Multimodal RAG Architecture", "Page-level indexing pattern")
    boxes = [
        (pymupdf.Rect(45, 210, 165, 285), "PDF\npages", (0.9, 0.95, 1.0)),
        (pymupdf.Rect(235, 210, 355, 285), "Visual\nencoder", (0.9, 1.0, 0.92)),
        (pymupdf.Rect(425, 210, 550, 285), "Vector\nindex", (1.0, 0.95, 0.85)),
        (pymupdf.Rect(235, 410, 355, 485), "Reranker", (1.0, 0.9, 0.92)),
        (pymupdf.Rect(425, 410, 550, 485), "Vision\nLLM", (0.95, 0.9, 1.0)),
    ]
    for rectangle, label, color in boxes:
        page.draw_rect(rectangle, color=(0.2, 0.25, 0.35), fill=color, width=1.5)
        page.insert_textbox(
            rectangle + (0, 18, 0, 0),
            label,
            fontsize=13,
            align=pymupdf.TEXT_ALIGN_CENTER,
        )
    for start, end in [
        ((165, 247), (235, 247)),
        ((355, 247), (425, 247)),
        ((487, 285), (295, 410)),
        ((355, 447), (425, 447)),
    ]:
        page.draw_line(start, end, color=(0.2, 0.25, 0.35), width=2)
    page.insert_textbox(
        pymupdf.Rect(55, 570, 540, 720),
        "The vector index stores page embeddings and metadata. At query time, a fast "
        "retriever produces candidates. A reranker is optional but normally improves "
        "precision before selected page images are sent to a vision-language generator.",
        fontsize=12,
        lineheight=1.35,
    )

    page = document.new_page(width=595, height=842)
    _pdf_heading(page, "Expense Approval Policy", "Policy FIN-042")
    rows = [
        ("Expense amount", "Required approval"),
        ("Up to $5,000", "Line manager"),
        ("$5,001 to $50,000", "Department head"),
        ("Above $50,000", "Finance director"),
    ]
    top, left, row_height = 190, 65, 58
    widths = (215, 250)
    for row_number, row in enumerate(rows):
        y_position = top + row_number * row_height
        fill = (0.88, 0.92, 0.98) if row_number == 0 else (1, 1, 1)
        page.draw_rect(
            pymupdf.Rect(left, y_position, left + sum(widths), y_position + row_height),
            color=(0.25, 0.3, 0.4),
            fill=fill,
        )
        page.draw_line(
            (left + widths[0], y_position),
            (left + widths[0], y_position + row_height),
            color=(0.25, 0.3, 0.4),
        )
        page.insert_textbox(
            pymupdf.Rect(left + 10, y_position + 18, left + widths[0] - 5, y_position + row_height),
            row[0],
            fontsize=11,
        )
        page.insert_textbox(
            pymupdf.Rect(
                left + widths[0] + 10,
                y_position + 18,
                left + sum(widths) - 5,
                y_position + row_height,
            ),
            row[1],
            fontsize=11,
        )
    page.insert_textbox(
        pymupdf.Rect(65, 500, 530, 660),
        "All invoices above $50,000 require Finance Director approval before a purchase "
        "order is issued. Emergency purchases still require retrospective approval within "
        "two business days.",
        fontsize=12,
        lineheight=1.4,
    )

    document.set_metadata(
        {"title": "Multimodal RAG Lab Sample", "author": "multimodal-rag-lab"}
    )
    document.save(output_path)
    document.close()
    return output_path


def create_sample_png(output_path: Path) -> Path:
    """Create a dashboard image with text, status cards, and a line chart."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (1200, 800), "#f7fafc")
    draw = ImageDraw.Draw(image)
    title_font = _font(42)
    heading_font = _font(26)
    body_font = _font(21)

    draw.rectangle((0, 0, 1200, 105), fill="#1f3a5f")
    draw.text((45, 28), "Service Health Dashboard", fill="white", font=title_font)
    draw.text((900, 40), "June 2026", fill="#dbeafe", font=body_font)

    cards = [
        ("API Gateway", "Healthy", "#dcfce7", "#166534"),
        ("Document Parser", "Degraded", "#fef3c7", "#92400e"),
        ("Vector Index", "Healthy", "#dcfce7", "#166534"),
    ]
    for index, (name, status, background, foreground) in enumerate(cards):
        left = 45 + index * 385
        draw.rounded_rectangle((left, 145, left + 345, 280), radius=18, fill=background)
        draw.text((left + 25, 175), name, fill="#1f2937", font=heading_font)
        draw.text((left + 25, 225), status, fill=foreground, font=body_font)

    draw.text((55, 335), "Retrieval latency (milliseconds)", fill="#1f2937", font=heading_font)
    chart_box = (70, 400, 1130, 700)
    draw.rectangle(chart_box, outline="#94a3b8", width=2)
    points = [(110, 620), (300, 570), (490, 600), (680, 480), (870, 500), (1080, 430)]
    draw.line(points, fill="#2563eb", width=8, joint="curve")
    for point in points:
        draw.ellipse((point[0] - 9, point[1] - 9, point[0] + 9, point[1] + 9), fill="#1d4ed8")
    for index, label in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat")):
        draw.text((90 + index * 190, 715), label, fill="#475569", font=body_font)

    image.save(output_path, format="PNG")
    return output_path


def create_sample_jpeg(output_path: Path) -> Path:
    """Create a scan-like invoice with text, a table, and mild visual noise."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (1000, 1300), "#f6f1e5")
    draw = ImageDraw.Draw(image)
    title_font = _font(46)
    heading_font = _font(28)
    body_font = _font(23)

    draw.text((70, 55), "CONTOSO SERVICES - INVOICE", fill="#222222", font=title_font)
    draw.text((70, 135), "Invoice: INV-2026-1042", fill="#333333", font=body_font)
    draw.text((650, 135), "Date: 2026-06-19", fill="#333333", font=body_font)
    draw.line((70, 190, 930, 190), fill="#555555", width=3)

    rows = [
        ("Managed support - May", "1", "$12,500"),
        ("Incident response hours", "18", "$3,600"),
        ("Monitoring platform", "1", "$2,250"),
    ]
    draw.text((80, 250), "Description", fill="#111111", font=heading_font)
    draw.text((650, 250), "Qty", fill="#111111", font=heading_font)
    draw.text((780, 250), "Amount", fill="#111111", font=heading_font)
    draw.line((70, 305, 930, 305), fill="#666666", width=2)
    for row_number, row in enumerate(rows):
        y_position = 350 + row_number * 95
        draw.text((80, y_position), row[0], fill="#222222", font=body_font)
        draw.text((670, y_position), row[1], fill="#222222", font=body_font)
        draw.text((790, y_position), row[2], fill="#222222", font=body_font)
        draw.line((70, y_position + 55, 930, y_position + 55), fill="#b0a999", width=1)

    draw.text((640, 700), "TOTAL", fill="#111111", font=heading_font)
    draw.text((790, 700), "$18,350", fill="#111111", font=heading_font)
    draw.rounded_rectangle((70, 820, 930, 1010), radius=12, outline="#8b5e3c", width=3)
    draw.text((95, 850), "Approval note", fill="#6b3f22", font=heading_font)
    draw.text(
        (95, 910),
        "Department Head approval required before payment.",
        fill="#333333",
        font=body_font,
    )

    # Seeded noise makes the image look scanned while keeping tests deterministic.
    random_generator = random.Random(42)
    for _ in range(180):
        x_position = random_generator.randrange(20, 980)
        y_position = random_generator.randrange(20, 1280)
        shade = random_generator.choice((205, 215, 225))
        draw.point((x_position, y_position), fill=(shade, shade, shade))

    image.save(output_path, format="JPEG", quality=88)
    return output_path


def create_sample_pptx(output_path: Path) -> Path:
    """Create a two-slide deck containing text, shapes, and visual relationships."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)

    title_slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    _pptx_text(title_slide, 0.7, 0.6, 12.0, 0.7, "Agentic Document Pipeline", 30, True)
    stages = [
        ("Ingest", 0.8, RGBColor(219, 234, 254)),
        ("Parse", 3.4, RGBColor(255, 237, 213)),
        ("Retrieve", 6.0, RGBColor(220, 252, 231)),
        ("Generate", 8.6, RGBColor(243, 232, 255)),
    ]
    for label, left, color in stages:
        shape = title_slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(left),
            Inches(2.5),
            Inches(2.0),
            Inches(1.25),
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = color
        shape.line.color.rgb = RGBColor(51, 65, 85)
        shape.text_frame.text = label
        shape.text_frame.paragraphs[0].font.size = Pt(22)
        shape.text_frame.paragraphs[0].font.bold = True

    metrics_slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    _pptx_text(metrics_slide, 0.7, 0.5, 12.0, 0.7, "Retrieval Quality by Approach", 30, True)
    values = [("Text BM25", 58, RGBColor(96, 165, 250)),
              ("Hybrid", 79, RGBColor(52, 211, 153)),
              ("Visual + rerank", 91, RGBColor(192, 132, 252))]
    for index, (label, value, color) in enumerate(values):
        top = 1.8 + index * 1.45
        _pptx_text(metrics_slide, 0.8, top, 2.3, 0.5, label, 19, False)
        bar = metrics_slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(3.0),
            Inches(top),
            Inches(value / 10),
            Inches(0.55),
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = color
        bar.line.color.rgb = color
        _pptx_text(metrics_slide, 3.2 + value / 10, top, 1.2, 0.5, f"{value}%", 19, True)

    presentation.save(output_path)
    return output_path


def _pdf_heading(page: pymupdf.Page, title: str, subtitle: str) -> None:
    """Draw the shared header used by all sample PDF pages."""

    page.draw_rect(
        pymupdf.Rect(0, 0, 595, 105),
        color=(0.12, 0.2, 0.35),
        fill=(0.12, 0.2, 0.35),
    )
    page.insert_text((45, 50), title, fontsize=24, color=(1, 1, 1))
    page.insert_text((45, 78), subtitle, fontsize=12, color=(0.82, 0.9, 1.0))


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a readable cross-platform font, falling back to Pillow's default."""

    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _pptx_text(
    slide: Slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_size: int,
    bold: bool,
) -> None:
    """Add a consistently formatted text box to a sample slide."""

    text_box = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    paragraph = text_box.text_frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.size = Pt(font_size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = RGBColor(30, 41, 59)
