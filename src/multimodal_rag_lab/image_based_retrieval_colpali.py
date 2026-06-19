"""Real image-based page retrieval with ColPali.

ColPali is a retriever, not a document parser: it embeds rendered page images
as patch vectors and ranks them against text-query vectors with MaxSim.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from .pipeline_data_models import PageRecord, SearchHit


DEFAULT_MODEL = "vidore/colpali-v1.3"


def build_colpali_index(
    pages: list[PageRecord],
    output_dir: Path,
    model_name: str = DEFAULT_MODEL,
) -> Path:
    """Embed every rendered page as a matrix of ColPali patch vectors."""

    torch, model, processor, device = _load_runtime(model_name)
    document_embeddings = []
    for page in pages:
        with Image.open(page.image_path) as source_image:
            image = source_image.convert("RGB")
            batch = processor.process_images([image]).to(device)
        with torch.inference_mode():
            embedding = model(**batch)

        # Move each page matrix to CPU before collecting the full corpus. This
        # limits GPU memory growth during a small offline indexing run.
        document_embeddings.append(embedding[0].detach().cpu())

    output_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = output_dir / "colpali_embeddings.pt"
    torch.save(torch.stack(document_embeddings), embedding_path)

    # Embeddings and metadata are separated so page IDs remain inspectable JSON
    # while tensors use PyTorch's efficient binary representation.
    manifest = {
        "model": model_name,
        "page_ids": [page.id for page in pages],
        "embedding_file": embedding_path.name,
    }
    (output_dir / "colpali_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return embedding_path


def search_colpali_index(
    query: str,
    pages: list[PageRecord],
    output_dir: Path,
    top_k: int = 3,
) -> list[SearchHit]:
    """Encode a text query and apply ColPali token-to-patch MaxSim scoring."""

    manifest_path = output_dir / "colpali_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("ColPali index missing. Run colpali-index first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_name = str(manifest["model"])

    # Restore the same page order used when the tensor was created. Index order
    # and manifest order must agree for scores to map to correct page metadata.
    page_by_id = {page.id: page for page in pages}
    ordered_pages = [page_by_id[page_id] for page_id in manifest["page_ids"]]

    torch, model, processor, device = _load_runtime(model_name)
    embeddings_path = output_dir / str(manifest["embedding_file"])
    document_embeddings = torch.load(
        embeddings_path, map_location=device, weights_only=True
    )
    query_batch = processor.process_queries([query]).to(device)
    with torch.inference_mode():
        query_embeddings = model(**query_batch)
        scores = processor.score_multi_vector(
            query_embeddings, document_embeddings
        )

    values = scores[0].detach().float().cpu().tolist()
    order = sorted(range(len(values)), key=values.__getitem__, reverse=True)[:top_k]
    return [
        SearchHit(ordered_pages[index], float(values[index]), "colpali-visual-maxsim")
        for index in order
    ]


def _load_runtime(model_name: str) -> tuple[Any, Any, Any, Any]:
    """Load optional heavy dependencies only when ColPali is requested."""

    try:
        import torch
        from colpali_engine.models import ColPali, ColPaliProcessor
        from colpali_engine.utils.torch_utils import get_torch_device
    except ImportError as error:
        raise RuntimeError(
            "ColPali is optional. Install it with: uv sync --extra colpali"
        ) from error

    if not model_name.startswith("vidore/colpali"):
        raise ValueError(
            "This first adapter supports the ColPali checkpoints (for example "
            "vidore/colpali-v1.3). ColQwen uses a different model class."
        )
    device = get_torch_device("auto")
    dtype = (
        torch.bfloat16
        if getattr(device, "type", str(device)) != "cpu"
        else torch.float32
    )
    model = ColPali.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device,
    ).eval()
    processor = ColPaliProcessor.from_pretrained(model_name)
    return torch, model, processor, device

