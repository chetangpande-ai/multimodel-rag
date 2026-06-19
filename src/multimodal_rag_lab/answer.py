from __future__ import annotations

import base64
import os
import re
from pathlib import Path

from .models import SearchHit
from .retrievers import tokenize


def evidence_answer(query: str, hits: list[SearchHit]) -> str:
    """Build a credential-free, extractive answer with page citations."""

    if not hits:
        return "No evidence was retrieved."
    query_terms = set(tokenize(query))
    evidence: list[str] = []
    for hit in hits:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", hit.page.text)
        ranked = sorted(
            (sentence.strip() for sentence in sentences if sentence.strip()),
            key=lambda sentence: len(query_terms.intersection(tokenize(sentence))),
            reverse=True,
        )
        excerpt = ranked[0] if ranked else "[The page contains no extractable text.]"
        source = Path(hit.page.source).name
        evidence.append(f"- {excerpt} [{source}, page {hit.page.page_number}]")
    return (
        "Local evidence answer (extractive, not an LLM-generated conclusion):\n"
        + "\n".join(evidence)
    )


def vision_answer(query: str, hits: list[SearchHit]) -> str:
    """Send retrieved page images to an OpenAI-compatible or Azure vision model."""

    _load_dotenv_if_available()
    try:
        from openai import AzureOpenAI, OpenAI
    except ImportError as error:
        raise RuntimeError(
            "Vision generation is optional. Install it with: uv sync --extra vision"
        ) from error

    api_type = os.getenv("MMRAG_API_TYPE", "openai").lower()
    api_key = _required_env("MMRAG_API_KEY")
    model = _required_env("MMRAG_VISION_MODEL")
    if api_type == "azure":
        client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=_required_env("MMRAG_AZURE_ENDPOINT"),
            api_version=_required_env("MMRAG_AZURE_API_VERSION"),
        )
    elif api_type == "openai":
        kwargs: dict[str, str] = {"api_key": api_key}
        if base_url := os.getenv("MMRAG_BASE_URL"):
            kwargs["base_url"] = base_url
        client = OpenAI(**kwargs)
    else:
        raise RuntimeError("MMRAG_API_TYPE must be 'openai' or 'azure'")

    content: list[dict[str, object]] = [
        {
            "type": "text",
            "text": (
                "Answer the question only from the supplied PDF pages. Cite every claim "
                "as [page N]. If the answer is absent, say so.\n\n"
                f"Question: {query}"
            ),
        }
    ]
    for hit in hits[:3]:
        content.append(
            {
                "type": "text",
                "text": f"PDF evidence page {hit.page.page_number}:",
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _image_data_url(Path(hit.page.image_path))},
            }
        )

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        temperature=0,
    )
    answer = response.choices[0].message.content
    return answer or "The vision model returned an empty answer."


def _image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Set {name} in .env before using --generator vision.")
    return value


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()
