"""Readable local retrieval strategies used by the learning lab."""

from __future__ import annotations

import hashlib
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .pipeline_data_models import PageRecord, SearchHit


TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Normalize text into the simple tokens shared by all local strategies."""

    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]


class LocalRetriever:
    """Compare three explainable retrieval modes over the same PDF pages.

    Modes:
      * `single`: BM25 directly produces the final ranking.
      * `multi`: BM25 candidates are passed through a transparent reranker.
      * `late-demo`: deterministic token vectors demonstrate MaxSim mechanics.
    """

    def __init__(self, pages: list[PageRecord]) -> None:
        if not pages:
            raise ValueError("At least one page is required")
        self.pages = pages
        self.page_tokens = [
            tokenize(page.text) or ["__empty_page__"] for page in pages
        ]
        self.bm25 = BM25Okapi(self.page_tokens)

    def search(
        self,
        query: str,
        mode: str = "single",
        top_k: int = 3,
        candidate_k: int = 10,
    ) -> list[SearchHit]:
        """Route a query to the selected local retrieval strategy."""

        if not query.strip():
            raise ValueError("Query cannot be empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if mode == "single":
            return self._single_stage(query, top_k)
        if mode == "multi":
            return self._multi_stage(query, top_k, candidate_k)
        if mode == "late-demo":
            return self._late_interaction_demo(query, top_k)
        raise ValueError(f"Unknown retrieval mode: {mode}")

    def _single_stage(self, query: str, top_k: int) -> list[SearchHit]:
        """Use BM25 as both candidate generator and final ranker."""

        scores = self.bm25.get_scores(tokenize(query))
        ranked = np.argsort(scores)[::-1]
        positive = [index for index in ranked if scores[index] > 0]
        order = (positive or ranked.tolist())[:top_k]
        return [
            SearchHit(self.pages[index], float(scores[index]), "bm25-single-stage")
            for index in order
        ]

    def _multi_stage(self, query: str, top_k: int, candidate_k: int) -> list[SearchHit]:
        """Retrieve broad BM25 candidates, then apply a readable reranking formula."""

        query_tokens = tokenize(query)
        stage_one_scores = self.bm25.get_scores(query_tokens)
        candidate_count = min(max(candidate_k, top_k), len(self.pages))
        candidates = np.argsort(stage_one_scores)[::-1][:candidate_count]
        normalized = _min_max_normalize(stage_one_scores)

        reranked: list[SearchHit] = []
        for index in candidates:
            coverage = _query_coverage(query_tokens, self.page_tokens[index])
            phrase = _bigram_coverage(query_tokens, self.page_tokens[index])

            # The weights are intentionally visible. This is a teaching heuristic,
            # not a trained reranker or a claimed production relevance formula.
            final_score = 0.35 * normalized[index] + 0.55 * coverage + 0.10 * phrase
            reranked.append(
                SearchHit(
                    page=self.pages[index],
                    score=float(final_score),
                    method="bm25-then-coverage-reranker",
                    candidate_score=float(stage_one_scores[index]),
                )
            )
        reranked.sort(key=lambda hit: hit.score, reverse=True)
        positive = [hit for hit in reranked if hit.score > 0]
        return (positive or reranked)[:top_k]

    def _late_interaction_demo(self, query: str, top_k: int) -> list[SearchHit]:
        """Demonstrate MaxSim with text tokens, not ColPali image patches."""

        query_vectors = _token_vectors(tokenize(query))
        hits: list[SearchHit] = []
        for page, tokens in zip(self.pages, self.page_tokens, strict=True):
            document_vectors = _token_vectors(tokens)
            similarities = query_vectors @ document_vectors.T

            # Every query token selects its strongest document-token match.
            max_sim = similarities.max(axis=1).mean()
            hits.append(
                SearchHit(page, float(max_sim), "toy-token-maxsim-not-colpali")
            )
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]


def _min_max_normalize(values: np.ndarray) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    if high == low:
        return np.zeros_like(values, dtype=float)
    return (values - low) / (high - low)


def _query_coverage(query_tokens: list[str], document_tokens: list[str]) -> float:
    query_set = set(query_tokens)
    if not query_set:
        return 0.0
    return len(query_set.intersection(document_tokens)) / len(query_set)


def _bigram_coverage(query_tokens: list[str], document_tokens: list[str]) -> float:
    query_bigrams = set(zip(query_tokens, query_tokens[1:]))
    if not query_bigrams:
        return 0.0
    document_bigrams = set(zip(document_tokens, document_tokens[1:]))
    return len(query_bigrams.intersection(document_bigrams)) / len(query_bigrams)


def _token_vectors(tokens: list[str], dimensions: int = 96) -> np.ndarray:
    """Hash character n-grams into deterministic vectors for the MaxSim lesson."""

    vectors = np.zeros((len(tokens), dimensions), dtype=np.float32)
    for row, token in enumerate(tokens):
        padded = f"^{token}$"
        grams = [padded[index : index + 3] for index in range(max(1, len(padded) - 2))]
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vectors[row, bucket] += sign
        norm = np.linalg.norm(vectors[row])
        if norm:
            vectors[row] /= norm
    return vectors

