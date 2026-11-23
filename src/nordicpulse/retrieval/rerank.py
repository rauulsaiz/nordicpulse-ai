"""Second-stage reranking and a section prior.

Reranker: a cross-encoder reads the query and a candidate passage *together* and scores
how well the passage answers the query. It is far more accurate than comparing two
separately computed embeddings, but too slow to run on every chunk, so it only reorders
the top candidates of the hybrid search (retrieve-then-rerank).

Section prior: annual reports repeat the same line items in places that are almost never
what a group-KPI question wants (the parent company's statements, joint-venture and
associate notes, non-controlling interests). The prior nudges passages from consolidated
statements and key-figure tables up and those passages down. It is a small, rank-based
bonus: it reorders near-ties, it does not override a clearly better match.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np

RERANKERS = {
    "minilm": "cross-encoder/ms-marco-MiniLM-L6-v2",   # 22M parameters, fast
    "bge": "BAAI/bge-reranker-base",                   # 278M parameters, more accurate
}
DEFAULT_RERANKER = "bge"

_BOOST = re.compile(r"consolidated|key figures|five-year|financial highlights|"
                    r"income statement|balance sheet|statement of financial position", re.I)
_PENALTY = re.compile(r"parent company|joint venture|associates|summarised|"
                      r"non-controlling", re.I)


def section_prior(section_path: str) -> int:
    """+1 for consolidated / key-figure sections, -1 for parent company, JV, associates."""
    if _PENALTY.search(section_path):
        return -1
    return 1 if _BOOST.search(section_path) else 0


def apply_prior(rows: Sequence[int], chunks: Sequence[Any], weight: float = 0.004,
                k: int = 60) -> list[tuple[int, float]]:
    """Re-sort a ranking with a rank-based score 1/(k + rank) + weight * prior.

    With k=60, weight 0.004 is worth roughly 10-15 positions around the middle of a top-30
    list and less at the very top, where rank differences are larger.
    """
    scored = [(row, 1.0 / (k + rank) + weight * section_prior(chunks[row].section_path))
              for rank, row in enumerate(rows, start=1)]
    return sorted(scored, key=lambda rs: -rs[1])


class Reranker:
    """sentence-transformers CrossEncoder, loaded on first use."""

    def __init__(self, name: str = DEFAULT_RERANKER, device: str | None = None,
                 max_length: int = 512) -> None:
        self.name = name
        self.model_name = RERANKERS.get(name, name)
        self.device = device
        self.max_length = max_length
        self._model: Any = None

    def scores(self, query: str, texts: Sequence[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device,
                                       max_length=self.max_length)
        if not texts:
            return np.zeros(0)
        return np.asarray(self._model.predict([(query, t) for t in texts], batch_size=16,
                                              show_progress_bar=False), dtype=np.float64)
