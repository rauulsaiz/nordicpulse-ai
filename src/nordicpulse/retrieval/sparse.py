"""Sparse retrieval: BM25 (Okapi) over the chunk texts.

BM25 rewards chunks that contain the exact query words, weighting rare words (e.g.
"scope", "ebitda") more than common ones. It complements the dense search, which matches
meaning but can miss exact terms and abbreviations.

The index is rebuilt in memory from the chunks when the retriever loads (a few seconds
for ~10k chunks), so nothing is persisted for it.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

# Unicode word characters, so "Ørsted" -> "ørsted". Numbers are kept ("2025", "co2").
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

# Small English stop-word list: frequent words that carry no meaning for KPI questions.
STOPWORDS = frozenset("""
a an and are as at be by did do does for from had has have how in is it its of on or
that the their this to was were what when which who will with
""".split())


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens without stop words."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    """BM25Okapi over a list of texts. Row i is text i."""

    def __init__(self, texts: Sequence[str]) -> None:
        from rank_bm25 import BM25Okapi

        self.n = len(texts)
        # BM25Okapi cannot handle an empty corpus; keep a placeholder so search returns [].
        self.bm25 = BM25Okapi([tokenize(t) or ["_"] for t in texts]) if texts else None

    def __len__(self) -> int:
        return self.n

    def search(self, query: str, k: int,
               allowed: Sequence[int] | None = None) -> list[tuple[int, float]]:
        """Top-k (row, score) pairs with a positive score, optionally within ``allowed``."""
        terms = tokenize(query)
        if self.bm25 is None or k <= 0 or not terms:
            return []
        scores = np.asarray(self.bm25.get_scores(terms), dtype=np.float64)
        rows = np.arange(self.n) if allowed is None else np.asarray(allowed, dtype=np.int64)
        if rows.size == 0:
            return []
        sub = scores[rows]
        order = np.argsort(-sub, kind="stable")[:k]
        return [(int(rows[i]), float(sub[i])) for i in order if sub[i] > 0]
