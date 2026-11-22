"""Hybrid retrieval: dense + BM25 rankings fused with Reciprocal Rank Fusion (RRF).

RRF scores every chunk as  sum over rankings of 1 / (k + rank),  rank starting at 1 and
k = 60 (Cormack et al., 2009). It uses only positions, so the very different score
scales of cosine similarity and BM25 never have to be compared.

``Retriever`` is the single entry point used by the rest of the project (extraction,
MCP server, evaluation):

    retriever = Retriever.load("docling")
    results = retriever.search("Scope 1 emissions", company_id="orsted", year=2025, k=5)

``method`` selects "hybrid" (default), "dense" or "bm25", so the evaluation can compare
them (ablation). Filters (company, year, chunk type) are applied before ranking.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

from nordicpulse.ingestion.models import Chunk, ChunkSource, ChunkType
from nordicpulse.retrieval.dense import DenseIndex, Embedder, Encoder
from nordicpulse.retrieval.index import index_dir, load_index, load_source_chunks
from nordicpulse.retrieval.sparse import BM25Index

Method = Literal["hybrid", "dense", "bm25"]
METHODS: tuple[Method, ...] = ("hybrid", "dense", "bm25")
RRF_K = 60
# How many results of each method enter the fusion. Larger than the final k, so a chunk
# ranked moderately by both methods can still win.
DEFAULT_CANDIDATES = 50


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]],
                           k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked lists of ids into one list of (id, rrf_score), best first.

    Ties keep the order in which ids were first seen (earlier lists first).
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])  # sorted() is stable


@dataclass(frozen=True)
class SearchResult:
    """One retrieved chunk. ``score`` is the RRF score (hybrid), the cosine similarity
    (dense) or the BM25 score; dense_rank / bm25_rank show where each method put it."""

    chunk: Chunk
    rank: int
    score: float
    method: Method
    dense_rank: int | None = None
    bm25_rank: int | None = None


class Retriever:
    """Dense, BM25 and hybrid search over the chunks of one source."""

    def __init__(self, chunks: Sequence[Chunk], dense: DenseIndex, encoder: Encoder,
                 source: str = "") -> None:
        if len(dense) != len(chunks):
            raise ValueError(f"dense index has {len(dense)} rows for {len(chunks)} chunks")
        self.chunks = list(chunks)
        self.dense = dense
        self.encoder = encoder
        self.bm25 = BM25Index([c.text for c in self.chunks])
        self.source = source

    @classmethod
    def load(cls, source: ChunkSource = "docling", encoder: Encoder | None = None,
             indexes_root: Path | None = None, chunks_root: Path | None = None) -> "Retriever":
        """Load the chunks and the saved dense index of a source (see retrieval.index)."""
        chunks = load_source_chunks(source, chunks_root)
        dense, meta = load_index(chunks, index_dir(source, indexes_root))
        encoder = encoder or Embedder(meta["embedding_model"])
        if encoder.model_name != meta["embedding_model"]:
            raise ValueError(f"index built with {meta['embedding_model']}, "
                             f"query encoder is {encoder.model_name}")
        return cls(chunks, dense, encoder, source=source)

    # ------------------------------------------------------------------ filtering

    def companies(self) -> list[str]:
        return sorted({c.company_id for c in self.chunks})

    def years(self) -> list[int]:
        return sorted({c.year for c in self.chunks})

    def allowed_rows(self, company_id: str | None = None, year: int | None = None,
                     chunk_type: ChunkType | None = None) -> list[int] | None:
        """Rows matching the filters, or None when there is no filter."""
        if company_id is None and year is None and chunk_type is None:
            return None
        return [i for i, c in enumerate(self.chunks)
                if (company_id is None or c.company_id == company_id)
                and (year is None or c.year == year)
                and (chunk_type is None or c.chunk_type == chunk_type)]

    # ------------------------------------------------------------------ search

    def search(self, query: str, k: int = 10, method: Method = "hybrid",
               company_id: str | None = None, year: int | None = None,
               chunk_type: ChunkType | None = None,
               candidates: int = DEFAULT_CANDIDATES) -> list[SearchResult]:
        """Top-k chunks for the query, restricted by the optional filters."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if not query.strip() or k <= 0:
            return []
        allowed = self.allowed_rows(company_id, year, chunk_type)
        n_cand = max(k, candidates)

        dense_hits = (self.dense.search(self.encoder.encode_query(query), n_cand, allowed)
                      if method in ("hybrid", "dense") else [])
        bm25_hits = (self.bm25.search(query, n_cand, allowed)
                     if method in ("hybrid", "bm25") else [])
        dense_rank = {row: r for r, (row, _) in enumerate(dense_hits, start=1)}
        bm25_rank = {row: r for r, (row, _) in enumerate(bm25_hits, start=1)}

        if method == "dense":
            scored = dense_hits
        elif method == "bm25":
            scored = bm25_hits
        else:
            fused = reciprocal_rank_fusion([[str(r) for r, _ in dense_hits],
                                            [str(r) for r, _ in bm25_hits]])
            scored = [(int(row), score) for row, score in fused]

        return [SearchResult(chunk=self.chunks[row], rank=rank, score=score, method=method,
                             dense_rank=dense_rank.get(row), bm25_rank=bm25_rank.get(row))
                for rank, (row, score) in enumerate(scored[:k], start=1)]
