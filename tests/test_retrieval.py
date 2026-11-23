"""Tests for nordicpulse.retrieval with a fake encoder (no model download needed).

The fake encoder embeds texts as normalised bag-of-words vectors over a small fixed
vocabulary, so cosine similarity = word overlap and the expected rankings are obvious.
"""

from pathlib import Path

import numpy as np
import pytest

from nordicpulse.ingestion.models import Chunk
from nordicpulse.retrieval.dense import DenseIndex
from nordicpulse.retrieval.hybrid import Retriever, reciprocal_rank_fusion
from nordicpulse.retrieval.index import StaleIndexError, build_index, load_index
from nordicpulse.retrieval.sparse import BM25Index, tokenize

VOCAB = ["revenue", "sales", "emissions", "scope", "employees", "wind", "turbines",
         "profit", "water", "board"]


class FakeEncoder:
    model_name = "fake-bow"

    def _vec(self, text: str) -> np.ndarray:
        words = tokenize(text)
        v = np.array([words.count(w) for w in VOCAB], dtype=np.float32) + 1e-3
        return v / np.linalg.norm(v)

    def encode_passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, query):
        return self._vec(query)[None, :]


def _chunk(i: int, company_id: str, year: int, text: str, chunk_type: str = "text") -> Chunk:
    return Chunk(chunk_id=f"docling:{company_id}_{year}:{i:05d}", company_id=company_id,
                 company=company_id.title(), year=year, page_start=i + 1, page_end=i + 1,
                 chunk_type=chunk_type, section_path="S", text=text, n_tokens=10,
                 source="docling")


@pytest.fixture
def chunks() -> list[Chunk]:
    return [
        _chunk(0, "orsted", 2025, "Scope 1 emissions fell as coal was phased out."),
        _chunk(1, "orsted", 2025, "Revenue and sales grew in offshore wind.", "table"),
        _chunk(2, "orsted", 2024, "Scope 1 emissions in 2024 rose slightly."),
        _chunk(3, "vestas", 2025, "Vestas delivered more wind turbines; revenue up."),
        _chunk(4, "vestas", 2025, "Number of employees and board diversity."),
        _chunk(5, "novo_nordisk", 2025, "Water consumption at production sites."),
    ]


@pytest.fixture
def retriever(chunks: list[Chunk]) -> Retriever:
    enc = FakeEncoder()
    return Retriever(chunks, DenseIndex.from_embeddings(enc.encode_passages(
        [c.text for c in chunks])), enc)


def test_tokenize_lowercases_and_drops_stopwords() -> None:
    assert tokenize("The Ørsted Scope 1 emissions, of 2025") == [
        "ørsted", "scope", "1", "emissions", "2025"]


def test_rrf_scores_and_order() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]], k=60)
    ids = [i for i, _ in fused]
    assert ids[0] == "b"  # ranked by both lists
    assert dict(fused)["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert dict(fused)["d"] == pytest.approx(1 / 62)
    assert set(ids) == {"a", "b", "c", "d"}


def test_bm25_ranks_exact_terms_and_respects_allowed(chunks: list[Chunk]) -> None:
    bm25 = BM25Index([c.text for c in chunks])
    rows = [r for r, _ in bm25.search("scope emissions", k=3)]
    assert set(rows[:2]) == {0, 2}
    assert [r for r, _ in bm25.search("scope emissions", k=3, allowed=[2, 3])] == [2]
    assert bm25.search("the of", k=3) == []  # only stop words


def test_dense_search_with_filter(chunks: list[Chunk]) -> None:
    enc = FakeEncoder()
    dense = DenseIndex.from_embeddings(enc.encode_passages([c.text for c in chunks]))
    top = dense.search(enc.encode_query("wind turbines"), k=1)
    assert top[0][0] == 3
    hits = dense.search(enc.encode_query("wind turbines"), k=10, allowed=[0, 1])
    assert {r for r, _ in hits} == {0, 1}
    assert dense.search(enc.encode_query("wind"), k=5, allowed=[]) == []


@pytest.mark.parametrize("method", ["hybrid", "dense", "bm25"])
def test_retriever_filters(retriever: Retriever, method: str) -> None:
    res = retriever.search("scope 1 emissions", k=5, method=method,
                           company_id="orsted", year=2025)
    assert res and all(r.chunk.company_id == "orsted" and r.chunk.year == 2025 for r in res)
    assert res[0].chunk.chunk_id.endswith(":00000")
    assert [r.rank for r in res] == list(range(1, len(res) + 1))


def test_retriever_chunk_type_filter_and_ranks(retriever: Retriever) -> None:
    res = retriever.search("revenue", k=5, chunk_type="table")
    assert [r.chunk.chunk_id for r in res] == ["docling:orsted_2025:00001"]
    hyb = retriever.search("revenue sales", k=2)
    assert hyb[0].dense_rank is not None and hyb[0].bm25_rank is not None


def test_retriever_rejects_unknown_method(retriever: Retriever) -> None:
    with pytest.raises(ValueError):
        retriever.search("x", method="magic")  # type: ignore[arg-type]


def test_build_load_and_stale_detection(chunks: list[Chunk], tmp_path: Path) -> None:
    enc = FakeEncoder()
    out = tmp_path / "Raúl Ørsted"  # non-ASCII path: faiss.write_index fails on Windows
    build_index(chunks, out, enc, source="docling")
    dense, meta = load_index(chunks, out)
    tmp_path = out
    assert len(dense) == len(chunks) and meta["embedding_model"] == "fake-bow"
    changed = [chunks[0].model_copy(update={"text": "different"}), *chunks[1:]]
    with pytest.raises(StaleIndexError):
        load_index(changed, tmp_path)
    with pytest.raises(StaleIndexError):
        load_index(chunks[:-1], tmp_path)


def test_section_prior_and_apply_prior() -> None:
    from types import SimpleNamespace

    from nordicpulse.retrieval.rerank import apply_prior, section_prior

    assert section_prior("Consolidated financial statements > Income statement") == 1
    assert section_prior("Financial and operational key figures") == 1
    assert section_prior("Parent company financial statements > Income statement") == -1
    assert section_prior("Consolidated financial statements > Summarised balance sheet") == -1
    assert section_prior("Climate") == 0
    chunks = [SimpleNamespace(section_path=s) for s in
              ["Parent company financial statements", "Climate", "Financial key figures"]]
    order = [row for row, _ in apply_prior([0, 1, 2], chunks)]
    assert order == [2, 1, 0]  # near-ties reordered by the prior


def test_rows_filter_and_rerank(chunks: list[Chunk]) -> None:
    import numpy as np

    rows = [*chunks, Chunk(chunk_id="docling:orsted_2025:00099", company_id="orsted",
                           company="Orsted", year=2025, page_start=1, page_end=1,
                           chunk_type="row", section_path="S",
                           text="Revenue — 2025: 100 | 2024: 90 (DKKm)", n_tokens=10,
                           source="docling")]
    enc = FakeEncoder()
    r = Retriever(rows, DenseIndex.from_embeddings(enc.encode_passages(
        [c.text for c in rows])), enc)
    types = {r.chunks[i].chunk_type for i in r.allowed_rows(chunk_type="table")}
    assert types == {"table", "row"}  # "table" includes single-row chunks
    assert all(r.chunks[i].chunk_type != "row" for i in r.allowed_rows(include_rows=False))

    class FakeReranker:  # prefers chunks mentioning "sales"
        def scores(self, query, texts):
            return np.array([float("sales" in t) for t in texts])

    r._rerankers["fake"] = FakeReranker()
    top = r.search("revenue", k=3, rerank="fake", company_id="orsted")
    assert top[0].chunk.chunk_id == "docling:orsted_2025:00001"  # the one with "sales"
