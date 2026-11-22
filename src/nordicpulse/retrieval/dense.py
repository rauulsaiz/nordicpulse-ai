"""Dense retrieval: sentence embeddings in a FAISS inner-product index.

Chunks are embedded with BAAI/bge-small-en-v1.5 (the model whose tokenizer sized the
chunks, so a chunk is never truncated by the encoder). Vectors are L2-normalised, so the
inner product of the flat FAISS index is the cosine similarity.

Queries get the BGE retrieval instruction prepended, as recommended for short
query -> passage search; passages are embedded without it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Sequence

import numpy as np

from nordicpulse.ingestion.chunking import EMBEDDING_MODEL

if TYPE_CHECKING:
    import faiss

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Encoder(Protocol):
    """What the retriever needs from an embedding model (lets tests use a fake one)."""

    model_name: str

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_query(self, query: str) -> np.ndarray: ...


class Embedder:
    """sentence-transformers wrapper returning normalised float32 vectors."""

    def __init__(self, model_name: str = EMBEDDING_MODEL, batch_size: int = 32,
                 device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer  # heavy: import lazily

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)

    def encode_passages(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        vecs = self.model.encode(list(texts), batch_size=self.batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=show_progress)
        return np.asarray(vecs, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        vec = self.model.encode([QUERY_INSTRUCTION + query], normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vec, dtype=np.float32)


class DenseIndex:
    """Exact (flat) inner-product FAISS index. Row i of the index is chunk i."""

    def __init__(self, index: "faiss.Index") -> None:
        self.index = index

    @classmethod
    def from_embeddings(cls, embeddings: np.ndarray) -> "DenseIndex":
        import faiss

        emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        return cls(index)

    def __len__(self) -> int:
        return int(self.index.ntotal)

    @property
    def dim(self) -> int:
        return int(self.index.d)

    # faiss.write_index / read_index open the file from C++, which fails on Windows for
    # paths with non-ASCII characters (e.g. "Raúl"). Serialize to bytes and let Python
    # do the file I/O instead.
    def save(self, path: Path) -> None:
        import faiss

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(faiss.serialize_index(self.index).tobytes())
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "DenseIndex":
        import faiss

        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return cls(faiss.deserialize_index(data))

    def search(self, query_vec: np.ndarray, k: int,
               allowed: Sequence[int] | None = None) -> list[tuple[int, float]]:
        """Top-k (row, cosine) pairs, optionally restricted to the ``allowed`` rows."""
        import faiss

        if k <= 0 or len(self) == 0:
            return []
        q = np.ascontiguousarray(query_vec, dtype=np.float32).reshape(1, -1)
        if allowed is None:
            scores, rows = self.index.search(q, min(k, len(self)))
        else:
            if len(allowed) == 0:
                return []
            selector = faiss.IDSelectorBatch(np.asarray(allowed, dtype=np.int64))
            params = faiss.SearchParameters(sel=selector)
            scores, rows = self.index.search(q, min(k, len(allowed)), params=params)
        return [(int(r), float(s)) for r, s in zip(rows[0], scores[0]) if r >= 0]
