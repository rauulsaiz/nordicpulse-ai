"""Build the retrieval indexes from the chunk files.

For each chunk source (``docling`` and the ``pymupdf_baseline`` ablation) it reads
``data/processed/chunks/{source}/*.jsonl``, embeds every chunk and writes:

* ``indexes/{source}/dense.faiss``  FAISS flat inner-product index (row i = chunk i)
* ``indexes/{source}/chunk_ids.json``  chunk_id of each row
* ``indexes/{source}/meta.json``  model, dimension, counts and a fingerprint of the chunks

The BM25 index needs no file: it is rebuilt from the chunks at load time.
If the chunks change (re-chunking), the fingerprint no longer matches and loading the
retriever fails with a message to rebuild.

Run with:
    python -m nordicpulse.retrieval.index [--source docling|pymupdf_baseline|all]
                                          [--batch-size 32] [--device cpu|cuda]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from nordicpulse.config import INDEXES_DIR
from nordicpulse.ingestion.chunking import CHUNKS_DIR, SOURCES, read_chunks, report_infos
from nordicpulse.ingestion.models import Chunk, ChunkSource
from nordicpulse.retrieval.dense import DenseIndex, Embedder, Encoder

log = logging.getLogger("nordicpulse.retrieval")

DENSE_FILE = "dense.faiss"
IDS_FILE = "chunk_ids.json"
META_FILE = "meta.json"


class StaleIndexError(RuntimeError):
    """The saved index does not match the current chunk files."""


def index_dir(source: ChunkSource, root: Path | None = None) -> Path:
    return (root or INDEXES_DIR) / source


def load_source_chunks(source: ChunkSource, chunks_root: Path | None = None) -> list[Chunk]:
    """All chunks of one source, reports in companies.yaml order (missing files skipped)."""
    folder = (chunks_root or CHUNKS_DIR) / source
    chunks: list[Chunk] = []
    for rid in report_infos():
        path = folder / f"{rid}.jsonl"
        if path.exists():
            chunks.extend(read_chunks(path))
        else:
            log.warning("[%s] no chunks for %s (%s)", source, rid, path)
    if not chunks:
        raise FileNotFoundError(f"No chunk files in {folder}. Run "
                                f"'python -m nordicpulse.ingestion.chunking' first.")
    return chunks


def fingerprint(chunks: Sequence[Chunk]) -> str:
    """SHA-256 over chunk ids and texts: changes whenever the chunks change."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.chunk_id.encode("utf-8"))
        h.update(b"\0")
        h.update(c.text.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def build_index(chunks: Sequence[Chunk], out_dir: Path, encoder: Encoder,
                source: str = "") -> DenseIndex:
    """Embed the chunks and write dense.faiss, chunk_ids.json and meta.json to out_dir."""
    t0 = time.perf_counter()
    if isinstance(encoder, Embedder):
        emb = encoder.encode_passages([c.text for c in chunks], show_progress=True)
    else:
        emb = encoder.encode_passages([c.text for c in chunks])
    dense = DenseIndex.from_embeddings(emb)
    seconds = time.perf_counter() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    dense.save(out_dir / DENSE_FILE)
    _write_json(out_dir / IDS_FILE, [c.chunk_id for c in chunks])
    meta: dict[str, Any] = {
        "source": source,
        "embedding_model": encoder.model_name,
        "dim": dense.dim,
        "n_chunks": len(chunks),
        "n_reports": len({(c.company_id, c.year) for c in chunks}),
        "chunks_sha256": fingerprint(chunks),
        "embedding_seconds": round(seconds, 1),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json(out_dir / META_FILE, meta)
    return dense


def load_index(chunks: Sequence[Chunk], in_dir: Path) -> tuple[DenseIndex, dict[str, Any]]:
    """Load the dense index and check it was built from exactly these chunks."""
    if not (in_dir / DENSE_FILE).exists():
        raise FileNotFoundError(f"No index in {in_dir}. Build it with "
                                f"'python -m nordicpulse.retrieval.index'.")
    meta = json.loads((in_dir / META_FILE).read_text(encoding="utf-8"))
    ids = json.loads((in_dir / IDS_FILE).read_text(encoding="utf-8"))
    if ids != [c.chunk_id for c in chunks] or meta["chunks_sha256"] != fingerprint(chunks):
        raise StaleIndexError(f"The index in {in_dir} was built from different chunks "
                              f"(re-chunked since?). Rebuild it with "
                              f"'python -m nordicpulse.retrieval.index'.")
    dense = DenseIndex.load(in_dir / DENSE_FILE)
    if len(dense) != len(chunks):
        raise StaleIndexError(f"{in_dir / DENSE_FILE} has {len(dense)} rows, "
                              f"expected {len(chunks)}.")
    return dense, meta


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", choices=[*SOURCES, "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: auto)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")

    sources = list(SOURCES) if args.source == "all" else [args.source]
    embedder = Embedder(batch_size=args.batch_size, device=args.device)
    log.info("embedding model %s on %s", embedder.model_name, embedder.model.device)
    for source in sources:
        try:
            chunks = load_source_chunks(source)
        except FileNotFoundError as exc:
            log.error("%s", exc)
            sys.exit(1)
        log.info("[%s] embedding %d chunks ...", source, len(chunks))
        build_index(chunks, index_dir(source), embedder, source=source)
        meta = json.loads((index_dir(source) / META_FILE).read_text(encoding="utf-8"))
        log.info("[%s] index written to %s (%d x %d, %.0f s)", source, index_dir(source),
                 meta["n_chunks"], meta["dim"], meta["embedding_seconds"])


if __name__ == "__main__":
    main()
