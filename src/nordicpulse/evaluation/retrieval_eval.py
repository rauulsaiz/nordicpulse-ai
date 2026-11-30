"""Retrieval evaluation against the KPI ground truth (no LLM, no cost).

A retrieved chunk counts as *relevant* for a ground-truth row if it covers one of the
labelled pages AND contains the labelled number. This needs no manual chunk labels: the
ground truth (value + pages) is enough, and the same rule works for Docling and PyMuPDF
chunks, so their indexes can be compared fairly.

Compared configurations (the ablation), one search query per KPI:
* chunks: ``docling`` (structure-aware, plus one chunk per table row) vs
  ``pymupdf_baseline`` (fixed windows, no table handling); ``no rows`` = Docling without
  the row chunks (the original chunking);
* method: ``hybrid`` (RRF) vs ``dense`` vs ``bm25``;
* ``+ prior``: section prior (consolidated / key figures up, parent company / JV down);
* ``+ rerank minilm|bge``: cross-encoder reranking of the top 30;
* ``extractor context``: the passages actually sent to the LLM (several queries per KPI),
  before (``baseline``) and after the improvements (``default``).

Query per KPI: its first query in config/kpis.yaml (report wording), else label +
description. Metrics: Hit@1/3/5/10 and MRR@10.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import pandas as pd

from nordicpulse.config import INDEXES_DIR
from nordicpulse.evaluation.ground_truth import GroundTruth
from nordicpulse.evaluation.metrics import hit_rate_at_k, mean_reciprocal_rank
from nordicpulse.extraction.extractor import (MAX_CONTEXT_CHUNKS, build_query,
                                              retrieve_context, retriever_search, value_in_text)
from nordicpulse.ingestion.chunking import SOURCES
from nordicpulse.normalization.normalize import load_kpi_defs

K_MAX = 10
KS = (1, 3, 5, 10)

# name -> Retriever.search options
DOCLING_CONFIGS: dict[str, dict[str, Any]] = {
    "hybrid · no rows": {"method": "hybrid", "include_rows": False},
    "dense": {"method": "dense"},
    "bm25": {"method": "bm25"},
    "hybrid": {"method": "hybrid"},
    "hybrid + prior": {"method": "hybrid", "section_prior": True},
    "hybrid + rerank minilm": {"method": "hybrid", "rerank": "minilm"},
    "hybrid + prior + rerank minilm": {"method": "hybrid", "rerank": "minilm",
                                       "section_prior": True},
    "hybrid + rerank bge": {"method": "hybrid", "rerank": "bge"},
    "hybrid + rerank bge + prior": {"method": "hybrid", "rerank": "bge", "section_prior": True},
}
PYMUPDF_CONFIGS: dict[str, dict[str, Any]] = {
    "hybrid": {"method": "hybrid"},
    "dense": {"method": "dense"},
    "bm25": {"method": "bm25"},
    "hybrid + prior + rerank minilm": {"method": "hybrid", "rerank": "minilm",
                                       "section_prior": True},
}
# Extractor context before the improvements (original chunks, plain hybrid search).
EXTRACTOR_BASELINE = {"method": "hybrid", "include_rows": False, "rerank": None,
                      "section_prior": False}


def is_relevant(chunk: Any, gt: GroundTruth) -> bool:
    """Chunk covers one of the labelled pages and contains the labelled number."""
    if not gt.pages or chunk.page_start is None:
        return False
    end = chunk.page_end if chunk.page_end is not None else chunk.page_start
    return (any(chunk.page_start <= p <= end for p in gt.pages)
            and value_in_text(gt.value, chunk.text))


def query_for(kpi: str) -> str:
    kd = load_kpi_defs()[kpi]
    return kd.queries[0] if kd.queries else build_query(kd)


def evaluate_retrieval(gt_rows: Sequence[GroundTruth], sources: Sequence[str] = SOURCES,
                       encoder: Any = None, indexes_root: Any = None,
                       chunks_root: Any = None,
                       configs: dict[str, dict[str, dict[str, Any]]] | None = None
                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary per source x configuration, one row per question x configuration).

    ``configs`` maps source -> {name: search options}; defaults to DOCLING_CONFIGS /
    PYMUPDF_CONFIGS.
    """
    from nordicpulse.retrieval.dense import Embedder
    from nordicpulse.retrieval.hybrid import Retriever

    rows = [g for g in gt_rows if g.pages]
    root = indexes_root or INDEXES_DIR
    available = [s for s in sources if (root / s / "meta.json").exists()]
    if not rows or not available:
        return pd.DataFrame(), pd.DataFrame()
    configs = configs or {"docling": DOCLING_CONFIGS, "pymupdf_baseline": PYMUPDF_CONFIGS}
    encoder = encoder or Embedder()
    defs = load_kpi_defs()
    details: list[dict[str, Any]] = []
    for source in available:
        retriever = Retriever.load(source, encoder=encoder, indexes_root=indexes_root,
                                   chunks_root=chunks_root)
        plan: list[tuple[str, dict[str, Any] | None, Any]] = [
            (name, opts, None) for name, opts in configs.get(source, {}).items()]
        if source == "docling":
            plan += [("extractor context · baseline", None,
                      retriever_search(retriever, **EXTRACTOR_BASELINE)),
                     ("extractor context · default", None, retriever_search(retriever))]
        for name, opts, search_fn in plan:
            for gt in rows:
                t0 = time.perf_counter()
                if search_fn is not None:
                    chunks = retrieve_context(search_fn, defs[gt.kpi],
                                              _info(gt))[:MAX_CONTEXT_CHUNKS]
                    query = " | ".join(defs[gt.kpi].queries) or build_query(defs[gt.kpi])
                else:
                    query = query_for(gt.kpi)
                    chunks = [h.chunk for h in retriever.search(
                        query, k=K_MAX, company_id=gt.company_id, year=gt.year, **opts)]
                seconds = time.perf_counter() - t0
                ids = [c.chunk_id for c in chunks]
                relevant = {c.chunk_id for c in chunks if is_relevant(c, gt)}
                first = next((i for i, c in enumerate(ids, 1) if c in relevant), None)
                details.append({
                    "source": source, "method": name, "company": gt.company_id,
                    "year": gt.year, "kpi": gt.kpi, "query": query,
                    "gt_pages": ";".join(map(str, gt.pages)),
                    "first_relevant_rank": first, "n_retrieved": len(ids),
                    "top1_page": chunks[0].page_start if chunks else None,
                    "top1_type": chunks[0].chunk_type if chunks else None,
                    "top1_section": chunks[0].section_path if chunks else None,
                    "seconds": round(seconds, 3), "_ids": ids, "_relevant": relevant})
    det = pd.DataFrame(details)
    summary = []
    for (source, method), g in det.groupby(["source", "method"], sort=False):
        ret, rel = list(g["_ids"]), list(g["_relevant"])
        row: dict[str, Any] = {"source": source, "method": method, "n": len(g)}
        for k in KS:
            row[f"hit@{k}"] = hit_rate_at_k(ret, rel, k)
        row["mrr@10"] = mean_reciprocal_rank(ret, rel, K_MAX)
        if method.startswith("extractor context"):  # unordered context: "is it in there?"
            row.update({f"hit@{k}": float("nan") for k in KS[:-1]})
            row["hit@10"] = hit_rate_at_k(ret, rel, MAX_CONTEXT_CHUNKS)
            row["mrr@10"] = float("nan")
        row["sec_per_query"] = round(float(g["seconds"].mean()), 3)
        summary.append(row)
    return pd.DataFrame(summary), det.drop(columns=["_ids", "_relevant"])


def _info(gt: GroundTruth):
    from nordicpulse.ingestion.chunking import report_infos

    return report_infos()[gt.report_id]
