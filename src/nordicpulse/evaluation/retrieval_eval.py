"""Retrieval evaluation against the KPI ground truth (no LLM, no cost).

A retrieved chunk counts as *relevant* for a ground-truth row if it covers the labelled
source page AND contains the labelled number. This needs no manual chunk labels: the
ground truth (value + page) is enough, and the same rule works for Docling and PyMuPDF
chunks, so their indexes can be compared fairly.

Compared configurations (the ablation):
* source: ``docling`` chunks vs the ``pymupdf_baseline`` (fixed windows, no table handling)
* method: ``hybrid`` (RRF) vs ``dense`` vs ``bm25``
* plus, for Docling, the extractor's multi-query context (``extractor_context``): the
  passages actually sent to the LLM.

Query per KPI: its first query in config/kpis.yaml (report wording), else label +
description. Metrics: Hit@1/3/5/10 and MRR@10.
"""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd

from nordicpulse.config import INDEXES_DIR
from nordicpulse.evaluation.ground_truth import GroundTruth
from nordicpulse.evaluation.metrics import hit_rate_at_k, mean_reciprocal_rank
from nordicpulse.extraction.extractor import (MAX_CONTEXT_CHUNKS, build_query,
                                              retrieve_context, retriever_search, value_in_text)
from nordicpulse.ingestion.chunking import SOURCES
from nordicpulse.normalization.normalize import load_kpi_defs
from nordicpulse.retrieval.hybrid import METHODS

K_MAX = 10
KS = (1, 3, 5, 10)


def is_relevant(chunk: Any, gt: GroundTruth) -> bool:
    if gt.source_page is None or chunk.page_start is None:
        return False
    end = chunk.page_end if chunk.page_end is not None else chunk.page_start
    return chunk.page_start <= gt.source_page <= end and value_in_text(gt.value, chunk.text)


def query_for(kpi: str) -> str:
    kd = load_kpi_defs()[kpi]
    return kd.queries[0] if kd.queries else build_query(kd)


def evaluate_retrieval(gt_rows: Sequence[GroundTruth], sources: Sequence[str] = SOURCES,
                       encoder: Any = None, indexes_root: Any = None,
                       chunks_root: Any = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary per source x method, one row per question x configuration)."""
    from nordicpulse.retrieval.dense import Embedder
    from nordicpulse.retrieval.hybrid import Retriever

    rows = [g for g in gt_rows if g.source_page is not None]
    root = indexes_root or INDEXES_DIR
    available = [s for s in sources if (root / s / "meta.json").exists()]
    if not rows or not available:
        return pd.DataFrame(), pd.DataFrame()
    encoder = encoder or Embedder()
    defs = load_kpi_defs()
    details: list[dict[str, Any]] = []
    for source in available:
        retriever = Retriever.load(source, encoder=encoder, indexes_root=indexes_root,
                                   chunks_root=chunks_root)
        configs: list[tuple[str, Any]] = [(m, None) for m in METHODS]
        if source == "docling":
            configs.append(("extractor_context", retriever_search(retriever)))
        for method, search_fn in configs:
            for gt in rows:
                if search_fn is not None:
                    chunks = retrieve_context(search_fn, defs[gt.kpi],
                                              _info(gt))[:MAX_CONTEXT_CHUNKS]
                    query = " | ".join(defs[gt.kpi].queries) or build_query(defs[gt.kpi])
                else:
                    query = query_for(gt.kpi)
                    chunks = [h.chunk for h in retriever.search(
                        query, k=K_MAX, method=method, company_id=gt.company_id,
                        year=gt.year)]
                ids = [c.chunk_id for c in chunks]
                relevant = {c.chunk_id for c in chunks if is_relevant(c, gt)}
                first = next((i for i, c in enumerate(ids, 1) if c in relevant), None)
                details.append({
                    "source": source, "method": method, "company": gt.company_id,
                    "year": gt.year, "kpi": gt.kpi, "query": query, "gt_page": gt.source_page,
                    "first_relevant_rank": first, "n_retrieved": len(ids),
                    "top1_page": chunks[0].page_start if chunks else None,
                    "top1_section": chunks[0].section_path if chunks else None,
                    "_ids": ids, "_relevant": relevant})
    det = pd.DataFrame(details)
    summary = []
    for (source, method), g in det.groupby(["source", "method"], sort=False):
        ret, rel = list(g["_ids"]), list(g["_relevant"])
        row = {"source": source, "method": method, "n": len(g)}
        for k in KS:
            row[f"hit@{k}"] = hit_rate_at_k(ret, rel, k)
        row["mrr@10"] = mean_reciprocal_rank(ret, rel, K_MAX)
        if method == "extractor_context":  # unordered context: only "is it in there?"
            row.update({f"hit@{k}": float("nan") for k in KS[:-1]})
            row["hit@10"] = hit_rate_at_k(ret, rel, MAX_CONTEXT_CHUNKS)
            row["mrr@10"] = float("nan")
        summary.append(row)
    return pd.DataFrame(summary), det.drop(columns=["_ids", "_relevant"])


def _info(gt: GroundTruth):
    from nordicpulse.ingestion.chunking import report_infos

    return report_infos()[gt.report_id]
