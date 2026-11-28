"""Extraction evaluation: extracted KPI values vs the hand-labelled ground truth.

Every *system* is one folder of data/processed/extractions/ (e.g. ``claude-haiku-5-5``
for the RAG pipeline, ``claude-haiku-5-5__fullpdf`` for the long-context baseline).
Values are compared after normalization (canonical unit, EUR), so "18.8 EURbn" and
"18,822 mEUR" match within the tolerance (default 1 %).

Metrics per system:
    coverage           found / ground-truth rows
    accuracy           correct / ground-truth rows (a miss counts as wrong)
    precision          correct / found (how often a returned value is right)
    page_accuracy      correct page / found
    verified_precision correct / passed all automatic checks (how far the checks can be trusted)
    cost_usd           from the recorded token usage and list prices
"""

from __future__ import annotations

import math
from typing import Sequence

import pandas as pd

from nordicpulse.evaluation.ground_truth import GroundTruth
from nordicpulse.evaluation.metrics import numeric_match
from nordicpulse.extraction.extractor import cost_usd


def base_model(system: str) -> str:
    return system.split("__")[0]


def evaluate_extractions(gt_rows: Sequence[GroundTruth], extracted: pd.DataFrame,
                         rel_tol: float = 0.01, target_currency: str = "EUR"
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary per system, one row per system x ground-truth row)."""
    if not gt_rows or extracted.empty:
        return pd.DataFrame(), pd.DataFrame()
    gt_norm = {(g.company_id, g.year, g.kpi): g.normalized(target_currency) for g in gt_rows}
    reports = {s: set(zip(extracted.loc[extracted["model"] == s, "company_id"],
                          extracted.loc[extracted["model"] == s, "year"]))
               for s in extracted["model"].unique()}
    details = []
    for system in sorted(extracted["model"].unique()):
        ex = extracted[extracted["model"] == system].set_index(["company_id", "year", "kpi"])
        for g in gt_rows:
            if (g.company_id, g.year) not in reports[system]:
                continue  # a system is only scored on the reports it was run on
            key = (g.company_id, g.year, g.kpi)
            row = ex.loc[key] if key in ex.index else None
            found = bool(row is not None and row["found"] and pd.notna(row["value"]))
            pred = float(row["value"]) if found else None
            expected = gt_norm[key]
            correct = expected is not None and numeric_match(pred, expected, rel_tol)
            page = row["page"] if row is not None else None
            details.append({
                "system": system, "company": g.company_id, "year": g.year, "kpi": g.kpi,
                "expected": expected, "predicted": pred, "found": found, "correct": correct,
                "verified": bool(row is not None and row["verified"]),
                "gt_page": g.source_page,
                "page": None if page is None or pd.isna(page) else int(page),
                "page_correct": bool(found and page is not None and not pd.isna(page)
                                     and int(page) in g.pages),
                "reported": None if row is None else f"{row['reported_value']} "
                                                      f"{row['reported_unit']}",
                "error": None if row is None else row["error"]})
    det = pd.DataFrame(details)
    summary = [_summarize(system, g, extracted[extracted["model"] == system])
               for system, g in det.groupby("system")]
    # Head-to-head: when systems ran on different reports (e.g. the costly whole-PDF
    # baseline on a subset), also score every system on the reports they share.
    common = set.intersection(*reports.values()) if reports else set()
    if common and any(r != common for r in reports.values()):
        label = ", ".join(f"{c}_{y}" for c, y in sorted(common))
        for system, g in det.groupby("system"):
            g = g[[(c, y) in common for c, y in zip(g["company"], g["year"])]]
            in_common = pd.Series([(c, y) in common for c, y in
                                   zip(extracted["company_id"], extracted["year"])],
                                  index=extracted.index)
            ex = extracted[(extracted["model"] == system) & in_common]
            summary.append(_summarize(f"{system} · same reports ({label})", g, ex))
    return pd.DataFrame(summary), det


def _summarize(system: str, g: pd.DataFrame, ex: pd.DataFrame) -> dict:
    """Metrics of one system over the detail rows ``g`` (its extractions ``ex``)."""
    n, found, correct = len(g), int(g["found"].sum()), int(g["correct"].sum())
    verified = g[g["verified"]]
    tokens_in = int(ex["input_tokens"].fillna(0).sum())
    tokens_out = int(ex["output_tokens"].fillna(0).sum())
    # Prompt size per call: one call per KPI (RAG) or one per report (__fullpdf).
    model = system.split(" · ")[0]
    n_calls = (ex["report_id"].nunique() if model.endswith("__fullpdf")
               else max(1, int((ex["input_tokens"].fillna(0) > 0).sum())))
    cost = cost_usd(base_model(model), tokens_in, tokens_out, tokens_in // max(1, n_calls))
    return {
        "system": system, "n_gt": n, "found": found, "correct": correct,
        "coverage": found / n if n else math.nan, "accuracy": correct / n if n else math.nan,
        "precision": correct / found if found else math.nan,
        "page_accuracy": g["page_correct"].sum() / found if found else math.nan,
        "verified_precision": (verified["correct"].sum() / len(verified)
                               if len(verified) else math.nan),
        "input_tokens": tokens_in, "output_tokens": tokens_out,
        "cost_usd": math.nan if cost is None else cost}
