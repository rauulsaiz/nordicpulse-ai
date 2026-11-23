"""Tests for nordicpulse.evaluation (metrics, ground truth, retrieval and extraction
evaluation, long-context baseline) with synthetic data and fake models."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from nordicpulse.evaluation import long_context as lc
from nordicpulse.evaluation.extraction_eval import evaluate_extractions
from nordicpulse.evaluation.ground_truth import GroundTruth, load_ground_truth, write_template
from nordicpulse.evaluation.metrics import (hit_rate_at_k, mean_reciprocal_rank,
                                            numeric_accuracy, numeric_match)
from nordicpulse.evaluation.retrieval_eval import evaluate_retrieval, is_relevant
from nordicpulse.ingestion.chunking import write_chunks
from nordicpulse.ingestion.models import Chunk
from nordicpulse.retrieval.index import build_index
from tests.test_retrieval import FakeEncoder


def test_metrics() -> None:
    ret = [["a", "b", "c"], ["x", "y"], ["p"]]
    rel = [{"b"}, {"z"}, {"p"}]
    assert hit_rate_at_k(ret, rel, 1) == pytest.approx(1 / 3)
    assert hit_rate_at_k(ret, rel, 3) == pytest.approx(2 / 3)
    assert mean_reciprocal_rank(ret, rel) == pytest.approx((0.5 + 0 + 1) / 3)
    assert numeric_match(18800, 18822) and not numeric_match(17295, 18822)
    assert not numeric_match(None, 1.0)
    assert numeric_accuracy([1.0, 2.0, None], [1.0, 3.0, 4.0]) == pytest.approx(1 / 3)


def test_ground_truth_template_and_load(tmp_path: Path) -> None:
    path = tmp_path / "gt.csv"
    _, added = write_template(path)
    assert added == 6 * 14
    text = path.read_text(encoding="utf-8").replace(
        "orsted,2025,scope1_emissions,,,", "orsted,2025,scope1_emissions,\"184,732\",tCO2e,")
    text = text.replace("vestas,2025,revenue,,,,,,,", "vestas,2025,revenue,18822,EURm,,,,8;135")
    path.write_text(text, encoding="utf-8")
    gt = {(g.company_id, g.kpi): g for g in load_ground_truth(path)}
    assert len(gt) == 2 and gt[("orsted", "scope1_emissions")].value == 184732
    assert gt[("vestas", "revenue")].source_page == 8
    assert gt[("vestas", "revenue")].pages == (8, 135)
    assert gt[("vestas", "revenue")].normalized("EUR") == pytest.approx(18822)
    _, again = write_template(path)  # filled rows are kept, nothing new to add
    assert again == 0 and len(load_ground_truth(path)) == 2


def _chunk(i: int, text: str, page: int, ctype: str = "table") -> Chunk:
    return Chunk(chunk_id=f"docling:orsted_2025:{i:05d}", company_id="orsted",
                 company="Ørsted", year=2025, page_start=page, page_end=page,
                 chunk_type=ctype, section_path="S", text=text, n_tokens=20, source="docling")


def test_retrieval_eval_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import nordicpulse.retrieval.hybrid as hybrid

    monkeypatch.setattr(hybrid, "DEFAULT_SEARCH", {"method": "hybrid", "rerank": None,
                                                   "section_prior": True})
    chunks = [
        _chunk(0, "Scope 1 emissions tonnes 35,768 not consolidated", 79),
        _chunk(1, "Scope 1 GHG emissions tonnes CO2e | Direct emissions | 184,732 |", 78),
        _chunk(2, "Revenue was strong", 10, "text"),
    ]
    write_chunks(chunks, tmp_path / "chunks" / "docling" / "orsted_2025.jsonl")
    enc = FakeEncoder()
    build_index(chunks, tmp_path / "indexes" / "docling", enc, source="docling")
    gt = [GroundTruth("orsted", 2025, "scope1_emissions", 184732, "tCO2e", 78)]
    assert is_relevant(chunks[1], gt[0]) and not is_relevant(chunks[0], gt[0])
    configs = {"docling": {"hybrid": {"method": "hybrid"},
                           "bm25 + prior": {"method": "bm25", "section_prior": True}}}
    summary, details = evaluate_retrieval(gt, sources=["docling"], encoder=enc,
                                          indexes_root=tmp_path / "indexes",
                                          chunks_root=tmp_path / "chunks", configs=configs)
    assert set(summary["method"]) == {"hybrid", "bm25 + prior", "extractor context · baseline",
                                      "extractor context · default"}
    s = summary.set_index("method")
    assert s.loc["hybrid", "hit@10"] == 1.0 and 0 < s.loc["hybrid", "mrr@10"] <= 1
    assert s.loc["extractor context · default", "hit@10"] == 1.0
    assert len(details) == 4 and "sec_per_query" in summary


def _extracted(system: str, value: float | None, page: int, verified: bool) -> dict:
    return {"model": system, "report_id": "vestas_2025", "company_id": "vestas",
            "year": 2025, "kpi": "revenue",
            "found": value is not None, "verified": verified, "value": value, "page": page,
            "reported_value": value, "reported_unit": "EURm", "error": None,
            "input_tokens": 10_000, "output_tokens": 1_000}


def test_extraction_eval() -> None:
    gt = [GroundTruth("vestas", 2025, "revenue", 18822, "EURm", 8),
          GroundTruth("vestas", 2025, "ebit", 1015, "EURm", 8)]
    df = pd.DataFrame([_extracted("claude-haiku-5-5", 18822, 8, True),
                       _extracted("claude-haiku-5-5__fullpdf", 3109, 179, True)])
    summary, details = evaluate_extractions(gt, df)
    s = summary.set_index("system")
    assert s.loc["claude-haiku-5-5", "accuracy"] == 0.5  # ebit missing counts as wrong
    assert s.loc["claude-haiku-5-5", "precision"] == 1.0
    assert s.loc["claude-haiku-5-5", "page_accuracy"] == 1.0
    assert s.loc["claude-haiku-5-5__fullpdf", "correct"] == 0  # parent-company figure
    assert s.loc["claude-haiku-5-5__fullpdf", "verified_precision"] == 0.0
    assert s.loc["claude-haiku-5-5", "cost_usd"] == pytest.approx(
        (10_000 * 0.10 + 1_000 * 0.50) / 1e6)
    assert len(details) == 4


def test_long_prompt_price_tier() -> None:
    from nordicpulse.extraction.extractor import cost_usd

    assert cost_usd("claude-haiku-5-5", 1_000_000, 0, 50_000) == pytest.approx(0.10)
    assert cost_usd("claude-haiku-5-5", 1_000_000, 0, 400_000) == pytest.approx(0.50)
    assert cost_usd("claude-opus-5-5", 1_000_000, 0, 400_000) == pytest.approx(4.00)
    assert cost_usd("unknown-model", 1, 1) is None


class FakeFullPdfClient:
    def __init__(self, answers):
        self.answers, self.uploads, self.calls = answers, [], []
        self.files = SimpleNamespace(upload=self._upload)
        self.messages = SimpleNamespace(parse=self._parse)

    def _upload(self, file, expires_in_seconds):
        self.uploads.append(file[0])
        assert file[1][:5] == b"%PDF-" and file[2] == "application/pdf"
        return SimpleNamespace(id="file_123")

    def _parse(self, **kw):
        self.calls.append(kw)
        doc = kw["messages"][0]["content"][0]
        assert doc == {"type": "document", "source": {"type": "file", "file_id": "file_123"}}
        assert kw["output_format"] is lc.FullPdfAnswers
        return SimpleNamespace(parsed_output=lc.FullPdfAnswers(kpis=self.answers),
                               stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=400_000, output_tokens=2_000))


def test_long_context_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pymupdf

    raw = tmp_path / "raw"
    raw.mkdir()
    with pymupdf.open() as doc:
        for _ in range(2):
            doc.new_page()
        doc.save(raw / "orsted_2025.pdf")
    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / "orsted_2025.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"page": 1, "text": "Intro"},
        {"page": 2, "text": "Direct GHG emissions (scope 1) 184,732 733,299"}]),
        encoding="utf-8")
    monkeypatch.setattr(lc, "UPLOADS_JSON", tmp_path / "uploads.json")
    answers = [
        lc.PageAnswer(kpi="scope1_emissions", found=True, value=184732, unit="tCO2e",
                      period="FY2025", definition_as_reported="Direct GHG emissions (scope 1)",
                      page=2, source_quote="Direct GHG emissions (scope 1) 184,732",
                      confidence="high", notes=None),
        lc.PageAnswer(kpi="revenue", found=False, value=None, unit=None, period=None,
                      definition_as_reported=None, page=None, source_quote=None,
                      confidence="low", notes="not checked"),
    ]
    client = FakeFullPdfClient(answers)
    kw = dict(report_ids=["orsted_2025"], kpis=["scope1_emissions", "revenue", "ebit"],
              client=client, out_root=tmp_path / "out", raw_dir=raw, page_root=pages)
    totals = lc.run(**kw)
    assert totals["calls"] == 1 and totals["input_tokens"] == 400_000
    saved = json.loads((tmp_path / "out" / ("claude-haiku-5-5" + lc.SUFFIX)
                        / "orsted_2025.json").read_text(encoding="utf-8"))
    s1 = saved["kpis"]["scope1_emissions"]
    assert s1["normalized_value"] == 184732 and s1["source_page_start"] == 2
    assert all(s1["checks"].values())
    assert saved["kpis"]["ebit"]["error"] == "KPI missing from the answer"
    assert lc.run(**kw)["calls"] == 0  # already done: no second call
    assert len(client.uploads) == 1
