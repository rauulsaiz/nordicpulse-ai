"""Tests for nordicpulse.extraction with a fake Claude client and a fake search.

No API key, no network and no index are needed: FakeClient.messages.parse returns
canned LLMAnswer objects, and fake_search returns hand-made chunks.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import nordicpulse.extraction.extractor as ex
from nordicpulse.extraction.schemas import KPIReport, LLMAnswer
from nordicpulse.ingestion.chunking import report_infos
from nordicpulse.ingestion.models import Chunk
from nordicpulse.normalization.normalize import load_kpi_defs

TABLE = ("Ørsted · Annual Report 2025 · Income statement\n\n"
         "| DKK million | Note | 2025 | 2024 |\n| --- | --- | --- | --- |\n"
         "| Revenue | 2.2 | 71,038 | 79,255 |\n| EBIT | | (1,234.5) | 2,000 |")
ESG = "Ørsted · Annual Report 2025 · Climate\n\nScope 1 emissions were 1.8 million tCO2e in 2025."


def _chunk(i: int, text: str, chunk_type: str = "text", page: int = 10) -> Chunk:
    return Chunk(chunk_id=f"docling:orsted_2025:{i:05d}", company_id="orsted",
                 company="Ørsted", year=2025, page_start=page, page_end=page,
                 chunk_type=chunk_type, section_path="S", text=text, n_tokens=50,
                 source="docling")


CHUNKS = [_chunk(1, ESG, page=40), _chunk(2, TABLE, "table", page=88)]


def fake_search(query: str, k: int, company_id: str, year: int, chunk_type: str | None):
    assert company_id == "orsted" and year == 2025
    return [c for c in CHUNKS if chunk_type is None or c.chunk_type == chunk_type][:k]


def answer(**kw: Any) -> LLMAnswer:
    base = dict(found=True, value=71038, unit="DKK million", period="FY2025",
                definition_as_reported="Revenue", source_chunk_id="docling:orsted_2025:00002",
                source_quote="| Revenue | 2.2 | 71,038 | 79,255 |", confidence="high",
                notes=None)
    base.update(kw)
    return LLMAnswer(**base)


class FakeClient:
    """Mimics client.messages.parse(...) of the Anthropic SDK."""

    def __init__(self, answers: dict[str, LLMAnswer], stop_reason: str = "end_turn"):
        self.answers, self.stop_reason, self.calls = answers, stop_reason, []
        self.messages = self

    def parse(self, **kw: Any) -> SimpleNamespace:
        self.calls.append(kw)
        assert kw["output_format"] is LLMAnswer and kw["system"] == ex.SYSTEM_PROMPT
        prompt = kw["messages"][0]["content"]
        kpi = next(name for name in self.answers if f"KPI: {name} " in prompt)
        return SimpleNamespace(parsed_output=self.answers[kpi], stop_reason=self.stop_reason,
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=200))


@pytest.fixture
def info():
    return report_infos()["orsted_2025"]


def test_numbers_in() -> None:
    assert ex.numbers_in("| Revenue | 2.2 | 71,038 | (1,234.5) | -3 | 45.5% |") == [
        2.2, 71038, -1234.5, -3, 45.5]
    assert ex.value_in_text(1234.5, "EBIT (1,234.5)")
    assert not ex.value_in_text(1234, "EBIT 1,234.5")


def test_prompt_contains_task_and_excerpts(info) -> None:
    kd = load_kpi_defs()["revenue"]
    chunks = ex.retrieve_context(fake_search, kd, info)
    # KPI-specific table queries come first, then the general query; no duplicates.
    assert [c.chunk_id for c in chunks] == [CHUNKS[1].chunk_id, CHUNKS[0].chunk_id]
    prompt = ex.build_user_prompt(kd, info, chunks)
    assert "Financial year: 2025" in prompt and "KPI: revenue (Revenue)" in prompt
    assert '<excerpt id="docling:orsted_2025:00002" pages="88" type="table">' in prompt


def test_extract_verified_and_normalized(info, tmp_path) -> None:
    client = FakeClient({"revenue": answer()})
    v = ex.extract_one(client, fake_search, load_kpi_defs()["revenue"], info,
                       target_currency="DKK")
    assert v.found and v.checks.passed and v.error is None
    assert (v.source_page_start, v.normalized_value, v.normalized_unit) == (88, 71038,
                                                                            "million DKK")
    assert v.input_tokens == 1000 and client.calls[0]["model"] == ex.DEFAULT_MODEL


def test_extract_with_scale_in_text(info) -> None:
    a = answer(value=1.8, unit="million tCO2e", source_chunk_id="docling:orsted_2025:00001",
               source_quote="Scope 1 emissions were 1.8 million tCO2e in 2025.")
    v = ex.extract_one(FakeClient({"scope1_emissions": a}), fake_search,
                       load_kpi_defs()["scope1_emissions"], info)
    assert v.checks.passed and v.normalized_value == pytest.approx(1.8e6)


@pytest.mark.parametrize("bad, failed_check", [
    (dict(source_chunk_id="docling:orsted_2025:99999"), "chunk_in_context"),
    (dict(source_quote="| Revenue | 2.2 | 71,999 | 79,255 |"), "quote_in_chunk"),
    (dict(value=79255), "value_in_quote"),          # prior-year column, not in this quote
    (dict(unit="bananas"), "unit_parsed"),
])
def test_verification_catches_bad_answers(info, bad, failed_check) -> None:
    a = answer(**bad)
    if failed_check == "value_in_quote":
        a.source_quote = "| Revenue | 2.2 | 71,038 |"
    v = ex.extract_one(FakeClient({"revenue": a}), fake_search,
                       load_kpi_defs()["revenue"], info)
    assert not getattr(v.checks, failed_check) and not v.checks.passed


def test_not_found_and_refusal(info) -> None:
    nf = answer(found=False, value=None, unit=None, source_chunk_id=None, source_quote=None,
                confidence="low", notes="not stated")
    v = ex.extract_one(FakeClient({"revenue": nf}), fake_search,
                       load_kpi_defs()["revenue"], info)
    assert not v.found and v.error is None
    r = ex.extract_one(FakeClient({"revenue": answer()}, stop_reason="refusal"), fake_search,
                       load_kpi_defs()["revenue"], info)
    assert r.error and "refused" in r.error and r.answer is None


def test_run_saves_skips_and_forces(tmp_path: Path) -> None:
    client = FakeClient({"revenue": answer(), "ebit": answer(
        value=-1234.5, definition_as_reported="EBIT",
        source_quote="| EBIT | | (1,234.5) | 2,000 |")})
    kw = dict(report_ids=["orsted_2025"], kpis=["revenue", "ebit"], target_currency="DKK",
              client=client, search=fake_search, out_root=tmp_path)
    stats = ex.run(**kw)
    assert (stats.calls, stats.found, stats.verified) == (2, 2, 2)
    assert stats.cost_usd(ex.DEFAULT_MODEL) == pytest.approx((2000 * 0.10 + 400 * 0.50) / 1e6)
    saved = KPIReport.model_validate_json(
        ex.output_path(ex.DEFAULT_MODEL, "orsted_2025", tmp_path).read_text(encoding="utf-8"))
    assert saved.kpis["ebit"].normalized_value == pytest.approx(-1234.5)

    again = ex.run(**kw)  # already extracted: no API calls, no cost
    assert (again.calls, again.skipped) == (0, 2) and len(client.calls) == 2
    forced = ex.run(**kw, force=True)
    assert forced.calls == 2


def test_run_rejects_unknown_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown KPI"):
        ex.run(["orsted_2025"], ["happiness"], client=object(), search=fake_search,
               out_root=tmp_path)


def test_llm_answer_schema_is_strict_enough() -> None:
    schema = LLMAnswer.model_json_schema()
    assert {"found", "value", "unit", "source_chunk_id", "source_quote",
            "confidence"} <= set(schema["required"])
    assert schema["properties"]["confidence"]["enum"] == ["high", "medium", "low"]
