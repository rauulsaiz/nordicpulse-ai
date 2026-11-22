"""Tests for the NordicPulse MCP server, going through the MCP tool layer
(list_tools / call_tool) the way a client would. The retriever is replaced by a fake,
so no index or embedding model is needed."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError

import nordicpulse.mcp_server.server as srv

EXPECTED_TOOLS = {"list_reports", "list_kpis", "search_filings", "read_pages",
                  "normalize_kpi_value", "convert_currency", "list_ratios",
                  "calculate_financial_ratio", "compare_values"}


def call(name: str, args: dict[str, Any]) -> Any:
    """Call a tool through the MCP server and return its structured (JSON) result."""
    result = asyncio.run(srv.server.call_tool(name, args))
    if getattr(result, "is_error", False):
        raise RuntimeError(result.content[0].text)
    if result.structured_content is not None:
        sc = result.structured_content
        return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


def test_tools_are_registered_with_descriptions() -> None:
    tools = asyncio.run(srv.server.list_tools())
    assert {t.name for t in tools} == EXPECTED_TOOLS
    for t in tools:
        assert t.description and t.input_schema["type"] == "object"


@pytest.mark.parametrize("name", ["Ørsted", "orsted", "ORSTED", "Novo Nordisk", "novo_nordisk"])
def test_resolve_company(name: str) -> None:
    assert srv.resolve_company(name) in {"orsted", "novo_nordisk"}


def test_resolve_unknown_company() -> None:
    with pytest.raises(ValueError, match="unknown company"):
        srv.resolve_company("Maersk")


def test_list_reports_and_kpis() -> None:
    reports = call("list_reports", {})
    assert {(r["company_id"], r["year"]) for r in reports} >= {("orsted", 2025), ("vestas", 2024)}
    assert any(k["name"] == "revenue" for k in call("list_kpis", {}))


def test_search_filings_passes_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeRetriever:
        def search(self, query, **kw):
            seen.update(kw, query=query)
            chunk = SimpleNamespace(chunk_id="docling:orsted_2025:00007", company="Ørsted",
                                    year=2025, page_start=50, page_end=51, chunk_type="table",
                                    section_path="ESG", text="Scope 1 ...")
            return [SimpleNamespace(rank=1, score=0.03, chunk=chunk)]

    monkeypatch.setattr(srv, "_retriever", FakeRetriever())
    hits = call("search_filings", {"query": "scope 1", "company": "Ørsted", "year": 2025,
                                   "chunk_type": "table", "k": 99})
    assert seen["company_id"] == "orsted" and seen["year"] == 2025
    assert seen["chunk_type"] == "table" and seen["k"] == srv.MAX_K
    assert hits[0]["page_start"] == 50 and hits[0]["chunk_id"].endswith("00007")


def test_read_pages(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "vestas_2024.jsonl").write_text(
        "\n".join(json.dumps({"page": p, "text": f"page {p}"}) for p in range(1, 6)),
        encoding="utf-8")
    monkeypatch.setattr(srv, "PYMUPDF_DIR", tmp_path)
    pages = call("read_pages", {"company": "Vestas", "year": 2024, "page_start": 2,
                                "page_end": 4})
    assert [p["page"] for p in pages] == [2, 3, 4]
    # Expected errors reach the model as ToolError with a helpful message.
    with pytest.raises(ToolError, match="at most 3 pages"):
        call("read_pages", {"company": "Vestas", "year": 2024, "page_start": 1,
                            "page_end": 5})
    with pytest.raises(ToolError, match="available years"):
        call("read_pages", {"company": "Vestas", "year": 1999, "page_start": 1})


def test_ratio_tool() -> None:
    out = call("calculate_financial_ratio", {"ratio": "ebit_margin",
                                             "values": {"ebit": 30, "revenue": 120}})
    assert out["value"] == pytest.approx(25)
    assert {r["name"] for r in call("list_ratios", {})} >= {"ebit_margin", "carbon_intensity"}
    with pytest.raises(ToolError, match="denominator revenue is zero"):
        call("calculate_financial_ratio", {"ratio": "ebit_margin",
                                           "values": {"ebit": 30, "revenue": 0}})


def test_compare_tool() -> None:
    out = call("compare_values", {"values": {"Vestas": 150.0, "Ørsted": 100.0},
                                  "base": "Ørsted", "unit": "million EUR"})
    rows = {r["label"]: r for r in out["comparisons"]}
    assert rows["Vestas"]["percent_difference"] == pytest.approx(50)
    assert rows["Vestas"]["rank"] == 1 and out["unit"] == "million EUR"
    with pytest.raises(ToolError, match="at least two"):
        call("compare_values", {"values": {"Vestas": 1.0}})


def test_normalize_tool_without_fx() -> None:
    out = call("normalize_kpi_value", {"kpi": "scope1_emissions", "value": 1.5,
                                       "unit": "ktCO2e", "year": 2024})
    assert out["value"] == pytest.approx(1500) and out["unit"] == "tCO2e"
