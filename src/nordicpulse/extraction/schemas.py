"""Pydantic models that form the project's data contract for extracted KPIs.

* ``LLMAnswer``  - what the LLM must return for one KPI (enforced with structured
                   outputs, so the response always parses into this model);
* ``KPIValue``   - the stored result: the LLM answer plus provenance, deterministic
                   verification checks and the normalized value;
* ``KPIReport``  - all KPIs extracted from one annual report.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["high", "medium", "low"]


class LLMAnswer(BaseModel):
    """Structured answer of the extraction LLM for one KPI."""

    found: bool = Field(description="True only if the excerpts state this KPI for the "
                                    "requested company and financial year.")
    value: float | None = Field(description="The number exactly as printed (no unit "
                                            "conversion). Negative if shown in parentheses "
                                            "or with a minus sign. Null if not found.")
    unit: str | None = Field(description="Unit and scale as stated in the report, including "
                                         "currency, e.g. 'DKK million', 'EURm', 'tCO2e', "
                                         "'GWh', '%', 'FTE'. Take the scale from the table "
                                         "header if needed.")
    period: str | None = Field(description="Period the value refers to, e.g. 'FY2025' or "
                                           "'31 December 2025'.")
    definition_as_reported: str | None = Field(description="The line item or metric name as "
                                                           "written in the report.")
    source_chunk_id: str | None = Field(description="chunk_id of the excerpt that contains "
                                                    "the value.")
    source_quote: str | None = Field(description="Short verbatim copy from that excerpt "
                                                 "containing the value (a table row or a "
                                                 "sentence).")
    confidence: Confidence
    notes: str | None = Field(description="Ambiguities, e.g. restated figures, headcount "
                                          "vs FTE, location- vs market-based.")


class Checks(BaseModel):
    """Deterministic verification of an LLM answer against the retrieved excerpts."""

    chunk_in_context: bool = False   # source_chunk_id is one of the excerpts sent
    quote_in_chunk: bool = False     # source_quote occurs (whitespace-insensitive) in it
    value_in_quote: bool = False     # the number appears in the quote
    unit_parsed: bool = False        # the unit could be normalized

    @property
    def passed(self) -> bool:
        return all((self.chunk_in_context, self.quote_in_chunk, self.value_in_quote,
                    self.unit_parsed))


class KPIValue(BaseModel):
    """One extracted KPI with provenance, checks and normalized value."""

    kpi: str
    company_id: str
    year: int
    answer: LLMAnswer | None = None
    source_page_start: int | None = None
    source_page_end: int | None = None
    checks: Checks = Field(default_factory=Checks)
    normalized_value: float | None = None
    normalized_unit: str | None = None
    fx_rate: float | None = None
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None

    @property
    def found(self) -> bool:
        return bool(self.answer and self.answer.found and self.answer.value is not None)


class KPIReport(BaseModel):
    """All KPIs extracted from one company's annual report for one year."""

    report_id: str
    company_id: str
    company: str
    year: int
    model: str
    target_currency: str
    kpis: dict[str, KPIValue]
