"""Data models produced by the ingestion stage (parsing -> chunking).

The Chunk model lives here rather than in nordicpulse.extraction.schemas because it is
an ingestion artifact: chunking produces it and retrieval/extraction consume it.
Keeping it here makes dependencies flow one way (ingestion -> retrieval -> extraction).
extraction.schemas stays reserved for the KPI data contract that the LLM must fill.
"""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

# "row": one table row as a short labelled statement ("Revenue: 2025: 73,244; 2024: 71,034"),
# indexed in addition to the whole table so a single figure is easy to find.
ChunkType = Literal["text", "table", "row"]
ChunkSource = Literal["docling", "pymupdf_baseline"]


class Chunk(BaseModel):
    """One retrievable piece of an annual report, with provenance metadata.

    ``text`` already starts with the context header
    ("{Company} · Annual Report {year} · {section path}"), so it can be embedded or
    indexed as is. ``n_tokens`` counts the whole ``text`` with the embedding model's
    tokenizer (without special tokens such as [CLS]/[SEP]).
    """

    chunk_id: str = Field(description="Unique id: '{source}:{report_id}:{index:05d}'")
    company_id: str = Field(description="Company id from companies.yaml, e.g. 'vestas'")
    company: str = Field(description="Display name, e.g. 'Vestas'")
    year: int = Field(description="Fiscal year of the annual report")
    page_start: int | None = Field(description="First 1-based PDF page; None only if unknown")
    page_end: int | None = Field(description="Last 1-based PDF page; None only if unknown")
    chunk_type: ChunkType
    section_path: str = Field(description="Section headings joined by ' > ' ('' if none)")
    text: str
    n_tokens: int = Field(ge=0)
    source: ChunkSource

    @model_validator(mode="after")
    def _check_pages(self) -> "Chunk":
        """Pages must be both set or both unknown, and in order."""
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("page_start and page_end must be both set or both None")
        if self.page_start is not None and self.page_end < self.page_start:  # type: ignore[operator]
            raise ValueError(f"page_end {self.page_end} < page_start {self.page_start}")
        return self
