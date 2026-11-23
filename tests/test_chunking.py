"""Tests for nordicpulse.ingestion.chunking on small synthetic inputs.

The synthetic DoclingDocument mimics a Docling export: a title, nested section headers,
paragraphs, a small table (page 1) and a long table spanning pages 2-3. It is saved to
JSON and loaded back, exactly like the real files produced on the HPC.

The tokenizer of BAAI/bge-small-en-v1.5 is downloaded from the Hugging Face Hub on
first use (a few hundred KB) and cached afterwards.
"""

import json
from pathlib import Path

import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)

from nordicpulse.ingestion.chunking import (
    ReportInfo,
    Tokenizer,
    chunk_docling_document,
    chunk_pymupdf_pages,
    chunk_report,
    context_header,
    read_chunks,
    write_chunks,
)
from nordicpulse.ingestion.models import Chunk

MAX_TOKENS = 128  # small on purpose, so that paragraphs and the long table must split
INFO = ReportInfo("acme_2025", "acme", "Acme Ørsted", 2025)

PARAGRAPHS = [
    "Revenue grew by 12 percent driven by strong demand for offshore wind turbines in "
    "Northern Europe and a favourable price mix across all segments. " * 3,
    "Operating profit before special items improved to EUR 1.2 billion as cost "
    "reductions in the supply chain offset higher raw material prices. " * 3,
    "Scope 1 and 2 emissions decreased by 30 percent compared with the 2019 baseline, "
    "mainly due to the switch to renewable electricity at production sites. " * 3,
    "The Board proposes a dividend of DKK 2.50 per share for the financial year.",
]
SMALL_TABLE = [["Region", "Revenue", "Share"],
               ["Europe", "8,100", "54%"],
               ["Americas", "5,200", "35%"],
               ["Asia Pacific", "1,700", "11%"]]
LONG_HEADER = ["Site", "Country", "Energy MWh", "CO2e tonnes"]
LONG_ROWS = [[f"Factory {i}", f"Country {i % 7}", f"{1000 + 37 * i}", f"{50 + 3 * i}"]
             for i in range(60)]


def _prov(page: int, text: str = "") -> ProvenanceItem:
    return ProvenanceItem(page_no=page, bbox=BoundingBox(l=10, t=20, r=500, b=60),
                          charspan=(0, len(text)))


def _table_data(rows: list[list[str]]) -> TableData:
    cells = [
        TableCell(text=text, start_row_offset_idx=r, end_row_offset_idx=r + 1,
                  start_col_offset_idx=c, end_col_offset_idx=c + 1, column_header=(r == 0))
        for r, row in enumerate(rows) for c, text in enumerate(row)
    ]
    return TableData(num_rows=len(rows), num_cols=len(rows[0]), table_cells=cells)


def build_synthetic_document() -> DoclingDocument:
    """A small report: 3 pages, 2 sections, 4 paragraphs, a small and a long table."""
    doc = DoclingDocument(name="acme_2025")
    for page in (1, 2, 3):
        doc.add_page(page_no=page, size=Size(width=595, height=842))

    doc.add_title("Acme Annual Report 2025", prov=_prov(1))
    doc.add_heading("Financial review", level=1, prov=_prov(1))
    doc.add_text(DocItemLabel.PARAGRAPH, PARAGRAPHS[0], prov=_prov(1, PARAGRAPHS[0]))
    doc.add_heading("Revenue", level=2, prov=_prov(1))
    doc.add_text(DocItemLabel.PARAGRAPH, PARAGRAPHS[1], prov=_prov(1, PARAGRAPHS[1]))
    caption = doc.add_text(DocItemLabel.CAPTION, "Table 1: Revenue by region (EURm)",
                           prov=_prov(1))
    doc.add_table(_table_data(SMALL_TABLE), caption=caption, prov=_prov(1))

    doc.add_heading("Sustainability", level=1, prov=_prov(2))
    doc.add_text(DocItemLabel.PARAGRAPH, PARAGRAPHS[2], prov=_prov(2, PARAGRAPHS[2]))
    long_caption = doc.add_text(DocItemLabel.CAPTION, "Table 2: Energy use per site",
                                prov=_prov(2))
    long_table = doc.add_table(_table_data([LONG_HEADER, *LONG_ROWS]), caption=long_caption,
                               prov=_prov(2))
    long_table.prov.append(_prov(3))  # the table continues on page 3
    doc.add_text(DocItemLabel.PARAGRAPH, PARAGRAPHS[3], prov=_prov(3, PARAGRAPHS[3]))
    return doc


@pytest.fixture(scope="session")
def tok() -> Tokenizer:
    return Tokenizer.from_pretrained()


@pytest.fixture(scope="session")
def docling_chunks(tok: Tokenizer, tmp_path_factory: pytest.TempPathFactory) -> list[Chunk]:
    path = tmp_path_factory.mktemp("docling") / "acme_2025.json"
    path.write_text(json.dumps(build_synthetic_document().export_to_dict()), encoding="utf-8")
    return chunk_report("docling", INFO, tok, MAX_TOKENS, path).chunks


def _table_lines(chunk: Chunk) -> list[str]:
    return [line for line in chunk.text.splitlines() if line.startswith("| ")]


# ----------------------------------------------------------------------- Docling chunker


def test_tables_never_mixed_with_text(docling_chunks: list[Chunk]) -> None:
    text_chunks = [c for c in docling_chunks if c.chunk_type == "text"]
    table_chunks = [c for c in docling_chunks if c.chunk_type == "table"]
    assert text_chunks and table_chunks
    # No table row (or caption) leaks into a text chunk...
    for c in text_chunks:
        assert not _table_lines(c), c.text
        assert "Table 1" not in c.text and "Table 2" not in c.text
        assert "Factory" not in c.text and "Americas" not in c.text
    # ...and no paragraph text leaks into a table chunk.
    for c in table_chunks:
        body = c.text.split("\n\n", 1)[1]
        assert all(line.startswith("| ") or line.startswith("Table ")
                   for line in body.splitlines()), c.text
        for p in PARAGRAPHS:
            assert p.split()[0] + " " + p.split()[1] not in body


def test_small_table_is_one_chunk_with_caption(docling_chunks: list[Chunk]) -> None:
    small = [c for c in docling_chunks if "Table 1" in c.text and c.chunk_type == "table"]
    assert len(small) == 1
    assert small[0].section_path == "Acme Annual Report 2025 > Financial review > Revenue"
    assert "| Region | Revenue | Share |" in small[0].text
    assert "| Asia Pacific | 1,700 | 11% |" in small[0].text


def test_long_table_split_by_rows_repeating_header(docling_chunks: list[Chunk]) -> None:
    parts = [c for c in docling_chunks if "Table 2" in c.text and c.chunk_type == "table"]
    assert len(parts) > 1
    header_row = "| " + " | ".join(LONG_HEADER) + " |"
    seen_rows: list[str] = []
    for i, part in enumerate(parts, 1):
        lines = _table_lines(part)
        assert lines[0] == header_row, part.text
        assert lines[1].startswith("| --- |")
        assert f"(part {i}/{len(parts)})" in part.text
        assert part.section_path == "Acme Annual Report 2025 > Sustainability"
        seen_rows += lines[2:]
    # Every body row appears exactly once, in order.
    assert seen_rows == ["| " + " | ".join(r) + " |" for r in LONG_ROWS]


def test_context_header_and_pages(docling_chunks: list[Chunk]) -> None:
    prefix = context_header(INFO)  # "Acme Ørsted · Annual Report 2025"
    for c in docling_chunks:
        assert c.text.startswith(context_header(INFO, c.section_path) + "\n\n")
        assert c.text.startswith(prefix)
        assert c.page_start is not None and c.page_end is not None
        assert 1 <= c.page_start <= c.page_end <= 3
        assert (c.company_id, c.company, c.year, c.source) == ("acme", "Acme Ørsted", 2025,
                                                              "docling")
    long_parts = [c for c in docling_chunks if "Table 2" in c.text]
    assert all((c.page_start, c.page_end) == (2, 3) for c in long_parts)
    # The dividend paragraph is on page 3. HybridChunker may merge it with the page-2
    # paragraph of the same section (the table between them is chunked separately);
    # the page range must then cover both pages.
    [dividend] = [c for c in docling_chunks if "dividend" in c.text and c.chunk_type == "text"]
    expected_start = 2 if "Scope 1" in dividend.text else 3
    assert (dividend.page_start, dividend.page_end) == (expected_start, 3)


def test_no_chunk_exceeds_max_tokens(docling_chunks: list[Chunk], tok: Tokenizer) -> None:
    for c in docling_chunks:
        assert c.n_tokens == tok.count(c.text)
        assert c.n_tokens <= MAX_TOKENS, c.text


def test_all_paragraph_text_is_kept(docling_chunks: list[Chunk]) -> None:
    joined = " ".join(c.text for c in docling_chunks if c.chunk_type == "text")
    joined = " ".join(joined.split())
    for p in PARAGRAPHS:
        # Every sentence survives (chunks may cut between sentences, never drop them).
        for sentence in {s.strip() for s in p.split(". ") if s.strip()}:
            assert sentence.rstrip(".") in joined


def test_chunk_ids_unique_and_jsonl_roundtrip(docling_chunks: list[Chunk],
                                              tmp_path: Path) -> None:
    assert len({c.chunk_id for c in docling_chunks}) == len(docling_chunks)
    path = tmp_path / "chunks.jsonl"
    write_chunks(docling_chunks, path)
    assert read_chunks(path) == docling_chunks


def test_caption_and_footnote_as_table_children(tok: Tokenizer) -> None:
    """Docling exports often store a table's caption/footnotes as children of the table."""
    doc = DoclingDocument(name="children")
    doc.add_heading("Notes", level=1, prov=_prov(4))
    doc.add_text(DocItemLabel.PARAGRAPH, "Intro paragraph before the table.", prov=_prov(4))
    table = doc.add_table(_table_data(SMALL_TABLE), prov=_prov(4))
    cap = doc.add_text(DocItemLabel.CAPTION, "Note 3 revenue split", parent=table, prov=_prov(4))
    table.captions.append(cap.get_ref())
    foot = doc.add_text(DocItemLabel.FOOTNOTE, "Unaudited figures", parent=table, prov=_prov(4))
    table.footnotes.append(foot.get_ref())
    doc.add_text(DocItemLabel.PARAGRAPH, "Paragraph after the table.", prov=_prov(5))

    chunks = chunk_docling_document(doc, INFO, tok, MAX_TOKENS).chunks
    [table_chunk] = [c for c in chunks if c.chunk_type == "table"]
    body = table_chunk.text.split("\n\n", 1)[1].splitlines()
    assert body[0] == "Note 3 revenue split"
    assert body[-1] == "Unaudited figures"
    for c in chunks:
        if c.chunk_type == "text":
            assert "Note 3" not in c.text and "Unaudited" not in c.text


# ----------------------------------------------------------------------- baseline


def test_pymupdf_baseline(tok: Tokenizer) -> None:
    pages = [{"page": n, "text": f"Page {n} text. " + " ".join(PARAGRAPHS)} for n in (1, 2, 3)]
    chunks = chunk_pymupdf_pages(pages, INFO, tok, MAX_TOKENS).chunks
    assert len(chunks) > 3
    header = context_header(INFO)
    for c in chunks:
        assert c.text.startswith(header + "\n\n")
        assert c.section_path == "" and c.chunk_type == "text"
        assert c.source == "pymupdf_baseline"
        assert c.n_tokens <= MAX_TOKENS
        assert c.page_start is not None and c.page_start <= c.page_end
    assert chunks[0].page_start == 1 and chunks[-1].page_end == 3
    # Consecutive windows overlap: the end of one body reappears at the start of the next.
    body = [c.text.split("\n\n", 1)[1] for c in chunks]
    for a, b in zip(body, body[1:]):
        tail = " ".join(a.split()[-5:])
        assert tail in " ".join(b.split()), (a[-80:], b[:80])


def test_chunk_model_rejects_inverted_pages() -> None:
    with pytest.raises(ValueError):
        Chunk(chunk_id="x", company_id="a", company="A", year=2025, page_start=3, page_end=2,
              chunk_type="text", section_path="", text="t", n_tokens=1, source="docling")


def test_flatten_multilevel_header() -> None:
    from nordicpulse.ingestion.chunking import flatten_header
    head = [["", "Total IO", "Total IO", "Total NAO"],
            ["DKK million", "2024", "2023", "2024"]]
    assert flatten_header(head) == ["DKK million", "Total IO / 2024", "Total IO / 2023",
                                    "Total NAO / 2024"]


def test_spanning_body_row_is_deduplicated() -> None:
    from nordicpulse.ingestion.chunking import _dedupe_spanning_row
    assert _dedupe_spanning_row(["Equity", "Equity", "Equity"]) == ["Equity", "", ""]
    assert _dedupe_spanning_row(["Revenue", "10", "10"]) == ["Revenue", "10", "10"]


@pytest.mark.parametrize("text, expected", [
    ("1 January - 31 December", True), ("1 January – 31 December 2025", True),
    ("At 31 December", True), ("As at 31 December 2025", True),
    ("For the year ended 31 December", True), ("31 Dec. 2025", True),
    ("Income statement", False), ("Outlook 2026", False), ("Revenue 2025", False),
])
def test_is_period_heading(text: str, expected: bool) -> None:
    from nordicpulse.ingestion.chunking import is_period_heading
    assert is_period_heading(text) is expected


def test_period_heading_nested_under_statement_title() -> None:
    from docling_core.types.doc import DocItemLabel, DoclingDocument

    from nordicpulse.ingestion.chunking import iter_tables_with_headings, nest_period_headings

    doc = DoclingDocument(name="t")
    doc.add_heading("Income statement", level=1)
    doc.add_heading("1 January - 31 December", level=1)
    doc.add_text(label=DocItemLabel.TEXT, text="Body")
    fixed, n = nest_period_headings(doc)
    assert n == 1
    levels = [it.level for it, _ in fixed.iterate_items() if hasattr(it, "level")]
    assert levels == [1, 2]
    assert [it.level for it, _ in doc.iterate_items() if hasattr(it, "level")] == [1, 1]


def test_statement_scopes_and_scoped_path() -> None:
    from docling_core.types.doc import DocItemLabel, DoclingDocument, ProvenanceItem
    from docling_core.types.doc.base import BoundingBox

    from nordicpulse.ingestion.chunking import scoped_path, statement_scopes

    doc = DoclingDocument(name="t")
    for page in range(1, 11):
        doc.add_page(page_no=page, size={"width": 100, "height": 100})

    def prov(p):
        return ProvenanceItem(page_no=p, bbox=BoundingBox(l=0, t=0, r=1, b=1), charspan=(0, 1))

    doc.add_heading("Consolidated financial statements", level=1, prov=prov(3))
    doc.add_heading("Income statement", level=1, prov=prov(4))
    doc.add_heading("Parent company financial statements", level=1, prov=prov(7))
    doc.add_heading("Management's statement", level=1, prov=prov(9))
    doc.add_text(label=DocItemLabel.TEXT, text="end", prov=prov(10))
    scopes = statement_scopes(doc)
    assert scopes == [(3, 6, "Consolidated financial statements"),
                      (7, 8, "Parent company financial statements")]
    assert scoped_path("Income statement", 4, scopes) == (
        "Consolidated financial statements > Income statement")
    assert scoped_path("Income statement", 8, scopes) == (
        "Parent company financial statements > Income statement")
    assert scoped_path("Consolidated statement of income", 4, scopes) == (
        "Consolidated statement of income")  # already says it
    assert scoped_path("Outlook", 2, scopes) == "Outlook"  # outside both parts


def test_row_chunks(docling_chunks: list[Chunk]) -> None:
    rows = [c for c in docling_chunks if c.chunk_type == "row"]
    assert rows, "every table row with numbers becomes a row chunk"
    for r in rows:
        body = r.text.split("\n\n", 1)[1]
        assert " — " in body and ":" in body
        assert r.n_tokens <= MAX_TOKENS


def test_row_chunks(docling_chunks: list[Chunk]) -> None:
    rows = [c for c in docling_chunks if c.chunk_type == "row"]
    assert rows, "every table row with numbers becomes a row chunk"
    asia = [r for r in rows if "Asia Pacific" in r.text]
    assert len(asia) == 1 and "Revenue: 1,700" in asia[0].text and "Table 1" in asia[0].text
    for r in rows:
        assert " — " in r.text.split("\n\n", 1)[1] and r.n_tokens <= MAX_TOKENS
