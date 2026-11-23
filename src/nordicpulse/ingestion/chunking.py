"""Split parsed annual reports into retrieval chunks.

Two chunkers, both writing ``Chunk`` records (see nordicpulse.ingestion.models):

* ``docling`` (main): reads ``data/processed/docling/{id}.json`` (an exported
  DoclingDocument). Text is chunked with docling-core's HybridChunker using the
  tokenizer of the embedding model (BAAI/bge-small-en-v1.5). Tables are handled
  separately: each table becomes its own chunk(s), never mixed with text, with its
  caption and section path. A table longer than ``max_tokens`` is split by rows and
  each part repeats the header row(s).
* ``pymupdf_baseline`` (ablation): reads ``data/processed/pymupdf/{id}.jsonl``
  (one page per line) and cuts fixed-size token windows with 15 % overlap, with no
  special handling of tables.

Every chunk text starts with a context header:
``"{Company} · Annual Report {year} · {section path}"`` (baseline: company and year only).
Page numbers come from the provenance (``prov``) of the Docling items in each chunk,
or from the page each token belongs to for the baseline.

Run with:
    python -m nordicpulse.ingestion.chunking [--source docling|pymupdf_baseline|all]
                                             [--max-tokens 512] [--ids vestas_2025 ...]

Outputs ``data/processed/chunks/{source}/{id}.jsonl`` and ``.../{source}/stats.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator

from nordicpulse.config import PROCESSED_DIR, load_companies
from nordicpulse.ingestion.models import Chunk, ChunkSource, ChunkType

if TYPE_CHECKING:  # heavy imports only for type hints; loaded lazily at runtime
    from docling_core.types.doc import DoclingDocument, TableItem

log = logging.getLogger("nordicpulse.chunking")

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_MAX_TOKENS = 512
BASELINE_OVERLAP = 0.15
SECTION_SEP = " > "
HEADER_SEP = " · "
# Extra tokens kept free when sizing HybridChunker windows: our header joins headings
# with " > " instead of newlines and adds separators. A final check enforces the limit.
HEADER_MARGIN = 8

DOCLING_DIR: Path = PROCESSED_DIR / "docling"
PYMUPDF_DIR: Path = PROCESSED_DIR / "pymupdf"
CHUNKS_DIR: Path = PROCESSED_DIR / "chunks"
SOURCES: tuple[ChunkSource, ...] = ("docling", "pymupdf_baseline")

STATS_FIELDS = ["id", "n_chunks", "n_table_chunks", "pct_table", "n_row_chunks", "tokens_min",
                "tokens_mean", "tokens_max", "n_split_tables", "n_chunks_without_page"]


# --------------------------------------------------------------------------- reports


@dataclass(frozen=True)
class ReportInfo:
    """Identity of one annual report, taken from companies.yaml."""

    report_id: str
    company_id: str
    company: str
    year: int


def report_infos() -> dict[str, ReportInfo]:
    """Map every report id ``{company_id}_{year}`` to its ReportInfo, in config order."""
    infos: dict[str, ReportInfo] = {}
    for company in load_companies():
        for year in company["reports"]:
            rid = f"{company['id']}_{int(year)}"
            infos[rid] = ReportInfo(rid, company["id"], company["name"], int(year))
    return infos


def context_header(info: ReportInfo, section_path: str = "") -> str:
    """Return "{Company} · Annual Report {year}[ · {section path}]"."""
    parts = [info.company, f"Annual Report {info.year}"]
    if section_path:
        parts.append(section_path)
    return HEADER_SEP.join(parts)


def with_header(header: str, body: str) -> str:
    """Join the context header and the chunk body."""
    return f"{header}\n\n{body}"


# --------------------------------------------------------------------------- tokenizer


class Tokenizer:
    """Wrapper around the embedding model's Hugging Face tokenizer.

    Token counts exclude special tokens ([CLS]/[SEP]), as docling-core's HybridChunker does.
    """

    def __init__(self, hf_tokenizer: Any) -> None:
        self.hf = hf_tokenizer
        # We only count and split tokens here; the model never sees these long
        # sequences, so silence the "longer than the model maximum" warning.
        self.hf.model_max_length = 10**9

    @classmethod
    def from_pretrained(cls, model_name: str = EMBEDDING_MODEL) -> "Tokenizer":
        """Load the tokenizer (downloaded once from the Hugging Face Hub, then cached)."""
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(model_name))

    def count(self, text: str) -> int:
        """Number of tokens in text."""
        return len(self.hf.tokenize(text))

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Character span (start, end) of every token in text."""
        enc = self.hf(text, add_special_tokens=False, return_offsets_mapping=True)
        return [(int(s), int(e)) for s, e in enc["offset_mapping"]]

    def for_docling(self, max_tokens: int) -> Any:
        """The same tokenizer wrapped for docling-core's HybridChunker."""
        from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

        return HuggingFaceTokenizer(tokenizer=self.hf, max_tokens=max_tokens)


def split_text_by_tokens(text: str, budget: int, tok: Tokenizer) -> list[str]:
    """Cut text into consecutive pieces of at most ``budget`` tokens, at token boundaries."""
    offsets = [o for o in tok.offsets(text) if o[1] > o[0]]
    pieces: list[str] = []
    i = 0
    while i < len(offsets):
        end = min(i + budget, len(offsets))
        piece = text[offsets[i][0]:offsets[end - 1][1]]
        # Re-tokenizing a slice that starts mid-word can add a token; shrink if needed.
        while end - i > 1 and tok.count(piece) > budget:
            end -= 1
            piece = text[offsets[i][0]:offsets[end - 1][1]]
        pieces.append(piece)
        i = end
    return pieces


# --------------------------------------------------------------------------- results


@dataclass
class _Draft:
    """A chunk before ids are assigned and the token limit is enforced."""

    chunk_type: ChunkType
    section_path: str
    header: str
    body: str
    page_start: int | None
    page_end: int | None


@dataclass
class ChunkingResult:
    """Chunks of one report plus counters used for the statistics."""

    chunks: list[Chunk] = field(default_factory=list)
    n_split_tables: int = 0     # tables split by rows because they exceeded max_tokens
    n_forced_splits: int = 0    # drafts that still exceeded max_tokens and were hard-split


def _finalize(drafts: Iterable[_Draft], info: ReportInfo, source: ChunkSource,
              tok: Tokenizer, max_tokens: int, result: ChunkingResult) -> ChunkingResult:
    """Enforce max_tokens on every draft, assign ids and build Chunk objects."""
    for d in drafts:
        text = with_header(d.header, d.body)
        n_tokens = tok.count(text)
        if n_tokens <= max_tokens:
            texts = [text]
        else:
            # Safety net, should be rare: split the body at token boundaries.
            result.n_forced_splits += 1
            budget = max_tokens - tok.count(with_header(d.header, ""))
            if budget < 1:
                raise ValueError(f"max_tokens={max_tokens} too small for header {d.header!r}")
            texts = [with_header(d.header, p) for p in split_text_by_tokens(d.body, budget, tok)]
            log.warning("%s: %s chunk of %d tokens hard-split into %d pieces", info.report_id,
                        d.chunk_type, n_tokens, len(texts))
        for t in texts:
            idx = len(result.chunks)
            result.chunks.append(Chunk(
                chunk_id=f"{source}:{info.report_id}:{idx:05d}",
                company_id=info.company_id, company=info.company, year=info.year,
                page_start=d.page_start, page_end=d.page_end, chunk_type=d.chunk_type,
                section_path=d.section_path, text=t, n_tokens=tok.count(t), source=source,
            ))
    return result


# --------------------------------------------------------------------------- Docling helpers


def page_range(items: Iterable[Any]) -> tuple[int | None, int | None]:
    """(first, last) 1-based page found in the provenance of the given Docling items."""
    pages = [p.page_no for item in items for p in (getattr(item, "prov", None) or [])]
    return (min(pages), max(pages)) if pages else (None, None)


# Headings that only state a date or period, e.g. "1 January - 31 December",
# "At 31 December 2025", "For the year ended 31 December". Docling often gives them the
# same level as the statement title above ("Income statement"), which would replace that
# title in the section path.
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
          r"|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DATE = rf"\d{{1,2}}\.?\s+{_MONTH}\.?(?:\s+\d{{4}})?"
_PERIOD_HEADING_RE = re.compile(
    rf"^(?:(?:as\s+)?at\s+|for\s+the\s+(?:financial\s+)?year\s+ended\s+|year\s+ended\s+)?"
    rf"{_DATE}(?:\s*[-–—]\s*{_DATE})?$", re.IGNORECASE)


def is_period_heading(text: str) -> bool:
    return bool(_PERIOD_HEADING_RE.match(" ".join(text.split())))


def nest_period_headings(doc: "DoclingDocument") -> tuple["DoclingDocument", int]:
    """Copy of doc where each date/period heading becomes a sub-heading (one level
    deeper) of the last real heading, so "Income statement" stays in the section path:
    "Income statement > 1 January - 31 December". Returns (copy, number changed)."""
    from docling_core.types.doc import SectionHeaderItem, TitleItem

    doc = doc.model_copy(deep=True)
    last_level: int | None = None
    changed = 0
    for item, _ in doc.iterate_items():
        if isinstance(item, TitleItem):
            last_level = 0
        elif isinstance(item, SectionHeaderItem):
            if is_period_heading(item.text):
                if last_level is not None and item.level <= last_level:
                    item.level = last_level + 1
                    changed += 1
            else:
                last_level = item.level
    return doc, changed


# Annual reports contain two sets of financial statements with the same table names
# ("Income statement", "Balance sheet"): the group's (consolidated) and the parent
# company's. Docling flattens heading levels, so a chunk of the parent's income statement
# would not say "parent company" anywhere. These headings start / end each part; every
# chunk on the pages in between gets the part's name in its section path.
CONSOLIDATED = "Consolidated financial statements"
PARENT = "Parent company financial statements"
_SCOPE_START = [
    (PARENT, re.compile(r"^(parent company financial statements"
                        r"|financial statements of the parent company)", re.I)),
    (CONSOLIDATED, re.compile(r"^(consolidated financial statements"
                              r"|consolidated (statement|income statement|balance sheet))",
                              re.I)),
]
_SCOPE_END = re.compile(r"^(management'?s statement|statement by the (board|management)"
                        r"|independent auditor|auditor and management statements"
                        r"|additional sustainability statement)", re.I)


def statement_scopes(doc: "DoclingDocument") -> list[tuple[int, int, str]]:
    """Page ranges [(first, last, label)] of the consolidated and parent-company
    financial statements, from the headings that open and close each part."""
    from docling_core.types.doc import SectionHeaderItem, TitleItem

    scopes: list[tuple[int, int, str]] = []
    current: tuple[int, str] | None = None
    last_page = 0
    for item, _ in doc.iterate_items():
        prov = getattr(item, "prov", None)
        if prov:
            last_page = max(last_page, prov[0].page_no)
        if not isinstance(item, (SectionHeaderItem, TitleItem)) or not prov:
            continue
        page, text = prov[0].page_no, " ".join(item.text.split())
        label = next((lab for lab, rx in _SCOPE_START if rx.match(text)), None)
        if label is not None and (current is None or current[1] != label):
            if current is not None:
                scopes.append((current[0], page - 1, current[1]))
            current = (page, label)
        elif current is not None and _SCOPE_END.match(text):
            scopes.append((current[0], page - 1, current[1]))
            current = None
    if current is not None:
        scopes.append((current[0], last_page, current[1]))
    return [s for s in scopes if s[1] >= s[0]]


def scoped_path(path: str, page: int | None, scopes: list[tuple[int, int, str]]) -> str:
    """Prefix the section path with the statement part the page belongs to, unless the
    path already says it ("Consolidated statement of income" stays as is)."""
    if page is None:
        return path
    label = next((lab for first, last, lab in scopes if first <= page <= last), None)
    if label is None:
        return path
    keyword = "parent company" if label == PARENT else "consolidated"
    if keyword in path.lower():
        return path
    return SECTION_SEP.join(p for p in (label, path) if p)


def iter_tables_with_headings(doc: "DoclingDocument") -> Iterator[tuple["TableItem", list[str]]]:
    """Yield every body table with the section headings in scope, in reading order.

    Mirrors docling-core's HierarchicalChunker: the title is level 0, a section header
    of level L closes every open heading of level >= L. This way table chunks get the
    same section path as the text chunks around them.
    """
    from docling_core.types.doc import SectionHeaderItem, TableItem, TitleItem

    headings: dict[int, str] = {}
    for item, _ in doc.iterate_items():
        if isinstance(item, (TitleItem, SectionHeaderItem)):
            level = item.level if isinstance(item, SectionHeaderItem) else 0
            for k in [k for k in headings if k >= level]:
                del headings[k]
            headings[level] = item.text
        elif isinstance(item, TableItem):
            yield item, [headings[k] for k in sorted(headings)]


def without_tables(doc: "DoclingDocument") -> "DoclingDocument":
    """Deep copy of doc with all tables (and their captions/footnotes) removed.

    The copy is what HybridChunker sees, so text chunks can never contain a table.
    """
    from docling_core.types.doc import TableItem

    text_doc = doc.model_copy(deep=True)
    to_delete: dict[str, Any] = {}
    for item, _ in text_doc.iterate_items():
        if isinstance(item, TableItem):
            to_delete[item.self_ref] = item
            for ref in [*item.captions, *item.footnotes]:
                child = ref.resolve(text_doc)
                to_delete.setdefault(child.self_ref, child)
    if to_delete:
        # Children of a deleted table go with it; only pass top-level nodes.
        roots = [it for it in to_delete.values()
                 if it.parent is None or it.parent.cref not in to_delete]
        text_doc.delete_items(node_items=roots)
    return text_doc


def _cell_text(text: str) -> str:
    """Single-line, pipe-escaped cell text for a Markdown table."""
    return " ".join(text.split()).replace("|", "\\|")


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def table_rows(table: "TableItem") -> tuple[list[list[str]], list[list[str]]]:
    """Split a table grid into (header rows, body rows) of cell texts.

    Header rows are the leading rows that Docling flagged as column headers. If Docling
    flagged none, the first row is assumed to be the header (the usual layout).
    """
    grid = table.data.grid
    rows = [[_cell_text(c.text) for c in row] for row in grid]
    if not rows:
        return [], []
    n_header = 0
    for row in grid:
        if any(c.column_header for c in row):
            n_header += 1
        else:
            break
    if n_header == 0 or n_header >= len(rows):
        n_header = 1
    return [flatten_header(rows[:n_header])], [_dedupe_spanning_row(r) for r in rows[n_header:]]


def flatten_header(head: list[list[str]]) -> list[str]:
    """Merge multi-level header rows into one row.

    Docling repeats the text of a spanning cell in every column it covers, so a 3-level
    header of a wide table repeats e.g. "Total International Operations" a dozen times
    per row. Each column instead gets the distinct texts of its header cells, top-down,
    joined by " / " (e.g. "Total International Operations / EMEA / 2023").
    """
    flat = []
    for col in range(len(head[0])):
        parts: list[str] = []
        for row in head:
            text = row[col] if col < len(row) else ""
            if text and text not in parts:
                parts.append(text)
        flat.append(" / ".join(parts))
    return flat


def _dedupe_spanning_row(row: list[str]) -> list[str]:
    """A body row whose non-empty cells all repeat one text (a spanning section label,
    e.g. "Equity and liabilities") keeps that text in the first cell only."""
    non_empty = [c for c in row if c]
    if len(non_empty) > 1 and len(set(non_empty)) == 1:
        return [non_empty[0]] + [""] * (len(row) - 1)
    return row


_HAS_LETTERS = re.compile(r"[A-Za-zÀ-ÿ]{3}")
_SKIP_COLUMNS = {"note", "notes", "esrs reference", "reference"}


def row_statements(table: "TableItem", doc: "DoclingDocument") -> list[str]:
    """One short statement per data row of a table, e.g.

        Revenue — 2025: 73,244 | 2024: 71,034 (Consolidated statement of income; DKKm)

    The row label is the first cell with words (ESRS references such as "// E1-6" and
    note numbers are skipped); each numeric cell is paired with its column header. The
    table's first header cell (often the unit, e.g. "DKKm" or "1,000 tCO2e") and caption
    are appended so the statement stands on its own.
    """
    head, body = table_rows(table)
    if not head or not body:
        return []
    header = head[0]
    caption = " ".join(table.caption_text(doc).split())

    def unit_hint(label_idx: int) -> str:
        # The label column's header usually states the unit ("DKKm", "mEUR",
        # "GHG emissions, tonnes CO2e"); fall back to the first useful header cell.
        for j in (label_idx, *range(len(header))):
            h = header[j] if j < len(header) else ""
            if h and h.lower() not in _SKIP_COLUMNS and not re.search(r"\d{4}", h):
                return h
        return ""

    out: list[str] = []
    for row in body:
        label_idx = next((j for j, cell in enumerate(row)
                          if cell and _HAS_LETTERS.search(cell) and not cell.startswith("//")),
                         None)
        if label_idx is None:
            continue
        pairs = []
        for j in range(label_idx + 1, len(row)):
            cell = row[j]
            col = header[j] if j < len(header) else ""
            if not cell or not re.search(r"\d", cell) or col.strip().lower() in _SKIP_COLUMNS:
                continue
            pairs.append(f"{col}: {cell}" if col else cell)
        if not pairs:
            continue
        extra = "; ".join(x for x in (caption, unit_hint(label_idx)) if x)
        out.append(f"{row[label_idx]} — " + " | ".join(pairs) + (f" ({extra})" if extra else ""))
    return out


def table_bodies(table: "TableItem", doc: "DoclingDocument", header: str, tok: Tokenizer,
                 max_tokens: int) -> tuple[list[str], bool]:
    """Chunk bodies for one table and whether it had to be split by rows.

    Body = caption line (if any) + Markdown table + footnotes (if any). When the whole
    table does not fit in max_tokens (including the context header), body rows are packed
    greedily into parts; every part repeats the caption (with "(part i/n)") and the
    header row(s), and the footnotes go in the last part.
    """
    caption = " ".join(table.caption_text(doc).split())
    footnotes = [" ".join(ref.resolve(doc).text.split()) for ref in table.footnotes]
    footnotes = [f for f in footnotes if f]
    head, body = table_rows(table)
    if not head:
        return [], False
    head_md = [_md_row(r) for r in head] + [_md_row(["---"] * len(head[0]))]
    body_md = [_md_row(r) for r in body]

    def render(rows: list[str], part: str = "", last: bool = True) -> str:
        title = " ".join(x for x in (caption, part) if x)
        return "\n".join(([title] if title else []) + head_md + rows
                         + (footnotes if last else []))

    whole = render(body_md)
    if tok.count(with_header(header, whole)) <= max_tokens:
        return [whole], False

    # Split by rows. WordPiece splits on whitespace, so token counts of lines joined by
    # newlines add up; _finalize() still checks every part against max_tokens.
    # Footnotes are counted in every part (conservative) but only rendered in the last.
    fixed = tok.count(with_header(header, render([], part="(part 99/99)")))
    groups: list[list[str]] = []
    current: list[str] = []
    used = fixed
    for row in body_md:
        n = tok.count(row)
        if current and used + n > max_tokens:
            groups.append(current)
            current, used = [], fixed
        current.append(row)
        used += n
    if current:
        groups.append(current)
    n = len(groups)
    return [render(g, f"(part {i}/{n})", last=(i == n)) for i, g in enumerate(groups, 1)], True


# --------------------------------------------------------------------------- chunkers


def chunk_docling_document(doc: "DoclingDocument", info: ReportInfo, tok: Tokenizer,
                           max_tokens: int = DEFAULT_MAX_TOKENS,
                           row_chunks: bool = True) -> ChunkingResult:
    """Chunk one DoclingDocument: HybridChunker for text, row-aware chunks for tables,
    plus (``row_chunks``) one short statement per table row."""
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker

    result = ChunkingResult()
    drafts: list[_Draft] = []
    doc, n_nested = nest_period_headings(doc)
    if n_nested:
        log.info("%s: %d date/period headings nested under their statement title",
                 info.report_id, n_nested)
    scopes = statement_scopes(doc)
    for first, last, label in scopes:
        log.info("%s: pages %d-%d = %s", info.report_id, first, last, label)

    # 1) Text: HybridChunker on a table-free copy. Its window counts the headings plus
    #    the text; we reserve room for the "{Company} · Annual Report {year} · " prefix.
    reserve = tok.count(context_header(info) + HEADER_SEP) + HEADER_MARGIN
    chunker = HybridChunker(tokenizer=tok.for_docling(max_tokens - reserve), merge_peers=True)
    for ch in chunker.chunk(dl_doc=without_tables(doc)):
        body = ch.text.strip()
        if not body:
            continue
        start, end = page_range(ch.meta.doc_items)
        path = scoped_path(SECTION_SEP.join(ch.meta.headings or []), start, scopes)
        drafts.append(_Draft("text", path, context_header(info, path), body, start, end))

    # 2) Tables: one or more chunks each, from the original document.
    for table, headings in iter_tables_with_headings(doc):
        start, end = page_range([table])
        path = scoped_path(SECTION_SEP.join(headings), start, scopes)
        header = context_header(info, path)
        bodies, was_split = table_bodies(table, doc, header, tok, max_tokens)
        result.n_split_tables += was_split
        if row_chunks:
            drafts.extend(_Draft("row", path, header, s, start, end)
                          for s in row_statements(table, doc))
        drafts.extend(_Draft("table", path, header, b, start, end) for b in bodies)

    # Rough reading order: by first page; on a page, text chunks before tables.
    drafts.sort(key=lambda d: d.page_start if d.page_start is not None else 10**9)
    return _finalize(drafts, info, "docling", tok, max_tokens, result)


def chunk_pymupdf_pages(pages: list[dict[str, Any]], info: ReportInfo, tok: Tokenizer,
                        max_tokens: int = DEFAULT_MAX_TOKENS,
                        overlap: float = BASELINE_OVERLAP) -> ChunkingResult:
    """Baseline: fixed-size token windows over the plain text of all pages.

    Each window holds at most ``max_tokens`` minus the header's tokens; consecutive
    windows share ``overlap`` (15 %) of their tokens. Windows may cross page breaks,
    in which case page_start < page_end.
    """
    header = context_header(info)
    budget = max_tokens - tok.count(with_header(header, ""))
    texts = {int(p["page"]): p["text"] for p in pages}
    # Token stream over the whole report: (page, char_start, char_end) per token.
    stream = [(n, s, e) for n, t in texts.items() for s, e in tok.offsets(t) if e > s]

    def body(i: int, j: int) -> str:
        """Original text covered by tokens [i, j), pages joined by a newline."""
        parts: list[str] = []
        k = i
        while k < j:
            page = stream[k][0]
            first = k
            while k < j and stream[k][0] == page:
                k += 1
            parts.append(texts[page][stream[first][1]:stream[k - 1][2]])
        return "\n".join(parts)

    drafts: list[_Draft] = []
    i = 0
    while i < len(stream):
        j = min(i + budget, len(stream))
        text = body(i, j)
        while j - i > 1 and tok.count(text) > budget:
            j -= 1
            text = body(i, j)
        drafts.append(_Draft("text", "", header, text, stream[i][0], stream[j - 1][0]))
        if j >= len(stream):
            break
        i = max(i + 1, j - round((j - i) * overlap))
    return _finalize(drafts, info, "pymupdf_baseline", tok, max_tokens, ChunkingResult())


# --------------------------------------------------------------------------- I/O + stats


def load_docling_document(path: Path) -> "DoclingDocument":
    """Load an exported DoclingDocument JSON (only docling-core is needed)."""
    from docling_core.types.doc import DoclingDocument

    return DoclingDocument.load_from_json(path)


def load_pymupdf_pages(path: Path) -> list[dict[str, Any]]:
    """Load the PyMuPDF JSONL: one {"page": n, "text": ...} per line."""
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def input_path(source: ChunkSource, report_id: str) -> Path:
    """Parsed input file used by a chunker."""
    if source == "docling":
        return DOCLING_DIR / f"{report_id}.json"
    return PYMUPDF_DIR / f"{report_id}.jsonl"


def chunk_report(source: ChunkSource, info: ReportInfo, tok: Tokenizer,
                 max_tokens: int = DEFAULT_MAX_TOKENS, path: Path | None = None) -> ChunkingResult:
    """Run the given chunker on one report's parsed file."""
    path = path or input_path(source, info.report_id)
    if source == "docling":
        return chunk_docling_document(load_docling_document(path), info, tok, max_tokens)
    return chunk_pymupdf_pages(load_pymupdf_pages(path), info, tok, max_tokens)


def write_chunks(chunks: list[Chunk], path: Path) -> None:
    """Write chunks as JSONL (atomic: temporary file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(c.model_dump_json() + "\n")
    tmp.replace(path)


def read_chunks(path: Path) -> list[Chunk]:
    """Read a chunks JSONL file back into Chunk objects."""
    with path.open(encoding="utf-8") as fh:
        return [Chunk.model_validate_json(line) for line in fh if line.strip()]


def chunk_stats(report_id: str, result: ChunkingResult) -> dict[str, Any]:
    """Summary statistics of one report's chunks."""
    chunks = result.chunks
    tokens = [c.n_tokens for c in chunks] or [0]
    n_tables = sum(c.chunk_type == "table" for c in chunks)
    return {
        "id": report_id,
        "n_chunks": len(chunks),
        "n_table_chunks": n_tables,
        "n_row_chunks": sum(c.chunk_type == "row" for c in chunks),
        "pct_table": round(100 * n_tables / len(chunks), 1) if chunks else 0.0,
        "tokens_min": min(tokens),
        "tokens_mean": round(statistics.fmean(tokens), 1),
        "tokens_max": max(tokens),
        "n_split_tables": result.n_split_tables,
        "n_chunks_without_page": sum(c.page_start is None for c in chunks),
    }


def write_stats(rows: list[dict[str, Any]], path: Path) -> None:
    """Write the per-report statistics CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=STATS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def print_stats(source: str, rows: list[dict[str, Any]]) -> None:
    """Print the statistics as an aligned table."""
    print(f"\n[{source}]")
    widths = [max(len(f), *(len(str(r[f])) for r in rows)) for f in STATS_FIELDS]
    print("  ".join(f.ljust(w) for f, w in zip(STATS_FIELDS, widths)))
    for r in rows:
        print("  ".join(str(r[f]).ljust(w) for f, w in zip(STATS_FIELDS, widths)))


def run(sources: list[ChunkSource], max_tokens: int = DEFAULT_MAX_TOKENS,
        ids: list[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Chunk the selected reports with each source; return the stats rows per source."""
    infos = report_infos()
    selected = ids or list(infos)
    unknown = sorted(set(selected) - set(infos))
    if unknown:
        raise SystemExit(f"Unknown report ids: {unknown}. Valid ids: {list(infos)}")

    tok = Tokenizer.from_pretrained()
    all_stats: dict[str, list[dict[str, Any]]] = {}
    for source in sources:
        rows: list[dict[str, Any]] = []
        for rid in selected:
            path = input_path(source, rid)
            if not path.exists():
                log.warning("[%s] %s: input %s not found, skipping", source, rid, path)
                continue
            result = chunk_report(source, infos[rid], tok, max_tokens, path)
            write_chunks(result.chunks, CHUNKS_DIR / source / f"{rid}.jsonl")
            rows.append(chunk_stats(rid, result))
            log.info("[%s] %s: %d chunks", source, rid, len(result.chunks))
        if rows:
            write_stats(rows, CHUNKS_DIR / source / "stats.csv")
            print_stats(source, rows)
        all_stats[source] = rows
    return all_stats


def main() -> None:
    """Command-line entry point. Exits with code 1 if no input file was found."""
    sys.stdout.reconfigure(encoding="utf-8")  # headers contain "·" and "Ø"
    parser = argparse.ArgumentParser(description="Chunk parsed annual reports.")
    parser.add_argument("--source", choices=[*SOURCES, "all"], default="all")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--ids", nargs="+", metavar="ID", help="report ids (default: all)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    sources = list(SOURCES) if args.source == "all" else [args.source]
    stats = run(sources, args.max_tokens, args.ids)
    if not any(stats.values()):
        log.error("No parsed inputs found under %s", PROCESSED_DIR)
        sys.exit(1)


if __name__ == "__main__":
    main()
