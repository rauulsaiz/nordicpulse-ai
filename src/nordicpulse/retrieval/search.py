"""Command-line search over the indexed chunks (for trying out and debugging retrieval).

Examples:
    python -m nordicpulse.retrieval.search "Scope 1 and 2 greenhouse gas emissions" \\
        --company orsted --year 2025 -k 5
    python -m nordicpulse.retrieval.search "net profit" --method bm25 --type table
    python -m nordicpulse.retrieval.search "revenue" --compare      # dense vs bm25 vs hybrid
"""

from __future__ import annotations

import argparse
import logging
import sys
import textwrap

from nordicpulse.ingestion.chunking import SOURCES
from nordicpulse.retrieval.hybrid import METHODS, Retriever, SearchResult
from nordicpulse.retrieval.index import StaleIndexError

RULE = "=" * 88


def format_result(r: SearchResult, max_chars: int) -> str:
    c = r.chunk
    pages = "?" if c.page_start is None else (
        f"p. {c.page_start}" if c.page_start == c.page_end else f"pp. {c.page_start}-{c.page_end}")
    ranks = f"dense #{r.dense_rank or '-'} | bm25 #{r.bm25_rank or '-'}"
    text = c.text if len(c.text) <= max_chars else c.text[:max_chars] + " [...]"
    return "\n".join([
        f"#{r.rank}  {c.company} {c.year}  |  {c.chunk_type}  |  {pages}  |  "
        f"{r.method} score {r.score:.4f}  ({ranks})",
        f"    section: {c.section_path or '-'}",
        f"    id: {c.chunk_id}",
        textwrap.indent(text, "    | "),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the indexed annual-report chunks.")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5, help="number of results (default 5)")
    parser.add_argument("--method", choices=METHODS, default="hybrid")
    parser.add_argument("--compare", action="store_true",
                        help="show the top-k of every method side by side (ids only)")
    parser.add_argument("--company", help="company id from companies.yaml, e.g. orsted")
    parser.add_argument("--year", type=int)
    parser.add_argument("--type", choices=["text", "table"], dest="chunk_type")
    parser.add_argument("--source", choices=SOURCES, default="docling")
    parser.add_argument("--max-chars", type=int, default=600)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    for stream in (sys.stdout, sys.stderr):  # company names such as "Ørsted" on Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    try:
        retriever = Retriever.load(args.source)
    except (FileNotFoundError, StaleIndexError) as exc:
        sys.exit(f"ERROR: {exc}")
    if args.company and args.company not in retriever.companies():
        sys.exit(f"ERROR: unknown company {args.company!r}; choose from {retriever.companies()}")

    filters = dict(company_id=args.company, year=args.year, chunk_type=args.chunk_type)
    if args.compare:
        print(f"query: {args.query!r}  filters: {filters}\n")
        for method in METHODS:
            hits = retriever.search(args.query, k=args.k, method=method, **filters)
            print(f"{method:7s}")
            for r in hits:
                print(f"   #{r.rank} {r.chunk.chunk_id}  p.{r.chunk.page_start}  "
                      f"{r.chunk.chunk_type:5s}  {r.chunk.section_path[:60]}")
        return

    results = retriever.search(args.query, k=args.k, method=args.method, **filters)
    print(f"query: {args.query!r}  method: {args.method}  filters: {filters}  "
          f"source: {args.source}")
    if not results:
        print("(no results)")
    for r in results:
        print(RULE)
        print(format_result(r, args.max_chars))
    print(RULE)


if __name__ == "__main__":
    main()
