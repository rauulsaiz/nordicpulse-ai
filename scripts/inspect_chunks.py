"""Print N random chunks of one report in a readable way, for manual review.

Examples:
    python scripts/inspect_chunks.py vestas_2025
    python scripts/inspect_chunks.py vestas_2025 -n 10 --seed 1 --type table
    python scripts/inspect_chunks.py orsted_2024 --source pymupdf_baseline --max-chars 800

Reads data/processed/chunks/{source}/{id}.jsonl (written by nordicpulse.ingestion.chunking).
The same --seed always shows the same chunks, so a review can be repeated or shared.
"""

import argparse
import random
import sys
from pathlib import Path

from nordicpulse.ingestion.chunking import CHUNKS_DIR, SOURCES, read_chunks


def main() -> None:
    """Command-line entry point."""
    sys.stdout.reconfigure(encoding="utf-8")  # headers contain "·" and "Ø"
    parser = argparse.ArgumentParser(description="Show random chunks of a report.")
    parser.add_argument("report_id", help="e.g. vestas_2025")
    parser.add_argument("--source", choices=SOURCES, default="docling")
    parser.add_argument("-n", type=int, default=5, help="number of chunks (default 5)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--type", choices=["text", "table"], help="only this chunk type")
    parser.add_argument("--max-chars", type=int, default=0,
                        help="truncate each chunk text to this many characters (0 = no limit)")
    args = parser.parse_args()

    path: Path = CHUNKS_DIR / args.source / f"{args.report_id}.jsonl"
    if not path.exists():
        sys.exit(f"Not found: {path}\nRun: python -m nordicpulse.ingestion.chunking")
    chunks = read_chunks(path)
    pool = [c for c in chunks if args.type is None or c.chunk_type == args.type]
    sample = random.Random(args.seed).sample(pool, k=min(args.n, len(pool)))
    sample.sort(key=lambda c: c.chunk_id)

    print(f"{path}: {len(chunks)} chunks, {len(pool)} matching, showing {len(sample)} "
          f"(seed={args.seed})")
    for c in sample:
        pages = (f"p. {c.page_start}" if c.page_start == c.page_end
                 else f"pp. {c.page_start}-{c.page_end}")
        print("\n" + "=" * 88)
        print(f"{c.chunk_id}  |  {c.chunk_type}  |  {pages}  |  {c.n_tokens} tokens")
        print(f"section: {c.section_path or '-'}")
        print("-" * 88)
        text = c.text
        if args.max_chars and len(text) > args.max_chars:
            text = text[:args.max_chars] + f"\n[... {len(c.text) - args.max_chars} more chars]"
        print(text)
    print("=" * 88)


if __name__ == "__main__":
    main()
