"""Run the evaluation and write the results to eval/results/.

    python eval/run_eval.py template     # add empty ground-truth rows to fill in by hand
    python eval/run_eval.py retrieval    # search quality: Docling vs PyMuPDF, hybrid/dense/BM25
    python eval/run_eval.py extraction   # KPI accuracy of every extraction system
    python eval/run_eval.py all          # retrieval + extraction

Ground truth: eval/ground_truth/kpis_ground_truth.csv (only rows with a value are used).
Outputs: retrieval_summary.csv, retrieval_details.csv, extraction_summary.csv,
extraction_details.csv and a readable summary.md.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from nordicpulse.config import PROJECT_ROOT
from nordicpulse.evaluation.ground_truth import GT_CSV, load_ground_truth, write_template

RESULTS = PROJECT_ROOT / "eval" / "results"


def _md_table(df: pd.DataFrame) -> str:
    def fmt(v: object) -> str:
        if isinstance(v, float):
            return "–" if pd.isna(v) else f"{v:.2f}"
        return str(v)

    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def run_retrieval(gt) -> str:
    from nordicpulse.evaluation.retrieval_eval import evaluate_retrieval

    summary, details = evaluate_retrieval(gt)
    if summary.empty:
        return "## Retrieval\n\nNo labelled rows with a source page, or no index built.\n"
    summary.to_csv(RESULTS / "retrieval_summary.csv", index=False)
    details.to_csv(RESULTS / "retrieval_details.csv", index=False)
    print("\nRETRIEVAL (relevant = chunk covers the labelled page and contains the number)")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    return (f"## Retrieval ({int(summary['n'].iloc[0])} labelled KPI values)\n\n"
            "A passage is relevant if it covers the labelled page and contains the labelled "
            "number. `extractor_context` = the passages actually sent to the LLM "
            "(hit@10 column = found anywhere in that context).\n\n" + _md_table(summary) + "\n")


def run_extraction(gt) -> str:
    from nordicpulse.app.data import load_extractions
    from nordicpulse.evaluation.extraction_eval import evaluate_extractions

    summary, details = evaluate_extractions(gt, load_extractions())
    if summary.empty:
        return "## Extraction\n\nNo extraction results yet.\n"
    summary.to_csv(RESULTS / "extraction_summary.csv", index=False)
    details.to_csv(RESULTS / "extraction_details.csv", index=False)
    print("\nEXTRACTION (correct = within 1 % of the ground truth after normalization)")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return (f"## Extraction ({int(summary['n_gt'].iloc[0])} labelled KPI values)\n\n"
            "Correct = within 1 % of the labelled value after normalization. "
            "`__fullpdf` = whole report sent to the model (long-context baseline).\n\n"
            + _md_table(summary) + "\n")


def previous_sections(path: Path) -> dict[str, str]:
    """'## Retrieval ...' / '## Extraction ...' sections of an existing summary.md."""
    if not path.exists():
        return {}
    chunks = re.split(r"(?m)^(?=## )", path.read_text(encoding="utf-8"))
    return {c[3:].split(" ", 1)[0].strip(): c.rstrip() + "\n" for c in chunks
            if c.startswith("## ")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=["template", "retrieval", "extraction", "all"])
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    if args.what == "template":
        path, added = write_template()
        print(f"{path}: {added} empty rows added. Fill in value, unit and source_page.")
        return
    gt = load_ground_truth()
    if not gt:
        sys.exit(f"No filled-in rows in {GT_CSV}. Run 'python eval/run_eval.py template' "
                 f"and fill in some values first.")
    print(f"{len(gt)} labelled KPI values from {GT_CSV.name}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    parts = [f"# Evaluation results\n\n_Generated {datetime.now():%Y-%m-%d %H:%M}, "
             f"{len(gt)} labelled KPI values._\n"]
    # A partial run keeps the other section of the previous summary.
    previous = previous_sections(RESULTS / "summary.md")
    if args.what in ("retrieval", "all"):
        parts.append(run_retrieval(gt))
    elif "Retrieval" in previous:
        parts.append(previous["Retrieval"])
    if args.what in ("extraction", "all"):
        parts.append(run_extraction(gt))
    elif "Extraction" in previous:
        parts.append(previous["Extraction"])
    (RESULTS / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"\nResults written to {RESULTS}")


if __name__ == "__main__":
    main()
