"""How it works: pipeline, index contents, MCP tools and lessons learned."""

import pandas as pd
import streamlit as st

from nordicpulse.app.charts import chunks_per_report_chart
from nordicpulse.app.ui import eval_results, stats, theme_mode

s = stats()
st.title("⚙️ How it works")
st.write("Two pipelines: the reports are prepared **once** (offline), and every question in "
         "the chat runs a **live** loop on top of what was prepared.")

# (icon, title, what happens, technologies)
OFFLINE = [
    ("📄", "Parse",
     f"Docling's deep-learning models (PyTorch) look at each of the {s.n_pages:,} pages on a "
     "GPU of the DTU HPC cluster and recognise headings, paragraphs and "
     f"{s.n_tables:,} tables.",
     ["Docling", "PyTorch", "CUDA GPU", "PyMuPDF baseline"]),
    ("✂️", "Chunk",
     "Text is cut into ~500-token passages along the headings. Tables stay whole and every "
     "row also becomes a short statement: “Revenue — 2025: 73,244 (DKKm)”.",
     ["Section labels", "Group vs. parent", "Row statements"]),
    ("🧭", "Embed & index",
     f"Each of the {s.n_chunks:,} passages becomes a 384-number vector that captures its "
     "meaning, stored in FAISS, next to a classic keyword index.",
     ["bge-small-en", "sentence-transformers", "FAISS", "BM25"]),
    ("🧾", "Extract & verify",
     "For each KPI, Claude reads the best passages and answers in fixed JSON (value, unit, "
     "page, quote). Code checks the quote and the number, then converts units and currencies.",
     ["Claude Haiku 5.5", "Structured outputs", "Pydantic", "ECB FX rates"]),
]
LIVE = [
    ("💬", "Ask", "You ask a question in plain English in the chat.", ["Streamlit"]),
    ("🔎", "Retrieve",
     "Meaning search and keyword search run together and are fused; a cross-encoder then "
     "re-reads the top 30 passages to put the best one first.",
     ["Hybrid search", "Reciprocal Rank Fusion", "MiniLM cross-encoder"]),
    ("🛠️", "Reason with tools",
     "Claude decides what to look up and calls the project's tools: search, read a page, "
     "convert a currency, compare values. It never does arithmetic in its head.",
     ["Claude agent", "MCP tools", "Tool use"]),
    ("✅", "Answer with sources",
     "Every figure cites its passage; code checks the number is really in the source, and "
     "the PDF page is shown with the figure highlighted.",
     ["Citations", "Deterministic checks", "PDF highlight"]),
]

STYLE = ("""
<style>
.np-flow{display:flex;align-items:stretch;gap:.4rem;flex-wrap:wrap;margin:.2rem 0 1.4rem}
.np-step{flex:1 1 0;min-width:190px;border:1px solid rgba(128,128,128,.28);
  border-radius:.8rem;padding:.9rem 1rem;background:rgba(128,128,128,.04)}
.np-head{display:flex;align-items:center;gap:.5rem;margin-bottom:.45rem}
.np-num{font-size:.72rem;font-weight:700;color:#fff;background:#4f6bed;border-radius:999px;
  padding:.1rem .5rem}
.np-title{font-weight:650;font-size:1.02rem}
.np-text{font-size:.88rem;line-height:1.45;opacity:.82;margin-bottom:.6rem}
.np-chip{display:inline-block;font-size:.72rem;padding:.12rem .5rem;margin:0 .25rem .3rem 0;
  border-radius:999px;background:rgba(79,107,237,.13);color:#4f6bed;font-weight:600}
.np-arrow{align-self:center;font-size:1.3rem;opacity:.45}
.np-label{font-size:.78rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase;
  opacity:.6;margin:.4rem 0 .5rem}
@media (max-width:900px){.np-arrow{display:none}.np-step{flex-basis:100%}}
""" + (".np-chip{color:#9db0ff}" if theme_mode() == "dark" else "") + """
</style>""")


def flow(label: str, steps: list, start: int) -> None:
    cards = []
    for i, (icon, title, text, tech) in enumerate(steps, start):
        chips = "".join(f'<span class="np-chip">{t}</span>' for t in tech)
        cards.append(f'<div class="np-step"><div class="np-head"><span class="np-num">{i}'
                     f'</span><span class="np-title">{icon} {title}</span></div>'
                     f'<div class="np-text">{text}</div>{chips}</div>')
    st.html(STYLE + f'<div class="np-label">{label}</div><div class="np-flow">'
            + '<div class="np-arrow">→</div>'.join(cards) + "</div>")


flow("Offline · once per report", OFFLINE, 1)
flow("Live · every question in the chat", LIVE, len(OFFLINE) + 1)

st.subheader("What the search index contains")
st.plotly_chart(chunks_per_report_chart(s.per_report, theme_mode()), width="stretch",
                config={"displayModeBar": False})
n_rows = int(s.per_report["row_chunks"].sum())
st.caption(f"{s.n_chunks:,} passages: {s.n_table_chunks:,} whole tables, {n_rows:,} single "
           "table rows (each row also indexed on its own, e.g. \"Revenue — 2025: 73,244 | "
           f"2024: 71,034 (DKKm)\") and the rest text. Embedding model: "
           f"{s.embedding_model or 'index not built'}.")

st.subheader("Tools for AI assistants (MCP)")
st.write("The same tools are published as a Model Context Protocol server, so any "
         "assistant such as Claude Desktop or Claude Code can search the reports and compute "
         "figures itself, always citing pages and never doing arithmetic in its head. The "
         "chat in this app uses exactly these tools.")
st.dataframe(pd.DataFrame([
    ("search_filings", "Hybrid search with company / year / table filters"),
    ("read_pages", "Full text of up to three report pages"),
    ("list_reports / list_kpis", "What is available"),
    ("normalize_kpi_value", "Units and scales to a common basis"),
    ("convert_currency", "ECB reference rates: yearly average or year end"),
    ("calculate_financial_ratio", "EBIT margin, equity ratio, carbon intensity, ..."),
    ("compare_values", "Differences and percentages between companies"),
], columns=["Tool", "What it does"]), hide_index=True, width="stretch")

st.subheader("Evaluation")
results = eval_results()
if not results:
    st.info("Evaluation results will appear here once the hand-labelled ground truth is "
            "filled in and `python eval/run_eval.py all` has been run.")
if "retrieval" in results:
    r = results["retrieval"].copy()
    st.markdown("**Does the search find the right passage?** A passage counts as correct "
                "if it is on the labelled page and contains the labelled number.")
    r["configuration"] = r["source"].str.replace("pymupdf_baseline", "PyMuPDF") \
        .str.replace("docling", "Docling") + " · " + r["method"]
    st.dataframe(r[["configuration", "n", "hit@1", "hit@3", "hit@10", "mrr@10"]],
                 hide_index=True, width="stretch", column_config={
                     "configuration": "Chunks · search method", "n": "Questions",
                     **{c: st.column_config.ProgressColumn(c.replace("hit@", "Found in top "),
                                                           min_value=0, max_value=1,
                                                           format="percent")
                        for c in ("hit@1", "hit@3", "hit@10")},
                     "mrr@10": st.column_config.NumberColumn("MRR@10", format="%.2f")})
if "extraction" in results:
    e = results["extraction"].copy()
    e["system"] = e["system"].str.replace("__fullpdf", " · whole PDF", regex=False) \
        .where(e["system"].str.contains("__fullpdf"), e["system"] + " · RAG (this app)")
    st.markdown("**Are the extracted values right?** Correct = within 1 % of the "
                "hand-labelled value. The *whole PDF* rows answer the question "
                "\"why not just give the PDF to the model?\".")
    st.dataframe(e[["system", "n_gt", "accuracy", "precision", "page_accuracy",
                    "verified_precision", "cost_usd"]], hide_index=True, width="stretch",
                 column_config={
                     "system": "System", "n_gt": "KPIs labelled",
                     **{c: st.column_config.ProgressColumn(label, min_value=0, max_value=1,
                                                           format="percent")
                        for c, label in (("accuracy", "Accuracy"),
                                         ("precision", "Precision (when answered)"),
                                         ("page_accuracy", "Right page"),
                                         ("verified_precision", "Precision of 'verified'"))},
                     "cost_usd": st.column_config.NumberColumn("Cost (USD)", format="$%.3f")})

st.subheader("Problems found and fixed")
with st.expander("Parent company vs. group figures"):
    st.write("Reports contain two income statements: the group's and the parent company's. "
             "Both passages looked identical, and a test question returned the parent's "
             "revenue (€3.1bn) instead of the group's (€18.8bn). Fix: each passage is now "
             "labelled with the part of the report it belongs to.")
with st.expander("Lost statement titles"):
    st.write("Docling gave the date line under a title ('1 January – 31 December') the same "
             "level as the title ('Income statement'), so the title disappeared from the "
             "passages. Fix: date headings are nested under the title.")
with st.expander("A Windows path with an accent"):
    st.write("FAISS could not save the index to a folder containing 'ú'. Fix: write the "
             "file from Python, plus a regression test with a non-ASCII path.")
