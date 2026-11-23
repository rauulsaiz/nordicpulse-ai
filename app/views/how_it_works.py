"""How it works: pipeline, index contents, MCP tools and lessons learned."""

import pandas as pd
import streamlit as st

from nordicpulse.app.charts import chunks_per_report_chart
from nordicpulse.app.ui import eval_results, stats, theme_mode

s = stats()
st.title("⚙️ How it works")

STEPS = [
    ("1 · Parse", "Docling reads every PDF on a GPU of the DTU HPC cluster and recognises "
                  "headings and tables (PyMuPDF as a fast baseline)."),
    ("2 · Chunk", "Reports are split into ~500-token passages; each table is kept whole, "
                  "and every table row is also indexed as a short labelled statement."),
    ("3 · Search", "Embeddings (bge-small) in FAISS plus BM25 keywords, fused with Reciprocal "
                   "Rank Fusion; the evaluation decides whether a reranker and a section "
                   "prior are switched on."),
    ("4 · Extract", "For each KPI the best passages go to Claude, which answers in a fixed "
                    "JSON format: value, unit, page and a verbatim quote."),
    ("5 · Verify", "Code checks that the quote is really in the passage and the number in "
                   "the quote, then normalizes units and converts currencies (ECB rates)."),
    ("6 · Serve", "An MCP server exposes search and calculations as tools for AI "
                  "assistants; this app shows the results."),
]
cols = st.columns(3)
for i, (title, text) in enumerate(STEPS):
    with cols[i % 3].container(border=True, height="stretch"):
        st.markdown(f"**{title}**")
        st.caption(text)

st.subheader("What the search index contains")
st.plotly_chart(chunks_per_report_chart(s.per_report, theme_mode()), width="stretch",
                config={"displayModeBar": False})
n_rows = int(s.per_report["row_chunks"].sum())
st.caption(f"{s.n_chunks:,} passages: {s.n_table_chunks:,} whole tables, {n_rows:,} single "
           "table rows (each row also indexed on its own, e.g. \"Revenue — 2025: 73,244 | "
           f"2024: 71,034 (DKKm)\") and the rest text. Embedding model: "
           f"{s.embedding_model or 'index not built'}.")

st.subheader("Tools for AI assistants (MCP)")
st.write("The same capabilities are published as a Model Context Protocol server, so an "
         "assistant such as Claude can search the reports and compute figures itself, "
         "always citing pages and never doing arithmetic in its head.")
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
