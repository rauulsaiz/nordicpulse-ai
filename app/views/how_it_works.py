"""How it works: pipeline, index contents, MCP tools and lessons learned."""

import pandas as pd
import streamlit as st

from nordicpulse.app.charts import chunks_per_report_chart
from nordicpulse.app.ui import stats, theme_mode

s = stats()
st.title("⚙️ How it works")

STEPS = [
    ("1 · Parse", "Docling reads every PDF on a GPU of the DTU HPC cluster and recognises "
                  "headings and tables (PyMuPDF as a fast baseline)."),
    ("2 · Chunk", "Reports are split into ~500-token passages; each table is kept whole "
                  "(or split by rows with its header repeated)."),
    ("3 · Index", "Each passage gets an embedding (bge-small) in FAISS plus a BM25 keyword "
                  "index; both rankings are fused with Reciprocal Rank Fusion."),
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
st.caption(f"{s.n_chunks:,} passages, {s.n_table_chunks:,} of them tables. "
           f"Embedding model: {s.embedding_model or 'index not built'}.")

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
