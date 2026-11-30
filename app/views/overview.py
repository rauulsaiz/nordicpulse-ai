"""Overview: what the project is, key numbers, where to go next."""

import streamlit as st

from nordicpulse.app.ui import PAGE_CHAT, PAGE_COMPARE, PAGE_HOW, stats

s = stats()
st.title("NordicPulse AI")
st.markdown(
    "#### Financial and ESG KPIs from Nordic annual reports — found by AI, checked by "
    "code, every number traced back to its page.")
st.write(
    "Annual reports are hundreds of pages long. NordicPulse reads the reports of "
    "**Novo Nordisk, Ørsted and Vestas (2024 and 2025)**, makes them searchable, "
    "extracts key figures such as revenue or CO₂ emissions with an LLM, verifies each "
    "figure against the source text and puts the companies side by side.")

cols = st.columns(5)
cols[0].metric("Annual reports", s.n_reports)
cols[1].metric("Pages read", f"{s.n_pages:,}")
cols[2].metric("Tables detected", f"{s.n_tables:,}")
cols[3].metric("Searchable passages", f"{s.n_chunks:,}")
cols[4].metric("KPIs tracked", s.n_kpis)

st.divider()
st.subheader("Try it")
c1, c2, c3 = st.columns(3)
with c1.container(border=True, height="stretch"):
    st.markdown("**💬 Ask the reports**")
    st.caption("Chat with the reports in English: answers cite the page of every figure, "
               "with the PDF page one click away.")
    st.page_link(PAGE_CHAT, label="Open the chat", icon=":material/arrow_forward:")
with c2.container(border=True, height="stretch"):
    st.markdown("**📊 Compare KPIs**")
    st.caption("Revenue, profit, emissions, energy and more, side by side in one "
               "currency, each value linked to its source page.")
    st.page_link(PAGE_COMPARE, label="Open comparison", icon=":material/arrow_forward:")
with c3.container(border=True, height="stretch"):
    st.markdown("**⚙️ How it works**")
    st.caption("The pipeline, the tools an AI assistant can call (MCP) and the "
               "problems found and fixed along the way.")
    st.page_link(PAGE_HOW, label="See the pipeline", icon=":material/arrow_forward:")

st.divider()
st.subheader("The reports")
st.dataframe(
    s.per_report[["company", "year", "pages", "tables", "chunks", "table_chunks"]],
    hide_index=True, width="stretch",
    column_config={"company": "Company",
                   "year": st.column_config.NumberColumn("Year", format="%d"),
                   "pages": "Pages", "tables": "Tables found", "chunks": "Passages",
                   "table_chunks": "of which tables"})
