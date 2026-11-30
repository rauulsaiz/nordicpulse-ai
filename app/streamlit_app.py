"""NordicPulse AI - interactive demo (entry point and navigation).

Run from the repository root:
    streamlit run app/streamlit_app.py

Pages live in app/views/; shared helpers in nordicpulse.app (data, charts, ui).
"""

import streamlit as st

from nordicpulse.app.ui import PAGE_CHAT, PAGE_COMPARE, PAGE_EXPLORE, PAGE_HOW, PAGE_OVERVIEW

st.set_page_config(page_title="NordicPulse AI", page_icon="📊", layout="wide")

pages = [
    st.Page(PAGE_OVERVIEW, title="Overview", icon=":material/home:", default=True),
    st.Page(PAGE_CHAT, title="Ask the reports", icon=":material/chat:"),
    st.Page(PAGE_COMPARE, title="Compare KPIs", icon=":material/bar_chart:"),
    st.Page(PAGE_EXPLORE, title="Explore passages", icon=":material/search:"),
    st.Page(PAGE_HOW, title="How it works", icon=":material/settings:"),
]
with st.sidebar:
    st.markdown("### NordicPulse AI")
    st.caption("Novo Nordisk · Ørsted · Vestas\n\nAnnual reports 2024–2025")
st.navigation(pages).run()
