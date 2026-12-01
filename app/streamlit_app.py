"""NordicPulse AI - interactive demo (entry point and navigation).

Run from the repository root:
    streamlit run app/streamlit_app.py

Pages live in app/views/; shared helpers in nordicpulse.app (data, charts, ui).
"""

import sys
from pathlib import Path

import streamlit as st

# Use the repository's own src/: the hosted app installs the package into site-packages,
# where config/, data/ and indexes/ (located relative to the code) do not exist.
SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from nordicpulse.app.ui import PAGE_CHAT, PAGE_COMPARE, PAGE_EXPLORE, PAGE_HOW, PAGE_OVERVIEW  # noqa: E402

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
