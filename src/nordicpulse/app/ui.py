"""Streamlit helpers shared by the app pages (cached resources, small widgets)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nordicpulse.app.data import (COMPANY_COLORS, load_eval_results, load_extractions,
                                  overview_stats, render_pdf_page)

# Page files, relative to app/streamlit_app.py (used by st.page_link).
PAGE_OVERVIEW = "views/overview.py"
PAGE_CHAT = "views/chat.py"
PAGE_EXPLORE = "views/search.py"  # raw retrieval results ("Explore passages")
PAGE_COMPARE = "views/compare.py"
PAGE_HOW = "views/how_it_works.py"


def theme_mode() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:  # noqa: BLE001 - theme info unavailable (e.g. in tests)
        return "light"


@st.cache_resource(show_spinner="Loading the search index and embedding model ...")
def get_retriever():
    from nordicpulse.retrieval.hybrid import Retriever

    return Retriever.load("docling")


@st.cache_data(show_spinner="Searching ...")
def search(query: str, k: int, method: str, company_id: str | None, year: int | None,
           chunk_type: str | None, rerank: bool = True) -> list[dict]:
    from nordicpulse.retrieval.hybrid import DEFAULT_SEARCH, INTERACTIVE_SEARCH

    options = {**(INTERACTIVE_SEARCH if rerank else DEFAULT_SEARCH), "method": method}
    hits = get_retriever().search(query, k=k, company_id=company_id, year=year,
                                  chunk_type=chunk_type, **options)
    return [{"rank": h.rank, "score": h.score, "dense_rank": h.dense_rank,
             "bm25_rank": h.bm25_rank, **h.chunk.model_dump()} for h in hits]


@st.cache_data(show_spinner="Rendering the PDF page ...", max_entries=64)
def page_image(report_id: str, page: int, terms: tuple[str, ...]) -> tuple[bytes, int]:
    return render_pdf_page(report_id, page, terms)


@st.cache_data(ttl=60)
def stats():
    return overview_stats()


@st.cache_data(ttl=60)
def extractions() -> pd.DataFrame:
    return load_extractions()


@st.cache_data(ttl=60)
def eval_results() -> dict[str, pd.DataFrame]:
    return load_eval_results()


def md_safe(text: str) -> str:
    """Escape '$' so Streamlit does not render amounts as LaTeX."""
    return text.replace("$", "\\$")


def company_dot(company_id: str) -> str:
    color = COMPANY_COLORS[theme_mode()].get(company_id, "#898781")
    return f'<span style="color:{color};font-size:1.1em">●</span>'


def show_pdf_page(report_id: str, page: int, terms: tuple[str, ...], caption: str) -> None:
    try:
        with st.spinner("Fetching the report PDF ..."):
            png, n = page_image(report_id, page, terms)
    except FileNotFoundError:
        st.info("The original PDF could not be loaded right now.")
        return
    st.image(png, caption=f"{caption} · {n} highlight(s)" if terms else caption,
             width="stretch")
