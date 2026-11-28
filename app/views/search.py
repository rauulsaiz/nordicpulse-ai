"""Search the reports: hybrid retrieval with filters and the highlighted PDF page."""

import streamlit as st

from nordicpulse.app.data import chunk_body, company_names, highlight_terms
from nordicpulse.app.ui import company_dot, md_safe, search, show_pdf_page, stats

EXAMPLE_QUERIES = ["Scope 1 greenhouse gas emissions", "Revenue consolidated income statement",
                   "Number of employees at year end", "Women in management",
                   "Share of renewable energy"]
METHODS = {"hybrid": "Hybrid", "dense": "Dense", "bm25": "BM25"}
METHOD_HELP = ("**Hybrid** combines both rankings with Reciprocal Rank Fusion (default).\n\n"
               "**Dense** is meaning-based: embeddings (bge-small) + FAISS; finds synonyms.\n\n"
               "**BM25** is keyword-based: rewards exact, rare words such as 'Scope 1'.")

st.title("🔎 Explore passages")
st.caption("The raw search results: the passages the chat assistant reads before it answers. "
           "Hybrid search over all six annual reports — pick an example or type your own "
           "query in English, and compare the search methods.")

if not stats().index_ready:
    st.warning("The search index has not been built yet "
               "(`python -m nordicpulse.retrieval.index`).")
    st.stop()

example = st.pills("Examples", EXAMPLE_QUERIES, key="example", label_visibility="collapsed")
query = st.text_input("Your question", value=example or "",
                      placeholder="e.g. Scope 1 greenhouse gas emissions")
names = company_names()
f1, f2, f3, f4 = st.columns([2, 1, 1, 2])
company = f1.selectbox("Company", ["All", *names.values()])
year = f2.selectbox("Year", ["All", 2025, 2024])
kind = f3.selectbox("Content", ["All", "Tables", "Text"])
method = f4.segmented_control("Method", list(METHODS), default="hybrid",
                              format_func=METHODS.get, help=METHOD_HELP) or "hybrid"
RERANKED = st.toggle(
    "Precise ranking (reranker)", value=True,
    help="A second model (cross-encoder) reads your question together with the 30 best "
         "candidates and reorders them. In the evaluation it raised the share of questions "
         "answered by the first result from 40 % to 50 %. Takes a few seconds.")

if not query.strip():
    st.info("Type a question or choose one of the examples above.")
    st.stop()

company_id = next((cid for cid, n in names.items() if n == company), None)
results = search(query, 5, method, company_id, None if year == "All" else int(year),
                 {"All": None, "Tables": "table", "Text": "text"}[kind], rerank=RERANKED)
if not results:
    st.warning("No results. Try other words or remove a filter.")
    st.stop()

terms = tuple(highlight_terms(query))
for r in results:
    pages = (f"p. {r['page_start']}" if r["page_start"] == r["page_end"]
             else f"pp. {r['page_start']}–{r['page_end']}")
    with st.container(border=True):
        head, badge = st.columns([5, 1])
        head.markdown(f"{company_dot(r['company_id'])} **#{r['rank']} · {r['company']} "
                      f"{r['year']} · {pages}**", unsafe_allow_html=True)
        head.caption(f"Section: {r['section_path'] or '—'}")
        with badge:
            label, color = {"table": ("Table", "blue"), "row": ("Table row", "violet"),
                            "text": ("Text", "gray")}[r["chunk_type"]]
            st.badge(label, color=color)
        body = chunk_body(r["text"])
        if r["chunk_type"] == "row":
            st.markdown(f"**{md_safe(body)}**")
        else:
            st.markdown(md_safe(body if len(body) < 2500 else body[:2500] + " …"))
        st.caption(f"dense rank {r['dense_rank'] or '–'} · BM25 rank {r['bm25_rank'] or '–'}"
                   + (" · reordered by the reranker" if RERANKED else "")
                   if method == "hybrid" else f"{METHODS[method]} search")
        if st.toggle("Show the PDF page", key=f"pdf_{r['chunk_id']}"):
            show_pdf_page(f"{r['company_id']}_{r['year']}", r["page_start"], terms,
                          f"{r['company']} Annual Report {r['year']}, page {r['page_start']}")
