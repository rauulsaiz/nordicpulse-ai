"""Ask the reports: a chat agent (Claude + the MCP tools) that answers with cited sources."""

from __future__ import annotations

import os
import re

import streamlit as st

from nordicpulse.agent.chat import DEFAULT_MODEL, Session, cited_ids, figures_found, run_turn
from nordicpulse.app.data import chunk_body
from nordicpulse.app.ui import PAGE_EXPLORE, company_dot, get_retriever, md_safe, show_pdf_page

MAX_QUESTIONS = 30
MAX_OPEN_PDFS = 4  # source pages shown directly under an answer; the rest on demand
SUGGESTIONS = [
    "What were Ørsted's Scope 1 emissions in 2025?",
    "Compare Vestas and Ørsted revenue in 2025 in EUR",
    "How many employees did Novo Nordisk have at the end of 2025?",
    "Which company had the highest share of renewable energy in 2025?",
    "What was Vestas' EBIT margin in 2025?",
]


def api_key_available() -> bool:
    """Key from .env (local) or Streamlit secrets (hosted app)."""
    from dotenv import load_dotenv

    from nordicpulse.config import PROJECT_ROOT

    load_dotenv(PROJECT_ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        try:
            if "ANTHROPIC_API_KEY" in st.secrets:
                os.environ["ANTHROPIC_API_KEY"] = st.secrets["ANTHROPIC_API_KEY"]
        except Exception:  # noqa: BLE001 - no secrets file
            pass
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


@st.cache_resource
def client():
    from nordicpulse.extraction.extractor import make_client

    return make_client()


def state() -> tuple[Session, list[dict]]:
    if "chat_session" not in st.session_state:
        st.session_state.chat_session = Session()
        st.session_state.chat_log = []  # what the page shows, one dict per message
    return st.session_state.chat_session, st.session_state.chat_log


def ask(question: str) -> None:
    st.session_state.pending_question = question


def with_badges(text: str) -> str:
    """[S3] -> a small badge, so citations stand out from the prose."""
    return re.sub(r"\[(S\d+(?:\s*,\s*S\d+)*)\]",
                  lambda m: " " + " ".join(f":blue-badge[{s.strip()}]"
                                           for s in m.group(1).split(",")),
                  md_safe(text))


def render_sources(i: int, text: str, session: Session) -> None:
    ids = [s for s in cited_ids(text) if s in session.sources]
    if not ids:
        return
    st.markdown("**Sources**")
    for n, sid in enumerate(ids):
        src = session.sources[sid]
        figures = figures_found(text, src)
        pages = (f"p. {src.page_start}" if src.page_start == src.page_end
                 else f"pp. {src.page_start}–{src.page_end}")
        with st.container(border=True):
            info, pdf = st.columns([3, 2], gap="medium")
            with info:
                info.markdown(f":blue-badge[{sid}] {company_dot(src.company_id)} "
                              f"**{src.company} {src.year} · {pages}**",
                              unsafe_allow_html=True)
                if src.section:
                    st.caption(f"Section: {src.section}")
                if figures:
                    st.badge("Figure found in the source", icon=":material/check:",
                             color="green", help="The figures cited from this source ("
                             + ", ".join(figures) + ") appear in its text.")
                body = chunk_body(src.text) if src.chunk_type != "page" else src.text
                if src.chunk_type == "row":
                    st.markdown(f"**{md_safe(body)}**")
                elif len(body) > 700:
                    with st.expander(md_safe(body[:220].replace("\n", " ")) + " …"):
                        st.text(body)
                else:
                    st.text(body)
            with pdf:
                # The first pages open directly; more would make every answer slow.
                if n < MAX_OPEN_PDFS or st.toggle("Show the PDF page", key=f"pdf_{i}_{sid}"):
                    show_pdf_page(src.report_id, src.page_start, tuple(figures),
                                  f"{src.company} Annual Report {src.year}, "
                                  f"page {src.page_start}")


def render_calculations(calcs: list) -> None:
    if not calcs:
        return
    with st.expander(f"Calculations ({len(calcs)}) — done by tools, not by the model"):
        for c in calcs:
            st.markdown(f"`{c.tool}`")
            left, right = st.columns(2)
            left.caption("Input")
            left.json(c.input, expanded=False)
            right.caption("Result")
            right.json(c.output, expanded=False)


def render_answer(i: int, entry: dict, session: Session, last: bool) -> None:
    st.markdown(with_badges(entry["text"]))
    render_sources(i, entry["text"], session)
    render_calculations(entry["calculations"])
    if entry.get("steps"):
        with st.expander(f"How it was found ({len(entry['steps'])} tool calls)"):
            for step in entry["steps"]:
                st.markdown(f"- {md_safe(step)}")
    meta = f"{DEFAULT_MODEL} · {entry['tool_calls']} tool calls"
    if entry.get("cost") is not None:
        meta += f" · ${entry['cost']:.4f}"
    st.caption(meta)
    if last and entry["followups"]:
        cols = st.columns(len(entry["followups"]))
        for col, q in zip(cols, entry["followups"]):
            col.button(q, key=f"fu_{i}_{q}", on_click=ask, args=(q,), width="stretch")


# ------------------------------------------------------------------ page

st.title("💬 Ask the reports")
st.caption("Ask in English about Novo Nordisk, Ørsted and Vestas (annual reports 2024 and "
           "2025). Claude searches the reports with the project's tools and cites the page "
           "of every figure. Currency conversions and comparisons are calculated by code.")

if not api_key_available():
    st.info("The chat needs an Anthropic API key (`ANTHROPIC_API_KEY` in `.env`, or in the "
            "app's secrets when hosted). Meanwhile you can explore the raw search results.")
    st.page_link(PAGE_EXPLORE, label="Explore passages", icon=":material/search:")
    st.stop()

session, log = state()
with st.sidebar:
    if log and st.button("New conversation", icon=":material/refresh:", width="stretch"):
        st.session_state.pop("chat_session")
        st.session_state.pop("chat_log")
        st.rerun()

for i, entry in enumerate(log):
    with st.chat_message(entry["role"]):
        if entry["role"] == "user":
            st.markdown(md_safe(entry["text"]))
        else:
            render_answer(i, entry, session, last=i == len(log) - 1)

n_questions = sum(e["role"] == "user" for e in log)
if not log:
    st.markdown("**Try one of these:**")
    for q in SUGGESTIONS:
        st.button(q, key=f"sug_{q}", on_click=ask, args=(q,), icon=":material/chat:")

typed = st.chat_input("Ask a question in English …",
                      disabled=n_questions >= MAX_QUESTIONS)
question = typed or st.session_state.pop("pending_question", None)
if n_questions >= MAX_QUESTIONS:
    st.caption(f"Limit of {MAX_QUESTIONS} questions per conversation reached — "
               "start a new conversation in the sidebar.")

if question:
    log.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(md_safe(question))
    with st.chat_message("assistant"):
        # The agent uses the MCP server's tools; share the app's cached retriever.
        from nordicpulse.mcp_server import server as mcp_server

        mcp_server._retriever = get_retriever()
        status = st.status("Researching the reports …", expanded=False)
        placeholder = st.empty()
        steps: list[str] = []
        result = None
        n_messages = len(session.messages)
        try:
            for event in run_turn(client(), session, question):
                if event["type"] == "text":
                    placeholder.markdown(md_safe(event["text"]) + " ▌")
                elif event["type"] == "tool":
                    steps.append(event["label"])
                    status.update(label=event["label"] + " …")
                    status.write(event["label"])
                    placeholder.empty()  # text before a tool call is only a preamble
                elif event["type"] == "tool_error":
                    steps.append(f"{event['label']} — error: {event['error']}")
                elif event["type"] == "done":
                    result = event["result"]
        except Exception as exc:  # noqa: BLE001 - API/network problems
            status.update(label="Something went wrong", state="error")
            st.error(f"The request failed: {type(exc).__name__}: {exc}")
            log.pop()
            del session.messages[n_messages:]  # no dangling tool calls in the history
            st.stop()
        status.update(label=f"Done · {len(steps)} tool calls", state="complete")
        placeholder.empty()
    log.append({"role": "assistant", "text": result.text, "followups": result.followups,
                "calculations": result.calculations, "steps": steps,
                "tool_calls": result.tool_calls, "cost": result.cost_usd})
    st.rerun()
