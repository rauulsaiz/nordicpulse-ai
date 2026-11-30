"""Chat agent over the annual reports: Claude + the MCP server's tools, with citations.

The agent gets the same tools as the MCP server (search_filings, read_pages,
convert_currency, compare_values, ...): their JSON schemas and descriptions are read from
the server itself, and the calls go to the same Python functions. So the chat in the app
and an external MCP client (Claude Code, Claude Desktop) behave the same way.

Citations: every passage or page a tool returns gets a short source id ("S1", "S2", ...).
The model cites them inline ("184,732 tCO2e [S3]"); the app shows a card per cited source
and checks deterministically whether the figures of the citing sentence occur in the
source text. Calculations (currency conversion, comparisons, ratios) are logged so the app
can show how a number that is *not* in any report was obtained.

``run_turn`` is a generator of events, so the UI can stream the answer and show each tool
call while it happens; it has no Streamlit dependency.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterator

from nordicpulse.extraction.extractor import DEFAULT_MODEL, cost_usd, numbers_in, value_in_text

MAX_TOOL_ROUNDS = 8
MAX_TOKENS = 4096
EFFORT = "medium"
FOLLOWUP_TAG = "<<followups>>"

# Tools that turn numbers into other numbers: logged as "calculations".
CALC_TOOLS = {"convert_currency", "compare_values", "calculate_financial_ratio",
              "normalize_kpi_value"}

CHAT_RULES = f"""
You are the NordicPulse assistant in a web app. Answer questions about these six annual
reports using the tools; never answer figures from memory.

Language: answer only questions written in English. If the question is in another
language, reply in one short English sentence asking the user to ask in English, and do
not call any tool.

Citations: every passage and page returned by a tool has a "source_id" such as "S3".
Put the source id in square brackets right after each figure or claim taken from it,
e.g. "Scope 1 emissions were 184,732 tCO2e [S3]". Only cite ids you received. Copy figures
exactly as the source writes them, with their unit. For converted or compared values say
that they were calculated with the tool (they have no source id).

Style: start with the direct answer in one or two sentences, then any useful context
(prior year, definition, caveats such as restated figures) in a few short bullets. Be
concise. If the reports do not contain the answer, say so plainly.

At the very end, on its own line, write {FOLLOWUP_TAG} followed by two or three short
follow-up questions the user could ask next, separated by " | ". Nothing after them.
"""


# ------------------------------------------------------------------ tools


def _server() -> Any:
    from nordicpulse.mcp_server import server

    return server


@lru_cache(maxsize=1)
def tool_definitions() -> tuple[dict[str, Any], ...]:
    """Claude tool definitions built from the MCP server's tool list."""
    tools = asyncio.run(_server().server.list_tools())
    return tuple({"name": t.name, "description": t.description or "",
                  "input_schema": t.input_schema} for t in tools)


def system_prompt() -> str:
    return _server().INSTRUCTIONS + "\n" + CHAT_RULES


@dataclass
class Source:
    """A passage (search hit) or a full page (read_pages) the model can cite."""

    source_id: str
    company: str
    company_id: str
    year: int
    page_start: int
    page_end: int
    text: str
    section: str = ""
    chunk_type: str = "page"  # "text" | "table" | "row" | "page"

    @property
    def report_id(self) -> str:
        return f"{self.company_id}_{self.year}"


@dataclass
class Calculation:
    tool: str
    input: dict[str, Any]
    output: Any


@dataclass
class Session:
    """Conversation state kept by the UI between questions."""

    messages: list[dict[str, Any]] = field(default_factory=list)  # API format
    sources: dict[str, Source] = field(default_factory=dict)
    _by_key: dict[str, str] = field(default_factory=dict)  # chunk id / page key -> source id

    def add_source(self, key: str, **fields: Any) -> str:
        if key not in self._by_key:
            sid = f"S{len(self.sources) + 1}"
            self._by_key[key] = sid
            self.sources[sid] = Source(source_id=sid, **fields)
        return self._by_key[key]


def call_tool(session: Session, name: str, args: dict[str, Any]) -> tuple[Any, bool]:
    """Run one tool; returns (result for the model, is_error). Search hits and pages are
    registered as citable sources and get a ``source_id``."""
    srv = _server()
    fn = getattr(srv, name, None)
    if fn is None or name not in {t["name"] for t in tool_definitions()}:
        return f"unknown tool {name!r}", True
    try:
        result = fn(**args)
    except TypeError as exc:  # wrong or missing arguments
        return f"bad arguments for {name}: {exc}", True
    except Exception as exc:  # noqa: BLE001 - ToolError and expected user errors
        return str(exc), True

    if name == "search_filings":
        for r in result:
            cid = srv.resolve_company(r["company"])
            r["source_id"] = session.add_source(
                r["chunk_id"], company=r["company"], company_id=cid, year=r["year"],
                page_start=r["page_start"], page_end=r["page_end"], text=r["text"],
                section=r["section"] or "", chunk_type=r["chunk_type"])
            r.pop("score", None)
    elif name == "read_pages":
        cid = srv.resolve_company(args["company"])
        company = next(i.company for i in srv.report_infos().values() if i.company_id == cid)
        for p in result:
            p["source_id"] = session.add_source(
                f"{cid}_{args['year']}_p{p['page']}", company=company, company_id=cid,
                year=int(args["year"]), page_start=p["page"], page_end=p["page"],
                text=p["text"])
    return result, False


# ------------------------------------------------------------------ answer helpers


_CITE_RE = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")
_SENTENCE_RE = re.compile(r"[^.\n]*(?:\.(?!\d)|\n|$)")
_NUMBER_TOKEN_RE = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?")


def split_followups(text: str) -> tuple[str, list[str]]:
    """Answer text without the follow-up line, and the follow-up questions."""
    body, _, tail = text.partition(FOLLOWUP_TAG)
    questions = [q.strip(" -•*\n") for q in tail.split("|")] if tail else []
    return body.rstrip(), [q for q in questions if q][:3]


def visible_text(text: str) -> str:
    """What to show while streaming: everything before the follow-up tag (also while the
    tag itself is still arriving)."""
    body = text.split(FOLLOWUP_TAG)[0]
    for i in range(len(FOLLOWUP_TAG) - 1, 0, -1):
        if body.endswith(FOLLOWUP_TAG[:i]):
            return body[:-i]
    return body


def cited_ids(text: str) -> list[str]:
    """Source ids cited in the answer, in order of first appearance."""
    out: list[str] = []
    for m in _CITE_RE.finditer(text):
        for sid in re.split(r"\s*,\s*", m.group(1)):
            if sid not in out:
                out.append(sid)
    return out


def _is_year(v: float) -> bool:
    return v.is_integer() and 1990 <= v <= 2100


def figures_found(text: str, source: Source) -> list[str]:
    """Figures from the sentences that cite ``source`` that are written in the source
    text, as written in the answer (used for the check mark and PDF highlights)."""
    found: list[str] = []
    for sentence in _SENTENCE_RE.findall(text):
        if f"{source.source_id}]" not in sentence and f"{source.source_id}," not in sentence:
            continue
        clean = _CITE_RE.sub("", sentence)
        for token in _NUMBER_TOKEN_RE.findall(clean):
            values = numbers_in(token)
            if not values or _is_year(values[0]) or abs(values[0]) < 10:
                continue  # years and small numbers ("2 reports") prove nothing
            if value_in_text(values[0], source.text) and token.strip("()") not in found:
                found.append(token.strip("()"))
    return found


# ------------------------------------------------------------------ agent loop


@dataclass
class TurnResult:
    text: str = ""
    followups: list[str] = field(default_factory=list)
    calculations: list[Calculation] = field(default_factory=list)
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    stop: str = ""

    @property
    def cost_usd(self) -> float | None:
        return cost_usd(DEFAULT_MODEL, self.input_tokens, self.output_tokens)


def _tool_label(name: str, args: dict[str, Any]) -> str:
    """Short human description of a tool call, for the progress panel."""
    if name == "search_filings":
        where = " ".join(str(x) for x in (args.get("company"), args.get("year")) if x)
        return f"Searching{' ' + where if where else ''}: “{args.get('query', '')}”"
    if name == "read_pages":
        pages = args.get("page_start")
        if args.get("page_end") and args["page_end"] != pages:
            pages = f"{pages}–{args['page_end']}"
        return f"Reading {args.get('company')} {args.get('year')}, page {pages}"
    if name == "convert_currency":
        return (f"Converting {args.get('amount')} {args.get('from_currency')} → "
                f"{args.get('to_currency')} ({args.get('year')} ECB rate)")
    if name == "compare_values":
        return f"Comparing {', '.join(args.get('values', {}))}"
    if name == "calculate_financial_ratio":
        return f"Calculating {args.get('ratio')}"
    if name == "normalize_kpi_value":
        return f"Normalizing {args.get('kpi')} ({args.get('value')} {args.get('unit')})"
    return name.replace("_", " ").capitalize()


def run_turn(client: Any, session: Session, question: str,
             model: str = DEFAULT_MODEL) -> Iterator[dict[str, Any]]:
    """Answer one question. Yields events:

    {"type": "text", "text": <answer so far, visible part>}
    {"type": "tool", "label": str, "name": str, "input": dict}
    {"type": "tool_error", "label": str, "error": str}
    {"type": "done", "result": TurnResult}
    """
    session.messages.append({"role": "user", "content": question})
    result = TurnResult()
    for _ in range(MAX_TOOL_ROUNDS + 1):
        text = ""
        with client.messages.stream(
                model=model, max_tokens=MAX_TOKENS, system=system_prompt(),
                tools=list(tool_definitions()), messages=session.messages,
                output_config={"effort": EFFORT}) as stream:
            for delta in stream.text_stream:
                text += delta
                yield {"type": "text", "text": visible_text(text)}
            message = stream.get_final_message()

        result.input_tokens += message.usage.input_tokens
        result.output_tokens += message.usage.output_tokens
        # Full content (thinking blocks included) goes back unchanged.
        session.messages.append({"role": "assistant", "content": message.content})
        result.stop = message.stop_reason or ""

        if message.stop_reason == "refusal":
            result.text = "The model declined to answer this question."
            break
        if message.stop_reason != "tool_use":
            result.text, result.followups = split_followups(text)
            if message.stop_reason == "max_tokens":
                result.text += "\n\n*(Answer cut off: it reached the length limit.)*"
            break

        tool_results = []
        for block in message.content:
            if block.type != "tool_use":
                continue
            args = dict(block.input or {})
            label = _tool_label(block.name, args)
            yield {"type": "tool", "label": label, "name": block.name, "input": args}
            output, is_error = call_tool(session, block.name, args)
            result.tool_calls += 1
            if is_error:
                yield {"type": "tool_error", "label": label, "error": str(output)}
            elif block.name in CALC_TOOLS:
                result.calculations.append(Calculation(block.name, args, output))
            tool_results.append({
                "type": "tool_result", "tool_use_id": block.id, "is_error": is_error,
                "content": output if isinstance(output, str)
                else json.dumps(output, ensure_ascii=False, default=str)})
        # All results of one assistant turn go back in a single user message.
        session.messages.append({"role": "user", "content": tool_results})
    else:
        result.text = ("I could not finish the research within the step limit. "
                       "Try a more specific question (company, year, KPI).")
    yield {"type": "done", "result": result}
