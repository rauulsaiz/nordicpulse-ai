"""Tests for the chat agent (nordicpulse.agent.chat) with a fake Anthropic client."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nordicpulse.agent import chat
from nordicpulse.agent.chat import (FOLLOWUP_TAG, Session, Source, cited_ids, figures_found,
                                    run_turn, split_followups, visible_text)


def test_followups_and_streaming_text() -> None:
    text = f"Revenue was 18,822 mEUR [S1].\n{FOLLOWUP_TAG} And EBIT? | And 2024? "
    body, followups = split_followups(text)
    assert body == "Revenue was 18,822 mEUR [S1]."
    assert followups == ["And EBIT?", "And 2024?"]
    # While the tag is still arriving it must not flash on screen.
    assert visible_text("Answer.\n<<follo") == "Answer.\n"
    assert visible_text(text).strip() == body


def test_cited_ids_and_figure_check() -> None:
    text = ("Scope 1 emissions were 184,732 tCO2e [S2], down from 733,299 [S2, S5]. "
            "That is 75 % lower [S9].")
    assert cited_ids(text) == ["S2", "S5", "S9"]
    src = Source("S2", "Ørsted", "orsted", 2025, 78, 78,
                 "Direct GHG emissions (scope 1) | 184,732 | 733,299 | (75 %)")
    assert figures_found(text, src) == ["184,732", "733,299"]
    other = Source("S9", "Ørsted", "orsted", 2025, 79, 79, "nothing relevant 2025")
    assert figures_found(text, other) == []  # 75 is not written there; years never count


def test_tool_definitions_come_from_the_mcp_server() -> None:
    names = {t["name"] for t in chat.tool_definitions()}
    assert {"search_filings", "read_pages", "convert_currency", "compare_values"} <= names
    assert all(t["input_schema"]["type"] == "object" for t in chat.tool_definitions())


def test_call_tool_registers_sources_and_reports_errors(monkeypatch) -> None:
    from nordicpulse.mcp_server import server

    hit = {"rank": 1, "score": 0.1, "chunk_id": "c1", "company": "Ørsted", "year": 2025,
           "page_start": 78, "page_end": 78, "chunk_type": "row", "section": "GHG",
           "text": "Direct GHG emissions (scope 1) — 2025: 184,732"}
    monkeypatch.setattr(server, "search_filings", lambda **kw: [dict(hit), dict(hit)])
    session = Session()
    out, err = chat.call_tool(session, "search_filings", {"query": "scope 1"})
    assert not err and [r["source_id"] for r in out] == ["S1", "S1"]  # same chunk, one id
    assert session.sources["S1"].company_id == "orsted"

    out, err = chat.call_tool(session, "read_pages", {"company": "Atlantis", "year": 2025,
                                                      "page_start": 1})
    assert err and "unknown company" in out
    out, err = chat.call_tool(session, "convert_currency", {"amount": 1})
    assert err and "bad arguments" in out


# ------------------------------------------------------------------ agent loop


class FakeStream:
    def __init__(self, message: SimpleNamespace, text: str) -> None:
        self.message, self.text_stream = message, [text[i:i + 5] for i in range(0, len(text), 5)]

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def get_final_message(self) -> SimpleNamespace:
        return self.message


class FakeClient:
    """Replays scripted turns; records the messages sent each time."""

    def __init__(self, turns: list[tuple[str, list, str]]) -> None:
        self.turns, self.sent = list(turns), []
        self.messages = SimpleNamespace(stream=self.stream)

    def stream(self, **kwargs) -> FakeStream:
        self.sent.append([dict(m) for m in kwargs["messages"]])
        stop, blocks, text = self.turns.pop(0)
        content = [SimpleNamespace(type="text", text=text)] if text else []
        content += blocks
        msg = SimpleNamespace(stop_reason=stop, content=content,
                              usage=SimpleNamespace(input_tokens=1000, output_tokens=100))
        return FakeStream(msg, text)


def tool_use(name: str, args: dict, id_: str = "tu1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input=args, id=id_)


def test_run_turn_tool_loop(monkeypatch) -> None:
    monkeypatch.setattr(chat, "call_tool", lambda session, name, args: (
        {"converted": 9813.76}, False))
    client = FakeClient([
        ("tool_use", [tool_use("convert_currency", {"amount": 73244, "from_currency": "DKK",
                                                    "to_currency": "EUR", "year": 2025})], ""),
        ("end_turn", [], f"About 9,814 million EUR.\n{FOLLOWUP_TAG} Vestas? | 2024?"),
    ])
    session = Session()
    events = list(run_turn(client, session, "Ørsted revenue in EUR?"))
    kinds = [e["type"] for e in events]
    assert "tool" in kinds and kinds[-1] == "done"
    result = events[-1]["result"]
    assert result.text == "About 9,814 million EUR."
    assert result.followups == ["Vestas?", "2024?"]
    assert result.tool_calls == 1 and result.calculations[0].tool == "convert_currency"
    assert result.input_tokens == 2000 and result.cost_usd == pytest.approx(0.0003)
    # user, assistant(tool_use), user(tool_result), assistant(answer)
    assert [m["role"] for m in session.messages] == ["user", "assistant", "user", "assistant"]
    assert session.messages[2]["content"][0]["tool_use_id"] == "tu1"
    # Streamed text never shows the follow-up tag.
    assert all(FOLLOWUP_TAG not in e["text"] for e in events if e["type"] == "text")


def test_run_turn_stops_after_max_rounds(monkeypatch) -> None:
    monkeypatch.setattr(chat, "MAX_TOOL_ROUNDS", 1)
    monkeypatch.setattr(chat, "call_tool", lambda *a: ([], False))
    loop = ("tool_use", [tool_use("search_filings", {"query": "x"})], "")
    events = list(run_turn(FakeClient([loop, loop]), Session(), "?"))
    assert "step limit" in events[-1]["result"].text
