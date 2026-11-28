"""Ask the chat agent one question from the command line (the app uses agent.chat directly).

    python -m nordicpulse.agent.agent "Compare Vestas and Ørsted revenue in 2025 in EUR"
"""

from __future__ import annotations

import sys

from nordicpulse.agent.chat import Session, run_turn


def answer_question(question: str, client=None) -> str:
    """Answer one question with the chat agent; returns the answer text with [S#] citations
    followed by the list of cited sources."""
    from nordicpulse.agent.chat import cited_ids
    from nordicpulse.extraction.extractor import make_client

    session = Session()
    result = None
    for event in run_turn(client or make_client(), session, question):
        if event["type"] == "done":
            result = event["result"]
    lines = [result.text, ""]
    for sid in cited_ids(result.text):
        if sid in session.sources:
            s = session.sources[sid]
            lines.append(f"[{sid}] {s.company} {s.year}, p. {s.page_start}")
    return "\n".join(lines)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(answer_question(" ".join(sys.argv[1:]) or "What were Ørsted's Scope 1 emissions "
                                                    "in 2025?"))
