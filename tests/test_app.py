"""Smoke tests for the Streamlit app: every page renders without an exception.

Uses Streamlit's AppTest (no browser). The search test needs the real index, so it is
skipped when the index has not been built.
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from nordicpulse.app.data import chunk_body, highlight_terms, load_extractions  # noqa: E402
from nordicpulse.config import INDEXES_DIR, PROJECT_ROOT  # noqa: E402

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")


def run_page(url_path: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    if url_path:
        at.switch_page(url_path)
        at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_overview_page() -> None:
    at = run_page()
    assert at.title[0].value == "NordicPulse AI"
    assert len(at.metric) == 5


@pytest.mark.parametrize("page", ["views/compare.py", "views/how_it_works.py",
                                  "views/search.py"])
def test_other_pages(page: str) -> None:
    run_page(page)


@pytest.mark.skipif(not (INDEXES_DIR / "docling" / "meta.json").exists(),
                    reason="search index not built")
def test_search_page_with_query() -> None:
    at = run_page("views/search.py")
    at.text_input[0].input("Scope 1 greenhouse gas emissions").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Ørsted" in m.value or "Vestas" in m.value or "Novo" in m.value
               for m in at.markdown)


def test_helpers(tmp_path: Path) -> None:
    assert chunk_body("Vestas · Annual Report 2025 · X\n\n| a |") == "| a |"
    assert chunk_body("plain text") == "plain text"
    assert highlight_terms("What were the Scope 1 emissions of Ørsted?") == [
        "Scope", "emissions", "Ørsted"]
    assert load_extractions(tmp_path).empty


def test_load_eval_results(tmp_path: Path) -> None:
    import pandas as pd

    from nordicpulse.app.data import load_eval_results

    assert load_eval_results(tmp_path) == {}
    pd.DataFrame([{"source": "docling", "method": "hybrid", "hit@1": 0.5}]).to_csv(
        tmp_path / "retrieval_summary.csv", index=False)
    res = load_eval_results(tmp_path)
    assert list(res) == ["retrieval"] and res["retrieval"]["hit@1"].iloc[0] == 0.5
