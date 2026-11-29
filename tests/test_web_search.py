import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import web_search  # noqa: E402


def test_search_web_returns_title_url_and_short_snippet(monkeypatch):
    raw = [{"title": "T", "url": "https://x.org", "content": "word " * 200}]
    monkeypatch.setattr(web_search, "searxng", lambda q, n, **kw: raw)
    (result,) = web_search.search_web("q")
    assert result["title"] == "T" and result["url"] == "https://x.org"
    assert len(result["snippet"]) <= web_search.SNIPPET_CHARS + 2 and result["snippet"].endswith(
        "…"
    )


def test_searxng_not_running_gives_a_helpful_error(monkeypatch):
    def refuse(*args, **kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(web_search.httpx, "get", refuse)
    with pytest.raises(ConnectionError, match="start_searxng.sh"):
        web_search.searxng("q", 3)


def test_garbage_titles_are_replaced_by_the_snippet():
    assert (
        web_search.clean_title("$01.- 234||amp;)55.6)*.'", "A real abstract.") == "A real abstract."
    )
    assert web_search.clean_title("  A  good   title ", "x") == "A good title"
    assert web_search.clean_title("", "") == "(untitled)"
