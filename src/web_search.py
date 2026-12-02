"""General web search for MYbot through a local SearXNG metasearch server.

SearXNG (installed in searxng/ of this project, started with scripts/start_searxng.sh)
forwards the query to public search engines and returns titles, URLs and snippets as JSON. Only the
query leaves this computer, and SearXNG strips identifying details. Set SEARXNG_URL to use another
address.
"""

import os

import httpx

SEARXNG_URL = os.environ.get("SEARXNG_URL", "http://127.0.0.1:8888")
TIMEOUT = 20
SNIPPET_CHARS = 400
NOT_RUNNING = "SearXNG is not running. Start it with scripts/start_searxng.sh"


def searxng(query: str, limit: int, **params: str) -> list[dict]:
    """Raw SearXNG results (engine-specific fields included), best first."""
    try:
        response = httpx.get(
            f"{SEARXNG_URL}/search",
            params={"q": query, "format": "json", **params},
            timeout=TIMEOUT,
        )
    except httpx.ConnectError as error:
        raise ConnectionError(NOT_RUNNING) from error
    response.raise_for_status()
    return response.json()["results"][:limit]


def shorten(text: str, limit: int = SNIPPET_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def clean_title(title: str, content: str = "") -> str:
    """Some sites (JSTOR) come back with a garbage title; use the start of the snippet instead."""
    title = " ".join(title.split())
    if title and sum(c.isalpha() or c.isspace() for c in title) < 0.6 * len(title):
        return shorten(content, 100) or title
    return title or "(untitled)"


def search_web(query: str, limit: int = 6) -> list[dict]:
    """General web results: title, url, snippet."""
    return [
        {
            "title": clean_title(r.get("title", ""), r.get("content", "")),
            "url": r["url"],
            "snippet": shorten(r.get("content")),
        }
        for r in searxng(query, limit, categories="general")
    ]
