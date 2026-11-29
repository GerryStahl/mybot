import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import paper_search  # noqa: E402


def _result(title, year, source="OpenAlex", authors=("Gerry Stahl",)):
    return {
        "source": source,
        "title": title,
        "authors": list(authors),
        "year": year,
        "venue": "J. of Tests",
        "url": "https://doi.org/10.1/x",
        "doi": None,
        "open_access_url": None,
        "abstract": "",
        "cited_by": None,
        "type": "",
    }


def test_abstract_is_rebuilt_in_word_order_and_truncated():
    index = {"groups": [1], "Learning": [0], "think": [2]}
    assert paper_search.abstract_text(index) == "Learning groups think"
    assert paper_search.abstract_text(index, limit=10).endswith("…")
    assert paper_search.abstract_text(None) == ""


def test_citation_and_reference_formats():
    assert paper_search.in_text_citation(["Gerry Stahl"], 2006) == "(Stahl, 2006)"
    assert (
        paper_search.in_text_citation(["Gerry Stahl", "Heisawn Jeong"], 2020)
        == "(Stahl & Jeong, 2020)"
    )
    assert paper_search.in_text_citation(["A B", "C D", "E F"], None) == "(B et al., n.d.)"
    ref = paper_search.reference(_result("Group cognition.", 2006, authors=("Gerry Stahl",)))
    assert ref == "Stahl, G. (2006). Group cognition. J. of Tests. https://doi.org/10.1/x"
    eric = _result("T", 2002, authors=("Daradoumis, T.", "Marques, J. M."))
    assert paper_search.reference(eric).startswith("Daradoumis, T., & Marques, J. M. (2002).")


def test_citation_without_authors_uses_short_title():
    assert (
        paper_search.in_text_citation([], 2026, "A long title with many words in it")
        == '("A long title with many…", 2026)'
    )
    ref = paper_search.reference(_result("Cut off title ...", 2026, authors=()))
    assert ref == "Cut off title (2026). J. of Tests. https://doi.org/10.1/x"


def test_site_results_keep_only_that_site_and_read_year_from_arxiv_id(monkeypatch):
    raw = [
        {
            "title": "PDF Good paper - arXiv",
            "url": "https://arxiv.org/abs/2605.00370",
            "content": "x",
        },
        {"title": "Elsewhere", "url": "https://example.com/a", "content": "y"},
    ]
    monkeypatch.setattr(paper_search, "searxng", lambda q, n, **kw: raw)
    results = paper_search._arxiv("q", 3)
    assert [(r["title"], r["year"], r["source"]) for r in results] == [
        ("Good paper", 2026, "arXiv")
    ]


def _sources(monkeypatch, **fns):
    for name in ("_openalex", "_eric", "_science", "_jstor", "_arxiv"):
        monkeypatch.setattr(paper_search, name, fns.get(name, lambda q, n: []))


def test_search_merges_sources_removes_duplicates_and_reports_failures(monkeypatch):
    def broken(q, n):
        raise ConnectionError("down")

    _sources(
        monkeypatch,
        _openalex=lambda q, n: [_result("Same Title", 2005), _result("Other", 2001)],
        _eric=lambda q, n: [_result("same title!", 2005, "ERIC"), _result("New", 1999, "ERIC")],
        _jstor=broken,
    )
    results, failed = paper_search.search_papers("q")
    assert [r["title"] for r in results] == ["Same Title", "Other", "New"]
    assert failed == ["JSTOR"]
    assert results[0]["cite"] == "(Stahl, 2005)" and results[0]["reference"]


def test_search_raises_only_when_every_source_fails(monkeypatch):
    def broken(q, n):
        raise ConnectionError("down")

    _sources(
        monkeypatch, **{n: broken for n in ("_openalex", "_eric", "_science", "_jstor", "_arxiv")}
    )
    with pytest.raises(ConnectionError):
        paper_search.search_papers("q")


def test_garbled_jstor_titles_are_replaced_by_the_snippet(monkeypatch):
    raw = [
        {
            "title": "$01.- 234||amp;)55.6)*.',)-$)-$",
            "url": "https://www.jstor.org/stable/1",
            "content": "A real abstract about groups.",
        },
    ]
    monkeypatch.setattr(paper_search, "searxng", lambda q, n, **kw: raw)
    (result,) = paper_search._jstor("q", 3)
    assert result["title"] == "A real abstract about groups."
