import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
warnings.filterwarnings("ignore", category=FutureWarning)
fitz = pytest.importorskip("fitz")
import ingest_papers  # noqa: E402

PARAGRAPH = (
    "Agents keep a stream of memories and retrieve the ones that matter for the situation at hand. "
    "Retrieval weighs recency, importance and relevance, and the best-scoring memories are placed "
    "in the prompt so that the model can act consistently over a long time. "
)


def make_pdf(path: Path, pages: list[list[str]]) -> None:
    doc = fitz.open()
    for number, blocks in enumerate(pages, 1):
        page = doc.new_page()
        page.insert_text((72, 40), "Running Head of the Journal", fontsize=9)
        page.insert_text((72, 800), f"Page {number}", fontsize=9)
        y = 90
        for block in blocks:
            page.insert_textbox(fitz.Rect(72, y, 520, y + 150), block, fontsize=10)
            y += 160
    doc.save(path)


def test_passages_follow_paragraphs_sections_and_pages_and_drop_references(tmp_path):
    pdf = tmp_path / "p.pdf"
    make_pdf(
        pdf,
        [
            ["1 Introduction", PARAGRAPH * 2, PARAGRAPH],
            ["2 Memory", PARAGRAPH * 2, PARAGRAPH],
            ["3 Discussion", PARAGRAPH * 2, PARAGRAPH],
            [
                "References",
                "Smith, J. (2020). A paper about memory. Journal of Things, 3, 1-9.",
                "Lee, K. (2019). Another paper. arXiv:1901.00001.",
            ],
        ],
    )  # fmt: skip
    found = ingest_papers.passages(fitz.open(pdf))
    text = " ".join(p["text"] for p in found)
    assert "Running Head" not in text and "Page 2" not in text
    assert "Smith, J. (2020)" not in text and "Another paper" not in text
    assert {p["section"] for p in found} >= {"1 Introduction", "2 Memory", "3 Discussion"}
    assert all(60 <= len(p["text"].split()) <= 260 for p in found)
    assert found[0]["page"] == 1 and found[-1]["page_end"] == 3
    memory = [p for p in found if p["section"] == "2 Memory"]
    assert all(p["page"] == 2 for p in memory)


def test_paper_results_keep_only_papers_close_to_the_question():
    library_search = pytest.importorskip("library_search")
    searcher = library_search.Searcher.__new__(library_search.Searcher)
    hits = [
        (0.03, {"doc_id": "ai:a", "similarity": 0.86}),
        (0.02, {"doc_id": "ai:a", "similarity": 0.80}),
        (0.025, {"doc_id": "ai:b", "similarity": 0.70}),  # not about the question
    ]
    searcher.paper_hits = lambda query: hits
    searcher.result = lambda doc_id, hits, score, per_doc: {"id": doc_id}
    found = searcher.paper_results("q", papers=3, per_doc=2)
    assert [r["id"] for r in found] == ["ai:a"]
    everything = searcher.paper_results("q", papers=3, per_doc=2, min_similarity=0.0)
    assert [r["id"] for r in everything] == ["ai:a", "ai:b"]  # level off: closest regardless
    assert searcher.paper_results("q", papers=3, per_doc=2, min_similarity=0.9) == []


def test_chat_turn_searches_ai_papers_at_their_own_level(monkeypatch):
    import core

    seen = {}

    def fake_search(query, level="balanced", papers=3):
        seen["level"] = level
        return [
            {
                "id": "ai:a",
                "group": "paper",
                "cite": "(Park et al., 2023, p. 3)",
                "reference": "Park, J. (2023). Agents. arXiv.",
                "passages": [{"cite": "(Park et al., 2023, p. 3)", "text": "agents remember"}],
                "similarity": 0.9,
            }
        ]

    monkeypatch.setattr(core, "search_ai_papers", fake_search)
    monkeypatch.setattr(core, "save_session", lambda s: None)
    monkeypatch.setattr(core, "standalone_question", lambda q, s, m=core.MODEL: q)
    prompts = []
    monkeypatch.setattr(
        core,
        "stream_reply",
        lambda messages, model=core.MODEL: prompts.append(messages) or iter([("content", "ok")]),
    )
    session = core.new_session()
    list(
        core.chat_turn(
            session, "q?", use_memory=False, use_ai_papers=True, ai_papers_relevance="strict"
        )
    )
    saved = session["messages"][-1]
    assert seen["level"] == "strict"
    assert (
        saved["options"]["ai_papers"] is True and saved["options"]["ai_papers_filter"] == "strict"
    )
    assert saved["ai_papers"][0]["similarity"] == 0.9
    assert saved["sources"] == ["Park, J. (2023). Agents. arXiv."]
    assert (
        "AI research papers" in prompts[0][0]["content"]
        and "agents remember" in prompts[0][0]["content"]
    )


def test_library_search_floors_per_group_and_can_leave_a_group_out():
    library_search = pytest.importorskip("library_search")
    searcher = library_search.Searcher.__new__(library_search.Searcher)
    chunk = {"kind": "chunk", "page": 1, "page_end": 1, "text": "t"}
    hits = [
        (0.03, {**chunk, "doc_id": "elibrary:1.1", "similarity": 0.90}),
        (0.02, {**chunk, "doc_id": "elibrary:1.2", "similarity": 0.70}),
        (0.025, {**chunk, "doc_id": "ijcscl:a", "similarity": 0.85}),
        (0.01, {**chunk, "doc_id": "ijcscl:b", "similarity": 0.60}),
    ]
    searcher.refresh_references = lambda: None
    searcher.rank_items = lambda query: (hits, None)
    searcher.summary_by_doc = {}
    searcher.result = lambda doc_id, hits, score, per_doc: {"id": doc_id}

    def ids(**kwargs):
        return [(r["group"], r["id"]) for r in searcher.search("q", **kwargs)]

    assert ids() == [
        ("book", "elibrary:1.1"),
        ("book", "elibrary:1.2"),
        ("article", "ijcscl:a"),
        ("article", "ijcscl:b"),
    ]
    floor = {"book": 0.8, "article": 0.8}
    assert ids(min_similarity=floor) == [("book", "elibrary:1.1"), ("article", "ijcscl:a")]
    assert ids(books=0, min_similarity=floor) == [("article", "ijcscl:a")]
    assert ids(articles=0, min_similarity={"book": 0.95}) == []
