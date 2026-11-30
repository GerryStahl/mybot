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
    assert searcher.paper_results("q", papers=3, per_doc=2) == [{"id": "ai:a", "group": "paper"}]
