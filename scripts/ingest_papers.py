"""Index the PDFs listed in data/papers/catalog.csv for MYbot's RAG search.

For every file marked include=yes the script
  1. reads the text page by page (PyMuPDF), dropping running headers, footers, page numbers and the
     reference list, and joining words hyphenated at line ends;
  2. cuts it into passages along the document's own structure: paragraphs are kept whole and
     gathered up to about 170 words, a new section heading starts a new passage, and an overlong
     paragraph is split at sentence ends. Every passage records the PDF pages it covers and the
     section heading it is under;
  3. embeds the passages (intfloat/e5-base-v2, the same model as the e-library index) and builds a
     BM25 index, in data/library/papers/ (git-ignored, rebuildable).
Page numbers are PDF pages (1 = first page of the file); for a book whose printed numbers differ,
put the number of front-matter pages in the `page_offset` column of catalog.csv: those pages are
skipped and the rest are numbered as in print. Titles and references come from the
shared table ~/AI/elibrary/references/documents.csv, so correcting a reference needs no re-indexing.
Papers whose file has not changed are not embedded again.

Usage: .venv/bin/python scripts/ingest_papers.py [--rebuild]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import unicodedata
import warnings
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore", category=FutureWarning)
import bm25s  # noqa: E402
import fitz  # noqa: E402  (PyMuPDF)
import numpy as np  # noqa: E402
import Stemmer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAPERS = ROOT / "data" / "papers"
OUT = ROOT / "data" / "library" / "papers"
DOCUMENTS = ROOT.parent / "elibrary" / "references" / "documents.csv"
MODEL_NAME = "intfloat/e5-base-v2"
PASSAGE_PREFIX = "passage: "
TARGET_WORDS, MAX_WORDS, MIN_WORDS = 170, 260, 40
REFERENCE_HEADING = re.compile(r"^(?:\d+\.?\s*)?(references|bibliography|works cited)$", re.I)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(\[])")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\xad", "")
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", text)  # hyphenated at a line end
    return re.sub(r"\s+", " ", text).strip()


def signature(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower())


def read_blocks(pdf: fitz.Document) -> list[list[str]]:
    """Text blocks of every page in reading order, without running heads and footers."""
    pages, edge = [], []  # edge: which blocks lie in the top or bottom margin
    for page in pdf:
        found = [b for b in page.get_text("blocks", sort=True) if b[6] == 0 and b[4].strip()]
        height = page.rect.height
        pages.append([clean(b[4]) for b in found])
        edge.append([b[3] < 0.1 * height or b[1] > 0.9 * height for b in found])
    seen: Counter = Counter()
    seen_edge: Counter = Counter()
    for blocks, margins in zip(pages, edge):
        seen.update({signature(b) for b in blocks if len(b) < 140})
        seen_edge.update({signature(b) for b, m in zip(blocks, margins) if m and len(b) < 140})
    limit = max(
        3, int(0.35 * len(pdf))
    )  # everywhere; or 3 times in a margin (chapter running heads)
    return [
        [
            b
            for b, margin in zip(blocks, margins)
            if not (
                len(b) < 140
                and (seen[signature(b)] >= limit or (margin and seen_edge[signature(b)] >= 3))
            )
            and not re.fullmatch(r"[\d\s/.,|–-]*", b)
            and not re.fullmatch(r"https?://\S+(\s+\d+/\d+)?", b)
        ]
        for blocks, margins in zip(pages, edge)
    ]


def is_heading(block: str) -> bool:
    if not 0 < len(block.split()) <= 12:
        return False
    if re.match(r"\d+(\.\d+)*\.?\s+[A-Z]", block):
        return True
    return block[0].isupper() and not re.search(r"[.!?:;,]$", block)


def looks_like_reference(block: str) -> bool:
    return bool(re.search(r"\b(19|20)\d\d\b|arXiv|doi|https?://", block)) or len(block.split()) < 30


def paragraphs(pages: list[list[str]]) -> list[dict]:
    """(text, page, heading?) for the body of the document, the reference list left out."""
    out, in_references = [], False
    for number, blocks in enumerate(pages, 1):
        for block in blocks:
            if REFERENCE_HEADING.match(block) and number > 0.3 * len(pages):
                in_references = True
                continue
            if in_references:
                if re.match(r"appendix\b", block, re.I) or not looks_like_reference(block):
                    in_references = False
                else:
                    continue
            out.append({"text": block, "page": number, "heading": is_heading(block)})
    return out


def split_long(paragraph: dict) -> list[dict]:
    if len(paragraph["text"].split()) <= MAX_WORDS:
        return [paragraph]
    parts, current = [], []
    for sentence in SENTENCE_END.split(paragraph["text"]):
        current.append(sentence)
        if sum(len(s.split()) for s in current) >= TARGET_WORDS:
            parts.append(" ".join(current))
            current = []
    if current:
        parts.append(" ".join(current))
    return [{**paragraph, "text": p} for p in parts]


def passages(pdf: fitz.Document, offset: int = 0) -> list[dict]:
    """Passages of a PDF. With `offset`, the first `offset` pages (front matter) are skipped and
    page numbers count from the next page, as in the print edition."""
    items, current, words, section = [], [], 0, ""

    def flush() -> None:
        nonlocal current, words
        if current:
            items.append(
                {
                    "page": current[0]["page"],
                    "page_end": current[-1]["page"],
                    "section": current[0]["section"],
                    "text": " ".join(p["text"] for p in current),
                }
            )
        current, words = [], 0

    pages = read_blocks(pdf)[offset:]
    for paragraph in (q for p in paragraphs(pages) for q in split_long(p)):
        if paragraph["heading"]:
            if words >= MIN_WORDS:
                flush()
            section = paragraph["text"]
        paragraph = {**paragraph, "section": section}
        current.append(paragraph)
        words += len(paragraph["text"].split())
        if words >= TARGET_WORDS and not paragraph["heading"]:
            flush()
    if words >= MIN_WORDS or not items:
        flush()
    elif current and items:  # a short tail joins the passage before it
        items[-1]["text"] += " " + " ".join(p["text"] for p in current)
        items[-1]["page_end"] = current[-1]["page"]

    def numeric(text: str) -> float:
        tokens = text.split()
        return sum(any(c.isdigit() for c in t) for t in tokens) / max(len(tokens), 1)

    def prose(text: str) -> bool:  # menus and footers of saved web pages have almost no sentences
        return len(re.findall(r"[.!?](?:\s|$)", text)) >= len(text.split()) / 60

    return [
        i
        for i in items
        if len(i["text"].split()) >= 25 and numeric(i["text"]) <= 0.3 and prose(i["text"])
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true", help="embed everything again")
    args = parser.parse_args()
    with (PAPERS / "catalog.csv").open(encoding="utf-8-sig", newline="") as f:
        chosen = [r for r in csv.DictReader(f) if r["include"].strip().lower() == "yes"]
    with DOCUMENTS.open(encoding="utf-8-sig", newline="") as f:
        titles = {r["id"]: r["title"] for r in csv.DictReader(f)}
    missing = [r["id"] for r in chosen if r["id"] not in titles]
    if missing:
        raise SystemExit(f"Not in documents.csv: {missing[:5]}. Run scripts/catalog_papers.py.")

    OUT.mkdir(parents=True, exist_ok=True)
    state_file = OUT / "docs.json"
    old_state = (
        json.loads(state_file.read_text()) if state_file.exists() and not args.rebuild else {}
    )
    old_items = (
        [json.loads(line) for line in (OUT / "items.jsonl").open(encoding="utf-8")]
        if old_state
        else []
    )
    old_vectors = np.load(OUT / "vectors.npy") if old_state else np.zeros((0, 768), "float32")

    items, vectors, state, fresh = [], [], {}, []
    for row in chosen:
        path = PAPERS / row["file"]
        digest = hashlib.sha1(path.read_bytes()).hexdigest()
        if old_state.get(row["id"], {}).get("sha1") == digest:
            keep = [n for n, i in enumerate(old_items) if i["doc_id"] == row["id"]]
            items += [old_items[n] for n in keep]
            vectors.append(old_vectors[keep])
            state[row["id"]] = old_state[row["id"]]
            continue
        pdf = fitz.open(path)
        found = passages(pdf, int(row.get("page_offset") or 0))
        words = sum(len(p["text"].split()) for p in found)
        state[row["id"]] = {
            "file": row["file"],
            "sha1": digest,
            "pages": len(pdf),
            "passages": len(found),
            "words": words,
        }
        print(f"{row['id'][:58]:58} {len(pdf):4} pages {len(found):4} passages {words:7} words")
        if len(found) < len(pdf) / 2:
            print("   WARNING: little text found; is this a scanned PDF?")
        for p in found:
            fresh.append({"doc_id": row["id"], "kind": "chunk", **p})

    if fresh:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_NAME)
        texts = [
            f"{PASSAGE_PREFIX}{titles[i['doc_id']]}. {i['section']}. {i['text']}" for i in fresh
        ]
        vectors.append(
            model.encode(
                texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True
            ).astype("float32")
        )
        items += fresh
    if not items:
        raise SystemExit("Nothing to index.")
    items = [{"n": n, **{k: v for k, v in i.items() if k != "n"}} for n, i in enumerate(items)]
    matrix = np.vstack(vectors)
    assert len(items) == len(matrix)

    stemmer = Stemmer.Stemmer("english")
    tokens = bm25s.tokenize(
        [i["text"] for i in items], stopwords="en", stemmer=stemmer, show_progress=False
    )
    bm25 = bm25s.BM25()
    bm25.index(tokens, show_progress=False)
    bm25.save(str(OUT / "bm25"))
    np.save(OUT / "vectors.npy", matrix)
    with (OUT / "items.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
    print(f"{len(items)} passages from {len(state)} documents in {OUT}")


if __name__ == "__main__":
    main()
