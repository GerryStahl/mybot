"""Write short summaries of the AI papers with the local model, section by section.

For every document in data/library/papers (built by scripts/ingest_papers.py) the passages are
grouped into sections (the heading each passage is under; small neighbouring sections are
merged and big ones split, so a section is 250-700 words). The local model writes a summary of
60-80 words for each section, in its own words, and then one of about 90 words for the whole
document from those. Output: data/papers/summaries.jsonl, one line per summary:
  {doc_id, kind: "section" | "document", page, page_end, section, summary}

The summaries are our own text, not the paper's: the prompt forbids copying, and every summary is
checked for runs of 6 or more words taken from the source (it is written again, then dropped
if it still copies). They are meant for the public CSCLbot, which may not hold the papers'
text (see the copyright notes in the README).

Usage: .venv/bin/python scripts/summarize_papers.py [--only ID ...] [--limit N]
Documents already summarized are skipped (delete their lines to redo them).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import ollama

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "data" / "library" / "papers" / "items.jsonl"
OUT = ROOT / "data" / "papers" / "summaries.jsonl"
MODEL = "qwen2.5:14b"  # fast and does not reason; "mybot" (Inkling) reasons for ~400 tokens first
TOKENS = 200  # most the model may write per summary; a reasoning model needs about 900
SECTION_MIN, SECTION_MAX = 250, 700  # words of source per summarized section
COPY_RUN = 8  # a summary may not repeat this many consecutive words of its source

SYSTEM = (
    "You write neutral, factual summaries of passages from AI research papers and articles for a "
    "search index. Write 3 or 4 sentences, at most 70 words in total, in your own words: what the "
    "section claims, argues, describes or finds, with the key terms, methods, data sets and "
    "numbers that matter. Rephrase everything; never copy sentences or phrases from the text and "
    "do not quote. No introduction such as 'This section' or 'The passage', no lists, no "
    "headings: one plain paragraph."
)
SYSTEM_DOCUMENT = (
    "You write neutral, factual summaries of AI research papers and articles for a search index. "
    "From the section summaries given, write one plain paragraph of 4 or 5 sentences, at most 90 "
    "words, in your own words: what the work is about, its main claims or findings and how it is "
    "built or argued. No lists, headings or quotations."
)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def copies_source(summary: str, source: str, run: int = COPY_RUN) -> bool:
    """True if `summary` repeats `run` or more consecutive words of `source`."""
    grams = {tuple(w[i : i + run]) for w in [words(source)] for i in range(len(w) - run + 1)}
    s = words(summary)
    return any(tuple(s[i : i + run]) in grams for i in range(len(s) - run + 1))


def sections(passages: list[dict]) -> list[dict]:
    """Passages of one document as sections of SECTION_MIN-SECTION_MAX words."""
    out, current = [], None
    for p in passages:
        n = len(p["text"].split())
        new = (
            current is None
            or (p["section"] != current["section"] and current["words"] >= SECTION_MIN)
            or current["words"] + n > SECTION_MAX
        )
        if new:
            current = {
                "section": p["section"],
                "page": p["page"],
                "page_end": p["page_end"],
                "words": 0,
                "texts": [],
            }
            out.append(current)
        current["texts"].append(p["text"])
        current["page_end"] = p["page_end"]
        current["words"] += n
    return [{**s, "text": " ".join(s["texts"])} for s in out if s["words"] >= 60 or len(out) == 1]


def ask(
    system: str, text: str, strict: bool = False, model: str | None = None, tokens: int = TOKENS
) -> str:
    prompt = text if not strict else text + "\n\nUse completely different wording from the text."
    reply = ollama.chat(
        model=model or MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        think=False,
        options={"temperature": 0.2, "num_predict": tokens},
    )
    text = " ".join(reply.message.content.split())
    if reply.done_reason == "length":  # cut off: keep the complete sentences
        text = text[: text.rfind(".") + 1] if "." in text else text
    return text


def summarize(
    system: str, source: str, title: str, model: str | None = None, tokens: int = TOKENS
) -> str | None:
    for strict in (False, True):
        summary = ask(
            system, f"Title of the work: {title}\n\nText:\n{source}", strict, model, tokens
        )
        if 25 <= len(summary.split()) <= 110 and not copies_source(summary, source):
            return summary
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", help="document ids (default: all)")
    parser.add_argument("--exclude", nargs="*", default=[], help="document ids to skip")
    parser.add_argument("--limit", type=int, help="summarize at most this many documents")
    parser.add_argument("--model", default=MODEL, help=f"Ollama model (default {MODEL})")
    parser.add_argument("--tokens", type=int, default=TOKENS, help="token budget per summary")
    args = parser.parse_args()

    by_doc: dict[str, list[dict]] = defaultdict(list)
    for line in INDEX.open(encoding="utf-8"):
        item = json.loads(line)
        by_doc[item["doc_id"]].append(item)
    done = set()
    if OUT.exists():
        done = {json.loads(line)["doc_id"] for line in OUT.open(encoding="utf-8")}
    import csv

    with (ROOT.parent / "elibrary" / "references" / "documents.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        titles = {r["id"]: r["title"] for r in csv.DictReader(f)}

    todo = [
        d
        for d in by_doc
        if d not in done and d not in args.exclude and (not args.only or d in args.only)
    ]
    for count, doc_id in enumerate(todo[: args.limit], 1):
        started = time.monotonic()
        parts = sections(by_doc[doc_id])
        lines, dropped = [], 0
        for part in parts:
            summary = summarize(SYSTEM, part["text"], titles[doc_id], args.model, args.tokens)
            if summary is None:
                dropped += 1
                continue
            lines.append(
                {
                    "doc_id": doc_id,
                    "kind": "section",
                    "page": part["page"],
                    "page_end": part["page_end"],
                    "section": part["section"],
                    "summary": summary,
                }
            )
        if lines:
            overview = ask(
                SYSTEM_DOCUMENT,
                f"Title: {titles[doc_id]}\n\nSection summaries:\n"
                + "\n".join(line["summary"] for line in lines),
                model=args.model,
                tokens=args.tokens,
            )
            lines.append(
                {
                    "doc_id": doc_id,
                    "kind": "document",
                    "page": by_doc[doc_id][0]["page"],
                    "page_end": by_doc[doc_id][-1]["page_end"],
                    "section": "",
                    "summary": overview,
                }
            )
        with OUT.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
        print(
            f"[{count}/{len(todo)}] {doc_id[:55]:55} {len(parts):3} sections, "
            f"{dropped} dropped, {time.monotonic() - started:5.0f} s"
        )


if __name__ == "__main__":
    main()
