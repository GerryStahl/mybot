"""List the PDFs in data/papers, find out what each one is, and seed their reference data.

For every PDF that is not yet in data/papers/catalog.csv this adds
  * a line to catalog.csv (file, id, include, note): which file is which document id, and whether
    to index it, and
  * a row to the shared reference table ~/AI/elibrary/references/documents.csv (authors, year,
    title, type, venue, URL, licence), marked in its `review` column because most of it is
    guessed: arXiv papers get their data from arXiv; for web pages and other PDFs the title, site,
    URL (the one repeated in the page footers) and year come from the PDF itself.
Rows already present are never changed, so your corrections are safe. After checking the new
rows in documents.csv run ~/AI/elibrary/references/build_references.py, then scripts/ingest_papers.py.

Usage: .venv/bin/python scripts/catalog_papers.py
"""

# ruff: noqa: E501
from __future__ import annotations

import csv
import hashlib
import html
import re
import time
import unicodedata
import urllib.request
import warnings
from collections import Counter
from datetime import date
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
import fitz  # noqa: E402  (PyMuPDF)

ROOT = Path(__file__).resolve().parent.parent
PAPERS = ROOT / "data" / "papers"
CATALOG = PAPERS / "catalog.csv"
DOCUMENTS = ROOT.parent / "elibrary" / "references" / "documents.csv"
HEADERS = {"User-Agent": "MYbot-personal-research/1.0 (mailto:gerry@gerrystahl.net)"}
SKIP = {  # not indexed by default: reason
    "Sutskever's_List.pdf": "compilation of many papers (336 pages): split it into separate papers first",
}
KNOWN = {  # what is certain about some files; everything else is guessed from the PDF
    "2021-bender-parrots.pdf": {
        "type": "article",
        "authors": "Bender, Emily M.; Gebru, Timnit; McMillan-Major, Angelina; Shmitchell, Shmargaret",
        "year": "2021",
        "title": "On the dangers of stochastic parrots: Can language models be too big?",
        "venue": "Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency",
        "doi": "10.1145/3442188.3445922",
    },
    "On the Biology of a Large Language Model.pdf": {
        "type": "web_page",
        "authors": "Lindsey, Jack; Gurnee, Wes; Ameisen, Emmanuel; Chen, Brian; Pearce, Adam; "
        "Turner, Nicholas L.; Citro, Craig; Abrahams, David; Carter, Shan; Hosmer, Basil; "
        "Marcus, Jonathan; Sklar, Michael; Templeton, Adly; Bricken, Trenton; McDougall, Callum; "
        "Cunningham, Hoagy; Henighan, Thomas; Jermyn, Adam; Jones, Andy; Persic, Andrew; Qi, Zhenyi; "
        "Thompson, T. Ben; Zimmerman, Sam; Rivoire, Kelley; Conerly, Thomas; Olah, Chris; Batson, Joshua",
        "year": "2025",
        "title": "On the biology of a large language model",
        "venue": "Transformer Circuits Thread",
        "url": "https://transformer-circuits.pub/2025/attribution-graphs/biology.html",
    },
    "Circuit Tracing_ Revealing Computational Graphs in Language Models.pdf": {
        "type": "web_page",
        "authors": "Ameisen, Emmanuel; Lindsey, Jack; Pearce, Adam; Gurnee, Wes; Turner, Nicholas L.; "
        "Chen, Brian; Citro, Craig; Abrahams, David; Carter, Shan; Hosmer, Basil; Marcus, Jonathan; "
        "Sklar, Michael; Templeton, Adly; Bricken, Trenton; McDougall, Callum; Cunningham, Hoagy; "
        "Henighan, Thomas; Jermyn, Adam; Jones, Andy; Persic, Andrew; Qi, Zhenyi; Thompson, T. Ben; "
        "Zimmerman, Sam; Rivoire, Kelley; Conerly, Thomas; Olah, Chris; Batson, Joshua",
        "year": "2025",
        "title": "Circuit tracing: Revealing computational graphs in language models",
        "venue": "Transformer Circuits Thread",
        "url": "https://transformer-circuits.pub/2025/attribution-graphs/methods.html",
    },
}
COLUMNS = None  # read from documents.csv


def slug(text: str, limit: int = 50) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:limit].strip("-")


def get(url: str) -> str:
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=90) as r:
        return r.read().decode("utf-8", "replace")


def arxiv_id(path: Path, doc: fitz.Document) -> str | None:
    if m := re.match(r"arxiv_(\d{4}\.\d{4,5})v\d+\.pdf$", path.name):
        return m.group(1)
    text = "".join(doc[i].get_text() for i in range(min(2, len(doc))))
    m = re.search(r"arXiv:(\d{4}\.\d{4,5})(?:v\d+)?\s*\[", text)
    return m.group(1) if m else None


def arxiv_metadata(ids: list[str]) -> dict[str, dict]:
    feed = get("https://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(ids))
    out = {}
    for entry in feed.split("<entry>")[1:]:
        full = re.search(r"<id>https?://arxiv.org/abs/([^<]+)</id>", entry).group(1)
        names = re.findall(r"<name>(.*?)</name>", entry)
        title = re.sub(
            r"\s+", " ", html.unescape(re.search(r"<title>(.*?)</title>", entry, re.S).group(1))
        )
        out[re.sub(r"v\d+$", "", full)] = {
            "authors": "; ".join(
                ", ".join([n.split()[-1], " ".join(n.split()[:-1])]) for n in names
            ),
            "year": re.search(r"<published>(\d{4})", entry).group(1),
            "title": title,
        }
    return out


LICENSE_NAMES = {
    "licenses/by/4.0": "CC BY 4.0",
    "licenses/by-sa/4.0": "CC BY-SA 4.0",
    "licenses/by-nc/4.0": "CC BY-NC 4.0",
    "licenses/by-nc-sa/4.0": "CC BY-NC-SA 4.0",
    "licenses/by-nc-nd/4.0": "CC BY-NC-ND 4.0",
    "licenses/publicdomain/zero/1.0": "CC0 1.0",
    "licenses/nonexclusive-distrib/1.0": "arXiv non-exclusive licence",
}


def license_name(url: str) -> str:
    return next((name for key, name in LICENSE_NAMES.items() if key in url), "")


def arxiv_license(arxiv: str) -> str:
    time.sleep(3)
    try:
        found = re.findall(
            r'href="(https?://[^"]*licenses/[^"]*)"', get(f"https://arxiv.org/abs/{arxiv}")
        )
        return found[0] if found else ""
    except OSError:
        return ""


def clean_title(raw: str) -> tuple[str, str]:
    """('Dreams - Claude Platform Docs') -> ('Dreams', 'Claude Platform Docs')."""
    raw = raw.replace("\\", "|").strip()
    for sep in (" | ", " - ", " _ ", " – "):
        if sep in raw:
            left, right = raw.rsplit(sep, 1)
            if len(right) <= 40:
                return left.strip(), right.strip()
    return raw, ""


def repeated_url(doc: fitz.Document) -> str:
    """The URL printed in the page footers of a web page saved as PDF."""
    counts: Counter = Counter()
    for page in list(doc)[:12]:
        counts.update(
            {u.rstrip(".,;") for u in re.findall(r"https?://[^\s)>\]]+", page.get_text())}
        )
    best = counts.most_common(1)
    return best[0][0] if best and best[0][1] >= 2 else ""


def guess_year(doc: fitz.Document) -> tuple[str, bool]:
    text = doc[0].get_text()[:2500]
    months = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
    if m := re.search(rf"\b(?:{months})[a-z]*\.? \d{{0,2}},? ?(20[12]\d)\b", text):
        return m.group(1), True
    if m := re.search(r"\b(20[12]\d)\b", text):
        return m.group(1), True
    created = re.search(r"D:(\d{4})", doc.metadata.get("creationDate") or "")
    return (created.group(1) if created else str(date.today().year)), False


def describe(path: Path, doc: fitz.Document) -> dict:
    """Title, venue, URL, year and a note for a PDF that is not on arXiv."""
    meta = doc.metadata
    raw = (meta.get("title") or "").strip()
    if not raw or raw.endswith(".dvi"):
        raw = path.stem
    title, venue = clean_title(raw)
    title = title.replace("_ ", ": ").replace("_", " ")
    if not venue and " _ " in path.stem:
        venue = path.stem.rsplit(" _ ", 1)[1].strip()
    url = repeated_url(doc)
    year, found = guess_year(doc)
    author = (meta.get("author") or "").strip()
    return {
        "title": title,
        "venue": venue,
        "url": url,
        "year": year,
        "authors": author or venue or "Unknown",
        "type": "web_page" if url or venue else "article",
        "note": "auto-filled from the PDF; check type, authors, year"
        + ("" if found else " (year from the file date)")
        + ("" if author else "; no author in the PDF"),
    }


def main() -> None:
    with DOCUMENTS.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        documents = list(reader)
    known_ids = {d["id"] for d in documents}
    catalog = []
    if CATALOG.exists():
        with CATALOG.open(encoding="utf-8-sig", newline="") as f:
            catalog = list(csv.DictReader(f))
    cataloged = {c["file"] for c in catalog}

    seen_hash: dict[str, str] = {}
    pending = []
    for path in sorted(PAPERS.glob("*.pdf")):
        digest = hashlib.sha1(path.read_bytes()).hexdigest()
        if digest in seen_hash:
            print(f"Skipping {path.name}: identical to {seen_hash[digest]}")
            if path.name not in cataloged:
                catalog.append(
                    {
                        "file": path.name,
                        "id": "",
                        "include": "no",
                        "page_offset": "",
                        "note": f"same file as {seen_hash[digest]}",
                    }
                )
            continue
        seen_hash[digest] = path.name
        if path.name not in cataloged:
            pending.append(path)

    ids_in_text = {}
    docs = {}
    for path in pending:
        docs[path] = fitz.open(path)
        ids_in_text[path] = arxiv_id(path, docs[path])
    wanted = sorted({a for a in ids_in_text.values() if a})
    arxiv = arxiv_metadata(wanted) if wanted else {}
    taken = {a for a in known_ids if a.startswith("ai:arxiv-")}

    for path in pending:
        doc, arx = docs[path], ids_in_text[path]
        if arx and f"ai:arxiv-{arx}" in taken | {c["id"] for c in catalog}:
            catalog.append(
                {
                    "file": path.name,
                    "id": "",
                    "include": "no",
                    "page_offset": "",
                    "note": f"same paper (arXiv:{arx}) as another file",
                }
            )
            continue
        if arx:
            info = {
                **arxiv[arx],
                "type": "preprint",
                "venue": "arXiv",
                "url": f"https://arxiv.org/abs/{arx}",
                "note": "arXiv data; authors split into family/given automatically, check",
                "doi": "",
            }
            doc_id, license_url = f"ai:arxiv-{arx}", arxiv_license(arx)
        else:
            info = describe(path, doc)
            doc_id, license_url = f"ai:{slug(info['title'])}", ""
        info = {**info, **KNOWN.get(path.name, {})}
        if path.name in KNOWN:
            info["note"] = ""
        if doc_id in known_ids:
            doc_id += f"-{slug(path.stem, 12)}"
        row = {c: "" for c in columns}
        row.update(
            id=doc_id,
            type=info["type"],
            authors=info["authors"],
            year=info["year"],
            title=info["title"],
            doi=info.get("doi", ""),
            url=info.get("url", ""),
            license=license_name(license_url),
            license_url=license_url,
            venue=info.get("venue", ""),
            review=info["note"],
        )
        documents.append(row)
        known_ids.add(doc_id)
        skip = SKIP.get(path.name)
        catalog.append(
            {
                "file": path.name,
                "id": doc_id,
                "include": "no" if skip else "yes",
                "page_offset": "",
                "note": skip or "",
            }
        )
        print(f"{doc_id:60} {info['year']} {info['title'][:50]}")

    with DOCUMENTS.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(documents)
    with CATALOG.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "id", "include", "page_offset", "note"])
        writer.writeheader()
        writer.writerows(catalog)
    print(f"{len(pending)} new files; {sum(c['include'] == 'yes' for c in catalog)} to index")


if __name__ == "__main__":
    main()
