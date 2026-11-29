"""Find papers for MYbot: links and citation data from scholarly sources, searched in parallel.

- OpenAlex (all fields, DOIs, abstracts) and ERIC (education research): called directly, free, no
  account. Optional: set OPENALEX_API_KEY (free at openalex.org) for a larger daily allowance.
- SearXNG science engines (Semantic Scholar, Crossref, arXiv) and `site:` searches of JSTOR and
  arXiv, through the local SearXNG server (see web_search.py). Google Scholar blocks automated
  queries, and arXiv's own API rate-limits strictly, so neither is called directly.

Retrieval only: each result carries what is needed to cite it (authors, year, title, venue, DOI or
URL, abstract or snippet); the papers themselves are not fetched. Queries leave this computer.
"""

import os
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest

import httpx

from web_search import clean_title, searxng, shorten

OPENALEX_URL = "https://api.openalex.org/works"
OPENALEX_FIELDS = (
    "id,doi,display_name,publication_year,authorships,primary_location,"
    "open_access,abstract_inverted_index,cited_by_count,type"
)
ERIC_URL = "https://api.ies.ed.gov/eric/"
TIMEOUT = 15
ABSTRACT_CHARS = 600
MAX_RESULTS = 14  # after merging, so the prompt stays small


def abstract_text(inverted_index: dict | None, limit: int = ABSTRACT_CHARS) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; put the words back in order."""
    if not inverted_index:
        return ""
    words = sorted((pos, word) for word, positions in inverted_index.items() for pos in positions)
    return shorten(" ".join(word for _, word in words), limit)


def _surname(name: str) -> str:
    return name.split(",")[0].strip() if "," in name else name.split()[-1]


def _apa_name(name: str) -> str:
    """'Gerry Stahl' -> 'Stahl, G.'; ERIC names ('Stahl, Gerry') are already surname first."""
    if "," in name:
        surname, _, given = name.partition(",")
    else:
        *given_parts, surname = name.split()
        given = " ".join(given_parts)
    initials = " ".join(f"{part[0]}." for part in re.split(r"[\s.]+", given.strip()) if part)
    return f"{surname.strip()}, {initials}".strip(", ")


def in_text_citation(authors: list[str], year: int | None, title: str = "") -> str:
    """(Stahl, 2006); without authors, a short title as APA does: ("Group cognition", 2006)."""
    when = str(year) if year else "n.d."
    if not authors:
        short = " ".join(title.split()[:5]) + ("…" if len(title.split()) > 5 else "")
        return f'("{short or "Untitled"}", {when})'
    names = [_surname(a) for a in authors]
    if len(names) == 1:
        who = names[0]
    elif len(names) == 2:
        who = f"{names[0]} & {names[1]}"
    else:
        who = f"{names[0]} et al."
    return f"({who}, {when})"


def reference(result: dict) -> str:
    """APA-style reference line ending in the link to follow."""
    names = [_apa_name(a) for a in result["authors"]]
    year = result["year"] or "n.d."
    title = " ".join(result["title"].split()).rstrip(". …")  # search engines often cut titles
    if not names:
        head = f"{title} ({year})."
    else:
        if len(names) > 3:
            who = f"{names[0]}, et al."
        elif len(names) > 1:
            who = ", ".join(names[:-1]) + f", & {names[-1]}"
        else:
            who = names[0]
        head = f"{who} ({year}). {title}."
    parts = [head, result["venue"] + "." if result["venue"] else "", result["url"]]
    return " ".join(p for p in parts if p)


def _result(source: str, title: str, url: str, **fields) -> dict:
    result = {
        "source": source,
        "title": title or "(untitled)",
        "authors": [],
        "year": None,
        "venue": "",
        "url": url,
        "doi": None,
        "open_access_url": None,
        "abstract": "",
        "cited_by": None,
        "type": "",
    }
    result.update(fields)
    return result


def _openalex(query: str, limit: int) -> list[dict]:
    """Semantic search handles a whole question well; plain keyword search ranks it poorly."""
    params = {"per-page": limit, "select": OPENALEX_FIELDS}
    if key := os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = key
    response = httpx.get(
        OPENALEX_URL, params={**params, "search.semantic": query[:400]}, timeout=TIMEOUT
    )
    if response.is_error:  # e.g. semantic search unavailable: fall back to keywords
        response = httpx.get(OPENALEX_URL, params={**params, "search": query}, timeout=TIMEOUT)
    response.raise_for_status()
    results = []
    for work in response.json()["results"]:
        location = work.get("primary_location") or {}
        doi = work.get("doi")
        open_url = (work.get("open_access") or {}).get("oa_url")
        results.append(
            _result(
                "OpenAlex",
                work.get("display_name"),
                doi or open_url or work["id"],
                authors=[a["author"]["display_name"] for a in work.get("authorships", [])],
                year=work.get("publication_year"),
                venue=(location.get("source") or {}).get("display_name") or "",
                doi=doi,
                open_access_url=open_url,
                abstract=abstract_text(work.get("abstract_inverted_index")),
                cited_by=work.get("cited_by_count"),
                type=work.get("type") or "",
            )
        )
    return results


def _eric(query: str, limit: int) -> list[dict]:
    params = {
        "search": query,
        "format": "json",
        "rows": limit,
        "fields": "id,title,author,publicationdateyear,source,description,peerreviewed",
    }
    response = httpx.get(ERIC_URL, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return [
        _result(
            "ERIC",
            doc.get("title"),
            f"https://eric.ed.gov/?id={doc['id']}",
            authors=doc.get("author", []),
            year=doc.get("publicationdateyear"),
            venue=doc.get("source", ""),
            abstract=shorten(doc.get("description", ""), ABSTRACT_CHARS),
            type="peer-reviewed" if doc.get("peerreviewed") == "T" else "",
        )
        for doc in response.json()["response"]["docs"]
    ]


def _science(query: str, limit: int) -> list[dict]:
    """SearXNG's science engines return papers with authors, journal, DOI and date."""
    results = []
    for r in searxng(query, limit, engines="semantic scholar,crossref,arxiv"):
        doi = r.get("doi")
        authors = r.get("authors")
        results.append(
            _result(
                "Scholar search",
                r.get("title"),
                f"https://doi.org/{doi}" if doi else r["url"],
                authors=authors if isinstance(authors, list) else [],
                year=int(r["publishedDate"][:4]) if r.get("publishedDate") else None,
                venue=r.get("journal") or r.get("publisher") or "",
                doi=f"https://doi.org/{doi}" if doi else None,
                abstract=shorten(r.get("content"), ABSTRACT_CHARS),
                type=r.get("type") or "",
            )
        )
    return results


def _arxiv_year(url: str) -> int | None:
    """arXiv ids start with YYMM, e.g. arxiv.org/abs/2605.00370 -> 2026."""
    match = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{2})\d{2}\.\d{4,5}", url)
    return 2000 + int(match.group(1)) if match else None


def _site(query: str, limit: int, domain: str, label: str, suffix: str) -> list[dict]:
    """Web results restricted to one site, with only title, URL and snippet to go on."""
    results = []
    for r in searxng(f"site:{domain} {query}", limit * 3, categories="general"):
        if domain not in r["url"]:
            continue
        title = re.sub(rf"\s*[-|]\s*{suffix}\s*$", "", r.get("title", ""))
        title = clean_title(title, r.get("content", ""))
        results.append(
            _result(
                label,
                re.sub(r"^PDF\s+", "", title),
                r["url"],
                year=_arxiv_year(r["url"]),
                venue=label,
                abstract=shorten(r.get("content"), ABSTRACT_CHARS),
            )
        )
    return results[:limit]


def _jstor(query: str, limit: int) -> list[dict]:
    return _site(query, limit, "jstor.org", "JSTOR", "JSTOR")


def _arxiv(query: str, limit: int) -> list[dict]:
    return _site(query, limit, "arxiv.org", "arXiv", r"arXiv(?:\.org)?")


def _key(result: dict) -> str:
    return (result["doi"] or re.sub(r"\W+", "", result["title"].lower())).lower()


def search_papers(query: str) -> tuple[list[dict], list[str]]:
    """Merged results from all sources (duplicates removed, sources interleaved) and the names of
    sources that failed. If every source fails the first error is raised."""
    sources = {
        "OpenAlex": (_openalex, 5),
        "ERIC": (_eric, 3),
        "Scholar search": (_science, 6),
        "JSTOR": (_jstor, 3),
        "arXiv": (_arxiv, 3),
    }
    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        futures = {name: pool.submit(fn, query, n) for name, (fn, n) in sources.items()}
        outcomes, failed, first_error = [], [], None
        for name, future in futures.items():
            try:
                outcomes.append(future.result())
            except Exception as error:
                outcomes.append([])
                failed.append(name)
                first_error = first_error or error
    if len(failed) == len(sources):
        raise ConnectionError(f"Paper search failed: {first_error}")
    merged, seen = [], set()
    for batch in zip_longest(*outcomes):  # one result from each source in turn
        for result in batch:
            if result is not None and _key(result) not in seen:
                seen.add(_key(result))
                result["cite"] = in_text_citation(
                    result["authors"], result["year"], result["title"]
                )
                result["reference"] = reference(result)
                merged.append(result)
    return merged[:MAX_RESULTS], failed
