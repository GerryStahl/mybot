"""UI-independent core for MYbot: one chat turn with Ollama, memory, search and JSON history.

`chat_turn` runs a whole question and answer: it rewrites follow-ups, searches the library, web
and scholarly sources, filters web and paper results for relevance, builds the context (identity,
self-model, profile, earlier chats, results), streams the reply and saves the turn with a slot for
each of these (see MESSAGE_KEYS). Any front end (FastAPI, CLI) should only call the
functions here.
"""

import hashlib
import json
import math
import re
import time
import uuid
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import ollama

MODEL = "mybot"
ROOT = Path(__file__).resolve().parent.parent
HISTORY_DIR = ROOT / "history"
MEMORY_DIR = ROOT / "memory"
PERSONALITY_DIR = ROOT / "personality"
MODELFILE = ROOT / "Modelfile"
DEFAULT_USER = "Gerry"
DEFAULT_RATING = (
    5  # the user's own rating of a chat, 1-9; only chats rated above MIN_RATING are recalled
)
MIN_RATING = 3


def stream_reply(messages: list[dict], model: str = MODEL) -> Iterator[tuple[str, str]]:
    """Yield ("thinking" | "content", text_fragment) as the model generates.

    `messages` holds only role/content dicts; thinking from earlier turns is not resent.
    """
    for chunk in ollama.chat(model=model, messages=messages, stream=True):
        if chunk.message.thinking:
            yield "thinking", chunk.message.thinking
        if chunk.message.content:
            yield "content", chunk.message.content


def new_session(user: str = DEFAULT_USER) -> dict:
    now = datetime.now()
    return {
        "id": f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}",
        "model": MODEL,
        "user": user,
        "created": now.isoformat(timespec="seconds"),
        "title": "New chat",
        "rating": DEFAULT_RATING,
        "messages": [],  # see add_message for the layout of user and assistant messages
    }


# Keys of an assistant message, in the order they are saved. Each slot holds what one option or
# stage contributed, so searches and context can be compared and evaluated afterwards:
#   options       the choices made for this question (sources ticked, their levels, person, model)
#   searched_for  the standalone question searched for, if it differs from the question
#   context       documents included in the prompt (identity, self-model, profile, past chats)
#   context_chars size of the system prompt
#   recalled_chats  earlier chats considered relevant to the question (title, rating, similarity and
#                 the relevance judgment); the kept ones are listed in "context" too
#   ijcscl, elibrary, ai_papers, web, papers   what each search returned, in rank order;
#                 with the relevance filter on, web and paper results carry
#                 {relevance: {score, kept, reason?}} and only the kept ones went into the
#                 prompt and "sources"
#   filter        how the relevance filter ran (model, threshold, results judged and kept, seconds)
#   notices       searches that failed in whole or in part
#   thinking, response     the model's reasoning and its answer
#   sources       the references shown to the user (all search results combined)
# A user message is {role: "user", time, query}; MYbot's messages have role "MYbot".
MESSAGE_KEYS = (
    "role",
    "time",
    "query",
    "options",
    "searched_for",
    "context",
    "context_chars",
    "recalled_chats",
    "ijcscl",
    "elibrary",
    "RAG",
    "ai_papers",
    "web",
    "papers",
    "filter",
    "notices",
    "thinking",
    "response",
    "sources",
)


def _ordered(message: dict) -> dict:
    known = {key: message[key] for key in MESSAGE_KEYS if key in message}
    return {**known, **{k: v for k, v in message.items() if k not in known}}


BOT = "MYbot"  # the role of the model in saved chats; Ollama calls it "assistant"
RENAMED_SLOTS = {"memory": "context", "library": "RAG"}  # names used in chats saved earlier


def message_text(message: dict) -> str:
    """What was said: a user's query or MYbot's response (older chats use "content")."""
    return message.get("query", message.get("response", message.get("content", "")))


def upgrade_message(m: dict) -> dict:
    """A message saved in an older layout, in the current one (role, query, response, slots)."""
    m = dict(m)
    if m["role"] == "assistant":
        m["role"] = BOT
    if "content" in m:
        m["query" if m["role"] == "user" else "response"] = m.pop("content")
    for old, new in RENAMED_SLOTS.items():
        if old in m:
            m[new] = m.pop(old)
    if isinstance(m.get("options"), dict):
        m["options"] = {RENAMED_SLOTS.get(k, k): v for k, v in m["options"].items()}
    return _ordered(m)


def add_message(
    session: dict,
    role: str,
    content: str,
    thinking: str = "",
    sources: list[str] | None = None,
    searched_for: str = "",
    **slots: Any,
) -> None:
    """Append a message. A user message is {role, time, query}; a MYbot message keeps its
    answer under "response" and any non-empty `slots` (see MESSAGE_KEYS) beside it."""
    message = {
        "role": BOT if role == "assistant" else role,
        "time": datetime.now().isoformat(timespec="seconds"),
    }
    if role == "user":
        message["query"] = content
    else:
        unknown = set(slots) - set(MESSAGE_KEYS)
        if unknown:
            raise TypeError(f"Unknown message slots: {sorted(unknown)}")
        extra = {"searched_for": searched_for, "thinking": thinking, "sources": sources, **slots}
        searches = (
            "recalled_chats",
            "ijcscl",
            "elibrary",
            "RAG",
            "ai_papers",
            "web",
            "papers",
        )  # an empty list means: searched, found nothing
        message.update(
            {
                k: v
                for k, v in extra.items()
                if v not in (None, "", {}) and (v != [] or k in searches)
            }
        )
        message["response"] = content
    session["messages"].append(_ordered(message))
    if role == "user" and session["title"] == "New chat":
        session["title"] = re.sub(r"\s+", " ", content).strip()[:60] or "New chat"


def model_messages(session: dict, system: str = "") -> list[dict]:
    """Role/content dicts for Ollama, with an optional leading system message."""
    messages = [
        {"role": "assistant" if m["role"] == BOT else m["role"], "content": message_text(m)}
        for m in session["messages"]
    ]
    return [{"role": "system", "content": system}, *messages] if system else messages


# In the history file, thinking and response are lists of lines ending in a blank line, so an editor
# can fold them like the other slots; in memory (and in the front ends) they are plain strings.
LINE_SLOTS = ("thinking", "response")


def to_lines(text: str) -> list[str]:
    return [*text.split("\n"), ""]


def from_lines(lines: list[str] | str) -> str:
    return "\n".join(lines[:-1]) if isinstance(lines, list) else lines


def save_session(session: dict, history_dir: Path = HISTORY_DIR) -> Path:
    history_dir.mkdir(parents=True, exist_ok=True)
    path = history_dir / f"{session['id']}.json"
    messages = [
        {k: to_lines(v) if k in LINE_SLOTS and isinstance(v, str) else v for k, v in m.items()}
        for m in session["messages"]
    ]
    path.write_text(
        json.dumps({**session, "messages": messages}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def load_session(session_id: str, history_dir: Path = HISTORY_DIR) -> dict:
    session = json.loads((history_dir / f"{session_id}.json").read_text(encoding="utf-8"))
    for i, m in enumerate(session["messages"]):
        m = {k: from_lines(v) if k in LINE_SLOTS else v for k, v in m.items()}
        session["messages"][i] = upgrade_message(m)
    if "rating" not in session:  # older chats: add the default rating after the title
        with_rating = {}
        for key, value in session.items():
            with_rating[key] = value
            if key == "title":
                with_rating["rating"] = DEFAULT_RATING
        with_rating.setdefault("rating", DEFAULT_RATING)
        session = with_rating
    return session


def rating_of(session: dict) -> int:
    """The user's rating of a chat (1-9); anything else in the file counts as the default."""
    rating = session.get("rating")
    ok = isinstance(rating, int) and not isinstance(rating, bool) and 1 <= rating <= 9
    return rating if ok else DEFAULT_RATING


def list_sessions(history_dir: Path = HISTORY_DIR) -> list[dict]:
    """Return summaries (id, title, created), newest first."""
    summaries = []
    for path in history_dir.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            summaries.append(
                {
                    "id": data["id"],
                    "title": data["title"],
                    "created": data["created"],
                    "rating": rating_of(data),
                }
            )
        except (json.JSONDecodeError, KeyError):
            continue
    return sorted(summaries, key=lambda s: s["created"], reverse=True)


# --- Memory: self-model, user profiles, and recall of earlier sessions -------------------------

DEFAULT_SELF = {
    "name": "MYbot",
    "description": "A personal AI agent running locally and individualized to this computer.",
    "traits": [],
    "notes": [],
}
DEFAULT_PROFILE = {"description": "", "interests": [], "preferences": [], "notes": []}


def _read_json(path: Path, default: dict) -> dict:
    """Read a JSON file, writing `default` first if it does not exist yet."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(default, indent=2, ensure_ascii=False), encoding="utf-8")
        return dict(default)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON ({error}). Fix it and send again.") from error


def load_self(personality_dir: Path = PERSONALITY_DIR) -> dict:
    return _read_json(personality_dir / "self.json", DEFAULT_SELF)


def load_profile(user: str, memory_dir: Path = MEMORY_DIR) -> dict:
    return _read_json(memory_dir / "profiles" / f"{slug(user)}.json", DEFAULT_PROFILE)


def list_users(memory_dir: Path = MEMORY_DIR) -> list[str]:
    return sorted(p.stem for p in (memory_dir / "profiles").glob("*.json"))


def slug(name: str) -> str:
    """File-safe form of a person's name (case kept so it round-trips through list_users)."""
    return re.sub(r"[^\w-]+", "-", name.strip()).strip("-") or "user"


def base_prompt(modelfile: Path = MODELFILE) -> str:
    """The SYSTEM prompt from the Modelfile.

    Ollama drops the Modelfile SYSTEM when a request carries its own system message, so core
    re-sends it; the Modelfile stays the single place where MYbot's identity is written.
    """
    try:
        match = re.search(r'^SYSTEM """(.*?)"""', modelfile.read_text("utf-8"), re.M | re.S)
    except OSError:
        match = None
    return match.group(1).strip() if match else DEFAULT_SELF["description"]


def _format_fields(title: str, data: dict) -> str:
    lines = [f"{title}:"]
    for key, value in data.items():
        if value:
            lines.append(f"- {key}: {', '.join(value) if isinstance(value, list) else value}")
    return "\n".join(lines)


def condensed_session(session: dict, max_thinking: int = 300) -> str:
    """An earlier chat as text for the prompt: date and title, then each message with its thinking
    shortened."""
    lines = [f"[{session['created']}] {session['title']}"]
    for m in session["messages"]:
        if m.get("thinking"):
            lines.append(f"  (thinking) {m['thinking'][:max_thinking].strip()}")
        lines.append(f"  {m['role']}: {message_text(m)}")
    return "\n".join(lines)


def recalled_sessions(
    current_id: str,
    history_dir: Path = HISTORY_DIR,
    max_sessions: int = 5,
    max_chars: int = 6000,
    max_thinking: int = 300,
) -> list[tuple[dict, str]]:
    """The most recent earlier sessions as (description, condensed text), newest first.

    The text includes shortened thinking and stops at `max_chars` so the context stays small.
    """
    recalled, used = [], 0
    for item in list_sessions(history_dir):
        if item["id"] == current_id:
            continue
        if len(recalled) >= max_sessions or used >= max_chars:
            break
        text = condensed_session(load_session(item["id"], history_dir), max_thinking)
        clipped = text[: max_chars - used]
        used += len(text) + 2  # the blank line between sessions
        recalled.append(
            (
                {
                    "kind": "earlier_session",
                    "session_id": item["id"],
                    "title": item["title"],
                    "created": item["created"],
                    "chars": len(clipped),
                },
                clipped,
            )
        )
    return recalled


def recall_sessions(current_id: str, history_dir: Path = HISTORY_DIR, **limits: int) -> str:
    return "\n\n".join(text for _, text in recalled_sessions(current_id, history_dir, **limits))


# --- Recall of relevant earlier chats: embeddings rank them, the model judges the best ----------

EMBED_MODEL = "nomic-embed-text"
CHAT_INDEX = ROOT / "data" / "chat_index.json"  # cache of one embedding per chat (not history)
RECALL_CANDIDATES = 10  # chats the model judges for each question
RECENT_WITH_RECALL = 2  # recent chats kept in the context when relevant ones are recalled


def chat_digest(session: dict, answer_chars: int = 200, limit: int = 3000) -> str:
    """The title, every question and the start of every answer: what a chat is about."""
    lines = [session["title"]]
    for m in session["messages"]:
        text = message_text(m)
        lines.append(f"Q: {text}" if m["role"] == "user" else f"A: {text[:answer_chars]}")
    return "\n".join(lines)[:limit]


def _embed(texts: list[str], prefix: str) -> list[list[float]]:
    reply = ollama.embed(model=EMBED_MODEL, input=[prefix + t for t in texts])
    return [list(v) for v in reply.embeddings]


def _chat_vectors(digests: dict[str, str], index_path: Path) -> dict[str, list[float]]:
    """One embedding per chat, kept in `index_path` and recomputed only when a digest changes."""
    try:
        cache = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        cache = {}
    key = {i: hashlib.sha1(d.encode()).hexdigest() for i, d in digests.items()}
    stale = [i for i in digests if cache.get(i, {}).get("hash") != key[i]]
    if stale:
        for i, vector in zip(stale, _embed([digests[i] for i in stale], "search_document: ")):
            cache[i] = {"hash": key[i], "vector": vector}
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(cache), encoding="utf-8")
    return {i: cache[i]["vector"] for i in digests}


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b) or 1)


def find_relevant_chats(
    question: str,
    current_id: str,
    history_dir: Path = HISTORY_DIR,
    index_path: Path = CHAT_INDEX,
    limit: int = RECALL_CANDIDATES,
) -> tuple[list[dict], dict[str, str], int]:
    """The earlier chats closest in meaning to `question`, best first, with their digests and the
    number of chats that were eligible (so the caller can tell when more than `limit` exist).

    Only chats rated above MIN_RATING are considered. Each result is {session_id, title, created,
    rating, similarity}; the model judges them afterwards (see chat_turn).
    """
    chats = {
        item["id"]: item
        for item in list_sessions(history_dir)
        if item["id"] != current_id and item["rating"] > MIN_RATING
    }
    if not chats:
        return [], {}, 0
    digests = {i: chat_digest(load_session(i, history_dir)) for i in chats}
    vectors = _chat_vectors(digests, index_path)
    query = _embed([question], "search_query: ")[0]
    ranked = sorted(chats, key=lambda i: _cosine(query, vectors[i]), reverse=True)[:limit]
    results = [
        {
            "session_id": i,
            "title": chats[i]["title"],
            "created": chats[i]["created"],
            "rating": chats[i]["rating"],
            "similarity": round(_cosine(query, vectors[i]), 3),
        }
        for i in ranked
    ]
    return results, {i: digests[i] for i in ranked}, len(chats)


def _shown(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def build_context(
    session: dict,
    history_dir: Path = HISTORY_DIR,
    memory_dir: Path = MEMORY_DIR,
    personality_dir: Path = PERSONALITY_DIR,
    modelfile: Path = MODELFILE,
    retrieved: str = "",
    memory: bool = True,
    relevant_chats: list[dict] | None = None,
    max_chars: int = 12000,
    recent_sessions: int = 5,
) -> tuple[str, list[dict]]:
    """The system prompt, and a list describing each document that went into it.

    Always the Modelfile identity; if `memory`, also the self-model, the profile of the current
    user and the most recent earlier sessions; then the retrieved sources, if any. Profiles and
    the self-model are saved in full because they change over time; earlier sessions are
    identified by id (their text is in their own history file). `relevant_chats` (results of
    find_relevant_chats that were kept) are added after them, sharing `max_chars` of text equally.
    """
    identity = base_prompt(modelfile)
    sections = [identity]
    items = [{"kind": "identity", "source": "Modelfile SYSTEM", "chars": len(identity)}]
    if memory:
        user = session.get("user", DEFAULT_USER)
        self_model, profile = load_self(personality_dir), load_profile(user, memory_dir)
        self_text = _format_fields("Your self-model", self_model)
        profile_text = _format_fields(
            f"Profile of the person you are talking with ({user})", profile
        )
        sections += [self_text, profile_text]
        items += [
            {
                "kind": "self-model",
                "source": _shown(personality_dir / "self.json"),
                "chars": len(self_text),
                "content": self_model,
            },
            {
                "kind": "profile",
                "user": user,
                "source": _shown(memory_dir / "profiles" / f"{slug(user)}.json"),
                "chars": len(profile_text),
                "content": profile,
            },
        ]
        recalled = recalled_sessions(session["id"], history_dir, max_sessions=recent_sessions)
        if recalled:
            sections.append(
                "Memory of earlier sessions (most recent first):\n"
                + "\n\n".join(text for _, text in recalled)
            )
            items += [info for info, _ in recalled]
    if relevant_chats:
        included = {item.get("session_id") for item in items}
        texts = []
        share = max_chars // len(relevant_chats)
        for chat in relevant_chats:
            if chat["session_id"] in included:
                continue
            text = condensed_session(load_session(chat["session_id"], history_dir))
            clipped = text[:share]
            texts.append(f"{clipped}\n  (the user rated this chat {chat['rating']} of 9)")
            items.append(
                {
                    "kind": "relevant_chat",
                    "session_id": chat["session_id"],
                    "title": chat["title"],
                    "created": chat["created"],
                    "chars": len(clipped),
                }
            )
        if texts:
            sections.append(
                "Earlier chats relevant to the user's latest question:\n" + "\n\n".join(texts)
            )
    if retrieved:
        sections.append(retrieved)
    return "\n\n".join(sections), items


def build_system_prompt(*args: Any, **kwargs: Any) -> str:
    return build_context(*args, **kwargs)[0]


# --- Library: retrieval from the e-library and ijCSCL index (data/library) ---------------------

LIBRARY_INSTRUCTIONS = (
    "Library passages retrieved for the user's latest question follow. Base your answer on them "
    "where relevant, cite with the in-text citation given for each passage (never invent "
    "citations or page numbers), paraphrase summaries rather than quoting them, and say so if "
    "the passages do not answer the question. Never mention the bracketed numbers; refer to "
    "works by author and year or title."
)
_searcher = None


def library_available() -> bool:
    from library_search import INDEX_DIR

    return (INDEX_DIR / "items.jsonl").exists()


def _library():
    global _searcher
    if _searcher is None:
        from library_search import Searcher

        _searcher = Searcher()
    return _searcher


# how close (cosine of the best passage) a result must be to the question, by level; measured
# on the e-library and ijCSCL index: related questions score 0.86-0.90, unrelated ones 0.73-0.81
LIBRARY_LEVELS = {"strict": 0.86, "balanced": 0.82, "off": 0.0}


def search_library(
    query: str,
    books: int = 4,
    articles: int = 3,
    elibrary_level: str = "balanced",
    ijcscl_level: str = "balanced",
) -> list[dict]:
    """Hybrid search (dense + BM25 + keyword pages); the model loads on first use. Results have
    group 'book' (e-library chapters) or 'article' (ijCSCL); `books` or `articles` = 0 leaves a
    group out."""
    return _library().search(
        query,
        books=books,
        articles=articles,
        per_doc=2,
        min_similarity={
            "book": LIBRARY_LEVELS[elibrary_level],
            "article": LIBRARY_LEVELS[ijcscl_level],
        },
    )


# --- AI papers: the passages indexed by scripts/ingest_papers.py --------------------------------

AI_PAPERS_INSTRUCTIONS = (
    "Passages from AI research papers, reports and articles in Gerry's own collection, retrieved "
    "for the user's latest question, follow. Base your answer on them where relevant, cite with "
    "the in-text citation given for each passage (never invent citations or page numbers; pages "
    "are those of the PDF), paraphrase rather than quote (at most a short phrase), and say so if "
    "the passages do not answer the question. Never mention the bracketed numbers; refer to works "
    "by author and year or title."
)
# how close (cosine of the best passage) a paper must be to the question, by level
AI_PAPER_LEVELS = {"strict": 0.85, "balanced": 0.80, "off": 0.0}


def ai_papers_available() -> bool:
    from library_search import PAPERS_DIR

    return (PAPERS_DIR / "items.jsonl").exists()


def search_ai_papers(query: str, level: str = "balanced", papers: int = 3) -> list[dict]:
    """The best AI papers for `query`; at level "off" the closest ones however distant."""
    return _library().search_papers(
        query, papers=papers, per_doc=2, min_similarity=AI_PAPER_LEVELS[level]
    )


def format_library_context(
    results: list[dict],
    searched_for: str = "",
    instructions: str = LIBRARY_INSTRUCTIONS,
    what: str = "library",
) -> str:
    """Numbered passages with their citations and references, for the system prompt."""
    if not results:
        return ""
    lines = [instructions, ""]
    if searched_for:
        lines += [f"(The {what} was searched for: {searched_for})", ""]
    for n, r in enumerate(results, 1):
        lines.append(f"[{n}] {r['cite']} - {r['reference']}")
        for passage in r["passages"]:
            lines.append(f"    {passage['cite']}: {passage['text']}")
        if r.get("note"):
            lines.append(f"    {r['note']}")
    return "\n".join(lines)


def library_sources(results: list[dict]) -> list[str]:
    return [r["reference"] for r in results]


# --- Web and papers: SearXNG general search, and scholarly sources (see web_search.py) ---------

WEB_INSTRUCTIONS = (
    "Web search results retrieved for the user's latest question follow, as [W1], [W2], ... "
    "Each gives a title, link and short snippet from the open web, whose reliability varies. "
    "Use them to inform your answer, name the site or link when you rely on one, never invent "
    "links, do not claim more than the snippet shows, and say so if they do not answer the "
    "question. Never mention the bracketed labels; refer to results by site or title."
)
PAPERS_INSTRUCTIONS = (
    "Scholarly sources retrieved for the user's latest question follow, as [P1], [P2], ... "
    "(OpenAlex, ERIC, Semantic Scholar, Crossref, arXiv, JSTOR). Each gives citation data, a link "
    "and, for most, an abstract or snippet, not the paper. Cite works as (Author, year) and give "
    "the link when you point the user to a source. Never invent authors, years, links or DOIs, "
    "do not claim what a paper says beyond what is shown, say which results look off-topic, and "
    "say so if none answers the question. Never mention the bracketed labels; refer to works by "
    "author and year or title."
)


def search_web(query: str, **kwargs) -> list[dict]:
    from web_search import search_web as run

    return run(query, **kwargs)


def search_papers(query: str) -> tuple[list[dict], list[str]]:
    from paper_search import search_papers as run

    return run(query)


def _nothing_found(what: str, dropped: int) -> str:
    if dropped:
        return (
            f"The {what} found {dropped} results, but all were judged not relevant to the "
            "question; say there were no relevant results rather than guess."
        )
    return f"The {what} found no results for the question; say so rather than guess."


def format_web_context(results: list[dict], searched_for: str = "", dropped: int = 0) -> str:
    if not results:
        return _nothing_found("web search", dropped)
    lines = [WEB_INSTRUCTIONS, ""]
    if searched_for:
        lines += [f"(The web search was for: {searched_for})", ""]
    for n, r in enumerate(results, 1):
        lines.append(f"[W{n}] {r['title']} - {r['url']}")
        if r["snippet"]:
            lines.append(f"    {r['snippet']}")
    return "\n".join(lines)


def format_papers_context(results: list[dict], searched_for: str = "", dropped: int = 0) -> str:
    if not results:
        return _nothing_found("scholarly search", dropped)
    lines = [PAPERS_INSTRUCTIONS, ""]
    if searched_for:
        lines += [f"(The scholarly search was for: {searched_for})", ""]
    for n, r in enumerate(results, 1):
        extra = f", cited by {r['cited_by']}" if r.get("cited_by") else ""
        lines.append(f"[P{n}] {r['cite']} {r['reference']}{extra}")
        if r["open_access_url"] and r["open_access_url"] != r["url"]:
            lines.append(f"    Open access: {r['open_access_url']}")
        if r["abstract"]:
            lines.append(f"    Abstract: {r['abstract']}")
    return "\n".join(lines)


def web_sources(results: list[dict]) -> list[str]:
    return [f"{r['title']} - {r['url']}" for r in results]


def paper_sources(results: list[dict]) -> list[str]:
    return [r["reference"] for r in results]


# --- Conversation: follow-up questions and one full turn ---------------------------------------

MAX_QUESTIONS = 8  # per chat, as in CSCLbot; keeps the prompt well inside the 32k context
HISTORY_TURNS = 3  # earlier question/answer pairs shown to the query rewriter
HISTORY_ANSWER_CHARS = 1200
REWRITE_SYSTEM = (
    "Rewrite the user's last question as ONE standalone question that can be understood without "
    "the conversation, to search a library or the scholarly literature. Resolve "
    "references such as 'that', 'it', 'those studies' or 'the second one' using the conversation, "
    "and keep the user's key terms. If the last question is already standalone or starts a new "
    "topic, return it unchanged. Output only the question."
)


class ConversationLimitError(Exception):
    """The chat already holds MAX_QUESTIONS questions."""


def question_count(session: dict) -> int:
    return sum(1 for m in session["messages"] if m["role"] == "user")


def format_history(
    session: dict, turns: int = HISTORY_TURNS, answer_chars: int = HISTORY_ANSWER_CHARS
) -> str:
    """The last `turns` question/answer pairs as text."""
    pairs, question = [], None
    for m in session["messages"]:
        if m["role"] == "user":
            question = message_text(m)
        elif question is not None:
            pairs.append(f"Q: {question}\nA: {message_text(m)[:answer_chars]}")
            question = None
    return "\n\n".join(pairs[-turns:])


def standalone_question(question: str, session: dict, model: str = MODEL) -> str:
    """Rewrite a follow-up so a search understands it; unchanged for a first question."""
    history = format_history(session)
    if not history:
        return question
    reply = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": REWRITE_SYSTEM},
            {"role": "user", "content": f"Conversation:\n{history}\n\nLast question: {question}"},
        ],
        think=False,
        options={"temperature": 0, "num_predict": 600},  # the model reasons even with think=False
    )
    text = reply.message.content.strip().strip('"')
    return text if 0 < len(text) <= 400 else question


# --- Relevance filter: the model judges web and paper results against the chat topic ----------

RELEVANCE_LEVELS = {"off": None, "balanced": 2, "strict": 3}  # minimum score (0-3) to keep a result


def relevance_system(minimum: int) -> str:
    return (
        "You judge whether search results are relevant to a conversation. Be strict: the user "
        "wants only results that directly help answer the question, within the topic of the "
        "conversation. Judge only from the title and abstract or snippet shown. Score every "
        "result 0-3: 3 = directly addresses the question, covering its main aspects; "
        "2 = relevant to part of the question or to the same field, but from a narrower or "
        "different angle; 1 = shares keywords but is about a different topic or field; "
        "0 = unrelated. Then give a reason of at most 8 words for each result that scored "
        f"below {minimum}, and for no other."
    )


_SCORES = {
    "type": "object",
    "additionalProperties": {"type": "integer", "minimum": 0, "maximum": 3},
}
_REASONS = {"type": "object", "additionalProperties": {"type": "string"}}
RELEVANCE_SCHEMA = {
    "type": "object",
    "properties": {"scores": _SCORES, "reasons": _REASONS},
    "required": ["scores", "reasons"],
}


def judge_relevance(
    question: str, session: dict, items: dict[str, str], model: str = MODEL, minimum: int = 3
) -> dict[str, dict]:
    """Score each labelled result text 0-3 for relevance to the question and the chat so far.

    Returns {label: {"score": int, "reason": str}}; labels the model skipped are left out.
    """
    history = format_history(session, answer_chars=400) or "(none)"
    listing = "\n".join(f"[{label}] {text}" for label, text in items.items())
    reply = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": relevance_system(minimum)},
            {
                "role": "user",
                "content": f"Conversation so far:\n{history}\n\nQuestion searched: {question}"
                f"\n\nResults:\n{listing}",
            },
        ],
        think=False,
        format=RELEVANCE_SCHEMA,
        options={"temperature": 0, "num_predict": 3000},
    )
    data = json.loads(reply.message.content)
    return {
        label: {"score": int(data["scores"][label]), "reason": data["reasons"].get(label, "")}
        for label in items
        if label in data["scores"]
    }


def apply_relevance(
    results: list[dict], prefix: str, judgments: dict[str, dict], minimum: int
) -> None:
    """Record each judgment on its result; results the model skipped are kept, unjudged."""
    for n, result in enumerate(results, 1):
        if judgment := judgments.get(f"{prefix}{n}"):
            result["relevance"] = {
                "score": judgment["score"],
                "kept": judgment["score"] >= minimum,
                **({"reason": judgment["reason"]} if judgment["reason"] else {}),
            }


def kept(results: list[dict]) -> list[dict]:
    return [r for r in results if r.get("relevance", {}).get("kept", True)]


def _url_key(url: str) -> str:
    """The same paper has many URLs (arXiv abs/pdf/html, JSTOR stable pages); reduce to one key."""
    if match := re.search(r"arxiv\.org/(?:abs|pdf|html)/([\w.\-/]+?)(?:v\d+)?(?:\.pdf)?$", url):
        return "arxiv:" + match.group(1)
    if match := re.search(r"jstor\.org/stable/(?:pdf/)?(\w+)", url):
        return "jstor:" + match.group(1)
    return re.sub(r"^https?://(www\.)?", "", re.sub(r"[?#].*$", "", url.lower())).rstrip("/")


def without_duplicates(web: list[dict], papers: list[dict]) -> list[dict]:
    """Web results that are not already in the paper list (the paper entry has more detail)."""
    known = {_url_key(p["url"]) for p in papers}
    return [r for r in web if _url_key(r["url"]) not in known]


def library_slot(results: list[dict]) -> list[dict]:
    """Library results as saved in a message: ranking, citation data and the passages given."""
    keep = (
        "id",
        "group",
        "type",
        "score",
        "similarity",
        "cite",
        "title",
        "reference",
        "pages",
        "note",
    )
    slot = []
    for r in results:
        item = {k: r[k] for k in keep if r.get(k) is not None}
        if "score" in item:
            item["score"] = round(item["score"], 4)
        item["passages"] = [
            {k: p[k] for k in ("cite", "pages", "text") if k in p} for p in r.get("passages", [])
        ]
        slot.append(item)
    return slot


def chat_turn(
    session: dict,
    prompt: str,
    use_memory: bool = True,
    use_elibrary: bool = False,
    use_web: bool = False,
    use_papers: bool = False,
    web_relevance: str = "strict",
    papers_relevance: str = "strict",
    model: str = MODEL,
    use_recall: bool = False,
    recall_relevance: str = "balanced",
    use_ai_papers: bool = False,
    ai_papers_relevance: str = "balanced",
    use_ijcscl: bool = False,
    ijcscl_relevance: str = "balanced",
    elibrary_relevance: str = "balanced",
) -> Iterator[tuple[str, Any]]:
    """One question and answer, shared by all front ends; saves the session when finished.

    Yields ("status", text) while it works, ("searched", standalone_question) if anything is
    searched, ("notice", message) for a search or filter that failed in whole or in part (the
    answer goes on without it), then ("context", {options, context, recalled_chats, ijcscl,
    elibrary, ai_papers, web, papers, filter})
    once everything that goes into the prompt is known, then ("thinking" | "content", fragment).
    Each source has its own level ("strict", "balanced" or "off"). With `use_recall`, earlier
    chats rated above MIN_RATING are ranked by embedding similarity and the closest are judged
    like web and paper results: the model scores them 0-3 and only those reaching the level's
    minimum are used ("strict" keeps direct hits (3), "balanced" 2 and up, "off" keeps all).
    The e-library (`use_elibrary`), the ijCSCL articles (`use_ijcscl`) and the AI papers
    (`use_ai_papers`) are filtered by embedding similarity instead (LIBRARY_LEVELS and
    AI_PAPER_LEVELS).
    The saved MYbot message holds each of these in its own slot (see MESSAGE_KEYS). If
    anything else fails the session is left as it was, and the error is raised. The conversation
    so far is always sent, so general follow-ups work without searching.
    """
    if question_count(session) >= MAX_QUESTIONS:
        raise ConversationLimitError(
            f"This chat has reached {MAX_QUESTIONS} questions. Please start a new chat."
        )
    options = {
        "context": use_memory,
        "ijcscl": use_ijcscl,
        "elibrary": use_elibrary,
        "ai_papers": use_ai_papers,
        "web": use_web,
        "papers": use_papers,
        "recall": use_recall,
        "recall_filter": recall_relevance,
        "ijcscl_filter": ijcscl_relevance,
        "elibrary_filter": elibrary_relevance,
        "ai_papers_filter": ai_papers_relevance,
        "web_filter": web_relevance,
        "papers_filter": papers_relevance,
        "user": session.get("user", DEFAULT_USER),
        "model": model,
    }
    retrieved, sources, notices, slots, searched = [], [], [], {}, ""
    web_results = paper_results = None  # None: not searched, or the search failed
    chat_results, chat_digests, eligible = None, {}, 0  # None: not recalled, or recalling failed
    if use_elibrary or use_ijcscl or use_ai_papers or use_web or use_papers or use_recall:
        searched = standalone_question(prompt, session, model)
        yield "searched", searched
        yield "status", "Searching..."
    shown = searched if searched != prompt else ""
    if use_recall:
        try:
            chat_results, chat_digests, eligible = find_relevant_chats(
                searched or prompt, session["id"]
            )
        except Exception as error:  # embedding model missing, Ollama not running, ...
            notices.append(f"Recalling earlier chats failed ({error}); answering without it.")
            yield "notice", notices[-1]
    if use_elibrary or use_ijcscl:
        results = search_library(
            searched,
            books=4 if use_elibrary else 0,
            articles=3 if use_ijcscl else 0,
            elibrary_level=elibrary_relevance,
            ijcscl_level=ijcscl_relevance,
        )
        retrieved.append(format_library_context(results, shown))
        sources += library_sources(results)
        for use, name, group in (
            (use_elibrary, "elibrary", "book"),
            (use_ijcscl, "ijcscl", "article"),
        ):
            if use:
                slots[name] = library_slot([r for r in results if r["group"] == group])
    if use_ai_papers:
        try:
            results = search_ai_papers(searched, ai_papers_relevance)
            retrieved.append(
                format_library_context(results, shown, AI_PAPERS_INSTRUCTIONS, "AI papers")
            )
            sources += library_sources(results)
            slots["ai_papers"] = library_slot(results)
        except Exception as error:  # no papers index yet, model not loaded, ...
            notices.append(f"Searching the AI papers failed ({error}); answering without it.")
            yield "notice", notices[-1]
    if use_web:
        try:
            web_results = search_web(searched)
        except Exception as error:  # SearXNG not running, offline, ...
            notices.append(f"Web search failed ({error}); answering without it.")
            retrieved.append("The web search failed; do not claim to have searched the web.")
            yield "notice", notices[-1]
    if use_papers:
        try:
            paper_results, failed = search_papers(searched)
            if failed:
                notices.append(f"Some paper sources did not answer: {', '.join(failed)}.")
                yield "notice", notices[-1]
        except Exception as error:
            notices.append(f"Paper search failed ({error}); answering without it.")
            retrieved.append("The paper search failed; do not claim to have searched papers.")
            yield "notice", notices[-1]
    if web_results and paper_results:
        web_results = without_duplicates(web_results, paper_results)
    web_min = RELEVANCE_LEVELS[web_relevance] if web_results else None
    papers_min = RELEVANCE_LEVELS[papers_relevance] if paper_results else None
    chat_min = RELEVANCE_LEVELS[recall_relevance] if chat_results else None
    minima = [m for m in (web_min, papers_min, chat_min) if m is not None]
    if minima:
        items = {}
        if chat_min is not None:
            items |= {
                f"C{n}": chat_digests[r["session_id"]][:800] for n, r in enumerate(chat_results, 1)
            }
        if web_min is not None:
            items |= {
                f"W{n}": f"{r['title']} - {r['url']}\n    {r['snippet'][:250]}"
                for n, r in enumerate(web_results, 1)
            }
        if papers_min is not None:
            items |= {
                f"P{n}": f"{r['reference']}\n    {r['abstract'][:250]}"
                for n, r in enumerate(paper_results, 1)
            }
        yield "status", f"Judging the relevance of {len(items)} results..."
        started = time.monotonic()
        try:
            judgments = judge_relevance(searched, session, items, model, max(minima))
            judged, levels = [], {}
            for name, results, prefix, minimum, level in (
                ("recall", chat_results, "C", chat_min, recall_relevance),
                ("web", web_results, "W", web_min, web_relevance),
                ("papers", paper_results, "P", papers_min, papers_relevance),
            ):
                if minimum is not None:
                    apply_relevance(results, prefix, judgments, minimum)
                    judged += results
                    levels |= {f"{name}_level": level, f"{name}_min_score": minimum}
            slots["filter"] = {
                "model": model,
                **levels,
                "judged": len(judgments),
                "kept": sum(r.get("relevance", {}).get("kept", False) for r in judged),
                "seconds": round(time.monotonic() - started, 1),
            }
        except Exception as error:  # bad JSON, model error: show everything rather than nothing
            notices.append(f"Relevance filter failed ({error}); showing all results.")
            yield "notice", notices[-1]
    if (
        chat_results
        and eligible > len(chat_results)
        and kept(chat_results)[-1:] == chat_results[-1:]
    ):
        notices.append(
            f"The last of the {len(chat_results)} chats considered was also kept, so more of "
            f"your {eligible} rated chats may be relevant."
        )
        yield "notice", notices[-1]
    if web_results is not None:
        used = kept(web_results)
        retrieved.append(format_web_context(used, shown, len(web_results) - len(used)))
        sources += web_sources(used)
        slots["web"] = web_results
    if paper_results is not None:
        used = kept(paper_results)
        retrieved.append(format_papers_context(used, shown, len(paper_results) - len(used)))
        sources += paper_sources(used)
        slots["papers"] = paper_results
    if chat_results is not None:
        slots["recalled_chats"] = chat_results
    system, memory_items = build_context(
        session,
        retrieved="\n\n".join(r for r in retrieved if r),
        memory=use_memory,
        relevant_chats=kept(chat_results or []),
        recent_sessions=RECENT_WITH_RECALL if use_recall else 5,
    )
    yield "context", {"options": options, "context": memory_items, **slots}
    add_message(session, "user", prompt)
    thinking, answer = "", ""
    try:
        for kind, text in stream_reply(model_messages(session, system), model):
            if kind == "thinking":
                thinking += text
            else:
                answer += text
            yield kind, text
    except BaseException:  # includes a closed connection (GeneratorExit)
        session["messages"].pop()
        raise
    add_message(
        session,
        BOT,
        answer,
        thinking,
        sources,
        shown,
        options=options,
        context=memory_items,
        context_chars=len(system),
        notices=notices,
        **slots,
    )
    save_session(session)
