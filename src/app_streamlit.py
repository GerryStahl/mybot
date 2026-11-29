"""Streamlit chat front end for MYbot. Run: streamlit run src/app_streamlit.py"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

st.set_page_config(page_title="MYbot", page_icon="🤖", layout="wide")

if "session" not in st.session_state:
    st.session_state.session = core.new_session()
session = st.session_state.session

with st.sidebar:
    st.title("MYbot")
    st.caption(f"Local model: `{core.MODEL}`")
    if st.button("New chat", use_container_width=True):
        st.session_state.session = core.new_session(session["user"])
        st.rerun()
    core.load_profile(session["user"])  # creates an empty profile file to edit if missing
    users = core.list_users()
    session["user"] = st.selectbox(
        "Talking with", users, index=users.index(core.slug(session["user"]))
    )
    with st.form("add_person", clear_on_submit=True, border=False):
        new_user = st.text_input("Add a person", placeholder="Name")
        if st.form_submit_button("Add") and new_user.strip():
            session["user"] = core.slug(new_user)
            core.load_profile(session["user"])
            st.rerun()
    st.markdown("**Options for your next message**")
    use_memory = st.checkbox(
        "Use context",
        value=True,
        help="Adds MYbot's self-model, your profile and earlier sessions.",
    )
    use_recall = st.checkbox(
        "Recall relevant past chats",
        value=False,
        help="Finds earlier chats about your question and adds the relevant ones to MYbot's "
        'context. Only chats you rated above 3 (the "rating" in the chat\'s history file, 1-9, '
        "default 5) are considered.",
    )
    recall_relevance = st.selectbox(
        "Chat recall level",
        ["balanced", "strict", "off"],
        format_func=lambda level: {
            "balanced": "Balanced: also related chats",
            "strict": "Strict: only direct hits",
            "off": "Off: keep the closest chats",
        }[level],
        help="Set apart from the relevance filter, which applies to web and paper results. "
        "While you have few chats, Off adds the 10 closest ones.",
    )
    use_library = st.checkbox(
        "Search the ijCSCL and e-library documents",
        value=False,
        disabled=not core.library_available(),
        help="Click here to search the ijCSCL articles and Gerry Stahl's e-library as part of "
        "your question. MYbot then answers from the passages found and cites them.",
    )
    use_web = st.checkbox(
        "Search the web",
        value=False,
        help="Gives MYbot titles, links and snippets from the open web (needs SearXNG: "
        "scripts/start_searxng.sh). Your question is sent to outside search engines.",
    )
    use_papers = st.checkbox(
        "Find papers",
        value=False,
        help="Lists scholarly works with citations and links: OpenAlex, ERIC, Semantic Scholar, "
        "Crossref, arXiv, JSTOR. Often best as a follow-up. Your question is sent to those "
        "services.",
    )
    relevance = st.selectbox(
        "Relevance filter",
        ["strict", "balanced", "off"],
        format_func=lambda level: {
            "strict": "Strict: only direct hits",
            "balanced": "Balanced: also related",
            "off": "Off: show everything",
        }[level],
        help="The model scores each web and paper result against your question "
        "and the chat so far, and drops the rest (adds about 10 seconds). Dropped ones stay "
        "listed under Filtered out.",
    )
    st.divider()
    st.subheader("History")
    for item in core.list_sessions():
        label = item["title"]
        if st.button(label, key=item["id"], use_container_width=True, help=item["created"]):
            st.session_state.session = core.load_session(item["id"])
            st.session_state.session.setdefault("user", core.DEFAULT_USER)
            st.rerun()


def render_context(items: list[dict]) -> None:
    names = {"identity": "Identity", "self-model": "Self-model", "profile": "Profile"}
    for item in items:
        if item["kind"] in ("earlier_session", "relevant_chat"):
            label = "Relevant" if item["kind"] == "relevant_chat" else "Earlier"
            what = f"{label} chat: {item['title']} ({item['created']})"
        else:
            what = f"{names.get(item['kind'], item['kind'])}: {item['source']}"
        st.markdown(f"- {what}, {item['chars']} characters")
        if item.get("content"):
            st.json(item["content"], expanded=False)


def render_result(kind: str, n: int, r: dict) -> None:
    relevance = r.get("relevance")
    score = f" (relevance {relevance['score']})" if relevance else ""
    if kind == "RAG":
        shown = f" (score {r['score']})" if "score" in r else ""
        st.markdown(f"{n}. **{r.get('cite', '')}** {r.get('title', '')}{shown}")
        st.caption(r.get("reference", ""))
        for passage in r.get("passages", []):
            st.markdown(f"> {passage['text']}")
    elif kind == "recalled_chats":
        st.markdown(
            f"{n}. **{r['title']}** ({r['created'][:10]}, rating {r['rating']}, "
            f"similarity {r['similarity']}){score}"
        )
    elif kind == "web":
        st.markdown(f"{n}. [{r['title']}]({r['url']}){score}")
        st.caption(r.get("snippet", ""))
    else:
        st.markdown(f"{n}. {r['reference']}{score}")
        cited = f", cited by {r['cited_by']}" if r.get("cited_by") else ""
        st.caption(f"{r['source']}{cited} – {r.get('abstract', '')}")


def render_results(kind: str, results: list[dict]) -> None:
    """Results in rank order; with the relevance filter on, dropped ones are listed apart."""
    judged = any("relevance" in r for r in results)
    used = [r for r in results if r.get("relevance", {}).get("kept", True)]
    dropped = [r for r in results if not r.get("relevance", {}).get("kept", True)]
    if not used:
        st.caption("No relevant results." if judged else "No results.")
    for n, r in enumerate(used, 1):
        render_result(kind, n, r)
    if dropped:
        with st.expander(f"Filtered out ({len(dropped)})"):
            for n, r in enumerate(dropped, 1):
                render_result(kind, n, r)
                st.caption(r["relevance"].get("reason", ""))


def render(message: dict) -> None:
    """A user message, or a MYbot record: the response is always shown, each slot opens."""
    with st.chat_message("user" if message["role"] == "user" else "assistant"):
        if message["role"] == "user":
            st.markdown(message["query"])
            return
        options = message.get("options", {})
        if options:
            chosen = [k for k in ("context", "recall", "RAG", "web", "papers") if options.get(k)]
            if options.get("recall") and options.get("recall_filter"):
                chosen[chosen.index("recall")] = f"recall: {options['recall_filter']}"
            if options.get("filter") not in (None, "off") and (options["web"] or options["papers"]):
                chosen.append(f"filter: {options['filter']}")
            st.caption(f"Options: {', '.join(chosen) or 'none'} · talking with {options['user']}")
        if message.get("searched_for"):
            st.caption(f"Searched for: {message['searched_for']}")
        for notice in message.get("notices", []):
            st.warning(notice)
        if message.get("context"):
            count = len(message["context"])
            with st.expander(f"Context ({count} document{'s' * (count != 1)})"):
                render_context(message["context"])
        for key, label in (
            ("recalled_chats", "Recalled chats"),
            ("RAG", "RAG"),
            ("web", "Web search"),
            ("papers", "Papers"),
        ):
            if key in message or options.get(key):
                results = message.get(key, [])
                kept = [r for r in results if r.get("relevance", {}).get("kept", True)]
                count = (
                    f"{len(kept)} of {len(results)} kept"
                    if any("relevance" in r for r in results)
                    else str(len(results))
                )
                with st.expander(f"{label} ({count})"):
                    render_results(key, results)
        if message.get("thinking"):
            with st.expander("Thinking"):
                st.markdown(message["thinking"])
        st.markdown(core.message_text(message))
        if message.get("sources"):
            with st.expander(f"Sources ({len(message['sources'])})"):
                st.markdown("\n".join(f"- {source}" for source in message["sources"]))


st.header(session["title"])
for message in session["messages"]:
    render(message)

left = core.MAX_QUESTIONS - core.question_count(session)
if left <= 0:
    st.info(f"This chat has reached {core.MAX_QUESTIONS} questions. Start a new chat to continue.")
elif prompt := st.chat_input(
    f"Message MYbot ({left} question{'s' * (left != 1)} left in this chat)"
):
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        status = st.empty()
        think_slot = st.expander("Thinking", expanded=True).empty()
        answer_slot = st.empty()
        thinking, answer = "", ""
        try:
            with st.spinner(
                "Searching..."
                if use_recall or use_library or use_web or use_papers
                else "Thinking..."
            ):
                turn = core.chat_turn(
                    session,
                    prompt,
                    use_memory,
                    use_library,
                    use_web,
                    use_papers,
                    relevance,
                    use_recall=use_recall,
                    recall_relevance=recall_relevance,
                )
                kind, text = next(turn, ("", ""))
            for kind, text in [(kind, text), *turn]:
                if kind == "status":
                    status.caption(text)
                elif kind == "searched":
                    st.caption(f"Searched for: {text}")
                elif kind == "notice":
                    st.warning(text)
                elif kind == "thinking":
                    status.empty()
                    thinking += text
                    think_slot.markdown(thinking)
                elif kind == "content":
                    answer += text
                    answer_slot.markdown(answer + "▌")
            answer_slot.markdown(answer)
        except Exception as error:  # Ollama not running, model missing, etc.
            answer_slot.error(f"Could not get a reply from Ollama: {error}")
            st.stop()
    st.rerun()
