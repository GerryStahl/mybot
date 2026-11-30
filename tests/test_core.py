import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import core  # noqa: E402


def test_session_roundtrip_keeps_thinking(tmp_path):
    session = core.new_session()
    core.add_message(session, "user", "  What is\n a mixture of experts?  ")
    core.add_message(session, "assistant", "A routed network.", thinking="Let me think.")
    core.save_session(session, tmp_path)

    loaded = core.load_session(session["id"], tmp_path)
    assert loaded["title"] == "What is a mixture of experts?"
    assert loaded["messages"][1]["thinking"] == "Let me think."
    assert core.list_sessions(tmp_path)[0]["id"] == session["id"]


def test_model_messages_drops_thinking_and_time():
    session = core.new_session()
    core.add_message(session, "user", "hi")
    core.add_message(session, "assistant", "hello", thinking="hmm")
    assert core.model_messages(session) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def _chat(history_dir, title, created, reply="ok", thinking=""):
    session = core.new_session()
    session["created"] = created
    core.add_message(session, "user", title)
    core.add_message(session, "assistant", reply, thinking=thinking)
    core.save_session(session, history_dir)
    return session


def test_recall_skips_current_orders_newest_first_and_includes_thinking(tmp_path):
    old = _chat(tmp_path, "old topic", "2026-01-01T10:00:00")
    new = _chat(tmp_path, "new topic", "2026-02-01T10:00:00", thinking="pondering " * 100)
    current = _chat(tmp_path, "current topic", "2026-03-01T10:00:00")

    text = core.recall_sessions(current["id"], tmp_path, max_thinking=20)
    assert "current topic" not in text
    assert text.index("new topic") < text.index("old topic")
    assert "(thinking) pondering" in text and "pondering " * 5 not in text
    assert old["id"] != new["id"]


def test_recall_respects_char_budget(tmp_path):
    for i in range(5):
        _chat(tmp_path, f"topic {i}", f"2026-01-0{i + 1}T10:00:00", reply="x" * 500)
    assert len(core.recall_sessions("none", tmp_path, max_chars=700)) <= 700


def test_system_prompt_combines_identity_profile_self_and_memory(tmp_path):
    modelfile = tmp_path / "Modelfile"
    modelfile.write_text('FROM x\nSYSTEM """You are MYbot."""\n')
    memory, personality, history = tmp_path / "memory", tmp_path / "personality", tmp_path / "h"
    (memory / "profiles").mkdir(parents=True)
    (memory / "profiles" / "Ann.json").write_text('{"interests": ["Go", "chess"]}')
    _chat(history, "earlier question", "2026-01-01T10:00:00")

    session = core.new_session("Ann")
    prompt = core.build_system_prompt(session, history, memory, personality, modelfile)

    assert prompt.startswith("You are MYbot.")
    assert "(Ann)" in prompt and "interests: Go, chess" in prompt
    assert "earlier question" in prompt
    assert (personality / "self.json").exists()  # default self-model is created for editing
    assert core.list_users(memory) == ["Ann"]


def test_model_messages_prepends_system_only_when_given():
    session = core.new_session()
    core.add_message(session, "user", "hi")
    assert core.model_messages(session, "ctx")[0] == {"role": "system", "content": "ctx"}
    assert core.model_messages(session)[0]["role"] == "user"


def test_library_context_numbers_passages_and_lists_sources():
    results = [
        {
            "cite": "(Stahl, 2026, p. 3)",
            "title": "Group Cognition",
            "reference": "Stahl, G. (2026). Group Cognition.",
            "passages": [{"cite": "(Stahl, 2026, p. 3)", "text": "Groups can think."}],
            "note": "Search note: x",
        }
    ]
    context = core.format_library_context(results)
    assert "[1] (Stahl, 2026, p. 3) - Stahl, G. (2026). Group Cognition." in context
    assert "Groups can think." in context and "Search note: x" in context
    assert core.library_sources(results) == ["Stahl, G. (2026). Group Cognition."]
    assert core.format_library_context([]) == ""


def test_system_prompt_without_memory_keeps_identity_and_library(tmp_path):
    modelfile = tmp_path / "Modelfile"
    modelfile.write_text('SYSTEM """You are MYbot."""\n')
    prompt = core.build_system_prompt(
        core.new_session(), tmp_path, tmp_path, tmp_path, modelfile, retrieved="LIB", memory=False
    )
    assert prompt == "You are MYbot.\n\nLIB"


def test_sources_are_saved_on_the_message_only_when_given():
    session = core.new_session()
    core.add_message(session, "assistant", "a", sources=["(Stahl, 2026) X"])
    core.add_message(session, "assistant", "b")
    assert session["messages"][0]["sources"] == ["(Stahl, 2026) X"]
    assert "sources" not in session["messages"][1]


def _fake_turn(monkeypatch, fail=False):
    """Replace Ollama and the library search; return the prompts and queries they received."""
    seen = {"messages": [], "queries": []}

    def fake_stream(messages, model=core.MODEL):
        seen["messages"].append(messages)
        if fail:
            raise ConnectionError("no ollama")
        yield "thinking", "hmm"
        yield "content", "An answer."

    def fake_search(query, **kwargs):
        seen["queries"].append(query)
        return [
            {
                "group": "book",
                "cite": "(Stahl, 2026, p. 1)",
                "title": "T",
                "reference": "R",
                "passages": [{"cite": "(Stahl, 2026, p. 1)", "text": "passage"}],
            }
        ]

    monkeypatch.setattr(core, "stream_reply", fake_stream)
    monkeypatch.setattr(core, "search_library", fake_search)
    return seen


def test_chat_turn_follow_up_is_rewritten_for_search_and_saved(monkeypatch):
    saved = []
    seen = _fake_turn(monkeypatch)
    monkeypatch.setattr(core, "save_session", lambda s: saved.append(s["id"]))
    monkeypatch.setattr(core, "standalone_question", lambda q, s, m=core.MODEL: "standalone " + q)
    session = core.new_session()
    core.add_message(session, "user", "first")
    core.add_message(session, "assistant", "reply")

    events = list(core.chat_turn(session, "and why?", use_memory=False, use_elibrary=True))

    assert events[0] == ("searched", "standalone and why?")
    assert seen["queries"] == ["standalone and why?"]
    system = seen["messages"][0][0]
    assert system["role"] == "system" and "passage" in system["content"]
    assert [m["content"] for m in seen["messages"][0][1:]] == ["first", "reply", "and why?"]
    last = session["messages"][-1]
    assert last["searched_for"] == "standalone and why?" and last["sources"]
    assert last["thinking"] == "hmm" and saved == [session["id"]]


def test_chat_turn_failure_leaves_session_unchanged(monkeypatch):
    _fake_turn(monkeypatch, fail=True)
    session = core.new_session()
    try:
        list(core.chat_turn(session, "hi", use_memory=False))
    except ConnectionError:
        pass
    assert session["messages"] == []


def test_chat_turn_stops_at_question_limit(monkeypatch):
    _fake_turn(monkeypatch)
    session = core.new_session()
    for i in range(core.MAX_QUESTIONS):
        core.add_message(session, "user", f"q{i}")
        core.add_message(session, "assistant", "a")
    try:
        list(core.chat_turn(session, "one more", use_memory=False))
        raise AssertionError("expected ConversationLimitError")
    except core.ConversationLimitError:
        assert core.question_count(session) == core.MAX_QUESTIONS


def test_standalone_question_skips_the_model_without_history(monkeypatch):
    monkeypatch.setattr(core.ollama, "chat", lambda **kw: (_ for _ in ()).throw(AssertionError))
    assert core.standalone_question("What is X?", core.new_session()) == "What is X?"


def test_format_history_keeps_only_last_pairs():
    session = core.new_session()
    for i in range(5):
        core.add_message(session, "user", f"q{i}")
        core.add_message(session, "assistant", f"a{i}")
    text = core.format_history(session, turns=2)
    assert "q3" in text and "a4" in text and "q2" not in text


def test_chat_turn_with_web_and_papers_adds_results_sources_and_survives_failures(monkeypatch):
    seen = _fake_turn(monkeypatch)
    monkeypatch.setattr(core, "save_session", lambda s: None)
    monkeypatch.setattr(core, "standalone_question", lambda q, s, m=core.MODEL: q)
    page = {"title": "A page", "url": "https://x.org/a", "snippet": "snippet text"}
    paper = {
        "cite": "(Stahl, 2006)",
        "reference": "Stahl, G. (2006). Group cognition. https://doi.org/10.1/x",
        "url": "https://doi.org/10.1/x",
        "open_access_url": None,
        "abstract": "An abstract.",
        "cited_by": 12,
    }
    monkeypatch.setattr(core, "search_web", lambda q: [page])
    monkeypatch.setattr(core, "search_papers", lambda q: ([paper], ["JSTOR"]))
    session = core.new_session()
    events = list(
        core.chat_turn(
            session,
            "q?",
            use_memory=False,
            use_web=True,
            use_papers=True,
            web_relevance="off",
            papers_relevance="off",
        )
    )

    system = seen["messages"][0][0]["content"]
    assert "[W1] A page - https://x.org/a" in system and "snippet text" in system
    assert "[P1] (Stahl, 2006) Stahl, G. (2006)" in system and "An abstract." in system
    assert session["messages"][-1]["sources"] == ["A page - https://x.org/a", paper["reference"]]
    assert ("notice", "Some paper sources did not answer: JSTOR.") in events

    def offline(q):
        raise ConnectionError("SearXNG is not running")

    monkeypatch.setattr(core, "search_web", offline)
    monkeypatch.setattr(core, "search_papers", offline)
    events = list(
        core.chat_turn(
            session,
            "again",
            use_memory=False,
            use_web=True,
            use_papers=True,
            web_relevance="off",
            papers_relevance="off",
        )
    )
    assert [k for k, _ in events].count("notice") == 2
    assert "do not claim to have searched" in seen["messages"][1][0]["content"]
    assert session["messages"][-1]["response"] == "An answer."


def test_malformed_profile_json_gives_a_clear_error(tmp_path):
    (tmp_path / "profiles").mkdir()
    (tmp_path / "profiles" / "Ann.json").write_text('{"notes": ["a" "b"]}')
    try:
        core.load_profile("Ann", tmp_path)
        raise AssertionError("expected ValueError")
    except ValueError as error:
        assert "Ann.json" in str(error) and "not valid JSON" in str(error)


def test_mybot_message_slots_are_ordered_and_empty_ones_dropped():
    session = core.new_session()
    core.add_message(session, "user", "q")
    core.add_message(
        session,
        "MYbot",
        "the answer",
        thinking="hmm",
        sources=["s"],
        papers=[],  # searched, found nothing: kept
        web=None,
        notices=[],
        options={"context": True},
    )
    user, assistant = session["messages"]
    assert list(user) == ["role", "time", "query"]
    assert assistant["role"] == "MYbot"
    assert list(assistant) == [
        "role",
        "time",
        "options",
        "papers",
        "thinking",
        "response",
        "sources",
    ]
    try:
        core.add_message(session, "assistant", "x", bogus=1)
        raise AssertionError("expected TypeError")
    except TypeError:
        pass


def test_older_chats_load_with_current_names(tmp_path):
    old = core.new_session()
    old["messages"] = [
        {"role": "user", "content": "q", "time": "t"},
        {
            "role": "assistant",
            "content": "a",
            "time": "t",
            "options": {"memory": True, "library": False},
            "memory": [{"kind": "identity"}],
            "library": [],
            "thinking": "hmm",
            "sources": ["s"],
        },
    ]
    core.save_session(old, tmp_path)
    loaded = core.load_session(old["id"], tmp_path)
    user, bot = loaded["messages"]
    assert user["query"] == "q" and "content" not in user
    assert list(bot) == [
        "role",
        "time",
        "options",
        "context",
        "RAG",
        "thinking",
        "response",
        "sources",
    ]
    assert bot["role"] == "MYbot" and bot["options"] == {"context": True, "RAG": False}
    assert core.message_text(bot) == "a"
    assert core.model_messages(loaded)[1] == {"role": "assistant", "content": "a"}


def test_build_context_lists_each_document_that_went_into_the_prompt(tmp_path):
    modelfile = tmp_path / "Modelfile"
    modelfile.write_text('SYSTEM """You are MYbot."""\n')
    memory, personality, history = tmp_path / "memory", tmp_path / "personality", tmp_path / "h"
    (memory / "profiles").mkdir(parents=True)
    (memory / "profiles" / "Ann.json").write_text('{"interests": ["Go"]}')
    earlier = _chat(history, "earlier question", "2026-01-01T10:00:00")

    session = core.new_session("Ann")
    prompt, items = core.build_context(session, history, memory, personality, modelfile)
    assert [i["kind"] for i in items] == ["identity", "self-model", "profile", "earlier_session"]
    assert items[2]["content"] == {"interests": ["Go"]} and items[2]["user"] == "Ann"
    assert items[3]["session_id"] == earlier["id"] and items[3]["chars"] > 0
    assert items[0]["chars"] == len("You are MYbot.") and "interests: Go" in prompt

    _, bare = core.build_context(session, history, memory, personality, modelfile, memory=False)
    assert [i["kind"] for i in bare] == ["identity"]


def test_chat_turn_saves_each_option_in_its_own_slot(monkeypatch):
    _fake_turn(monkeypatch)
    monkeypatch.setattr(core, "save_session", lambda s: None)
    monkeypatch.setattr(core, "build_context", lambda s, **kw: ("SYSTEM", [{"kind": "identity"}]))
    session = core.new_session("Ann")
    events = list(core.chat_turn(session, "what?", use_memory=True, use_elibrary=True))

    context = next(text for kind, text in events if kind == "context")
    assert context["options"]["elibrary"] and context["context"] == [{"kind": "identity"}]
    saved = session["messages"][-1]
    assert saved["options"] == {
        "context": True,
        "ijcscl": False,
        "elibrary": True,
        "web": False,
        "papers": False,
        "ai_papers": False,
        "recall": False,
        "recall_filter": "balanced",
        "ijcscl_filter": "balanced",
        "elibrary_filter": "balanced",
        "ai_papers_filter": "balanced",
        "web_filter": "strict",
        "papers_filter": "strict",
        "user": "Ann",
        "model": core.MODEL,
    }
    assert saved["elibrary"][0]["passages"] == [{"cite": "(Stahl, 2026, p. 1)", "text": "passage"}]
    assert "ijcscl" not in saved
    assert saved["context"] == [{"kind": "identity"}] and saved["context_chars"] == len("SYSTEM")
    assert saved["thinking"] == "hmm" and saved["response"] == "An answer."
    assert "web" not in saved and "papers" not in saved


def _fake_judge(monkeypatch, scores, reasons=None, fail=False):
    def judge(question, session, items, model=core.MODEL, minimum=3):
        if fail:
            raise ValueError("bad json")
        return {
            label: {"score": scores[label], "reason": (reasons or {}).get(label, "")}
            for label in items
        }

    monkeypatch.setattr(core, "judge_relevance", judge)


def _filter_setup(monkeypatch):
    seen = _fake_turn(monkeypatch)
    monkeypatch.setattr(core, "save_session", lambda s: None)
    monkeypatch.setattr(core, "standalone_question", lambda q, s, m=core.MODEL: q)
    monkeypatch.setattr(
        core,
        "search_web",
        lambda q: [{"title": "On topic", "url": "https://a.org", "snippet": "s1"}],
    )
    papers = [
        {
            "cite": "(A, 2020)",
            "reference": "A. (2020). Good paper. https://doi.org/1",
            "url": "https://doi.org/1",
            "source": "OpenAlex",
            "abstract": "good",
            "open_access_url": None,
            "cited_by": None,
        },
        {
            "cite": "(B, 2021)",
            "reference": "B. (2021). Hearing study. https://doi.org/2",
            "url": "https://doi.org/2",
            "source": "ERIC",
            "abstract": "ears",
            "open_access_url": None,
            "cited_by": None,
        },
    ]
    monkeypatch.setattr(core, "search_papers", lambda q: (papers, []))
    return seen


def test_relevance_filter_keeps_only_strong_results_and_records_all(monkeypatch):
    seen = _filter_setup(monkeypatch)
    _fake_judge(monkeypatch, {"W1": 3, "P1": 2, "P2": 1}, {"P2": "About hearing, not the topic"})
    session = core.new_session()
    events = list(
        core.chat_turn(
            session,
            "q?",
            use_memory=False,
            use_web=True,
            use_papers=True,
            web_relevance="balanced",
            papers_relevance="balanced",
        )
    )

    system = seen["messages"][0][0]["content"]
    assert "Good paper" in system and "On topic" in system and "Hearing study" not in system
    saved = session["messages"][-1]
    assert [r["relevance"]["kept"] for r in saved["papers"]] == [True, False]
    assert saved["papers"][1]["relevance"] == {
        "score": 1,
        "kept": False,
        "reason": "About hearing, not the topic",
    }
    assert saved["web"][0]["relevance"]["score"] == 3
    assert saved["sources"] == [
        "On topic - https://a.org",
        "A. (2020). Good paper. https://doi.org/1",
    ]
    assert saved["filter"]["judged"] == 3 and saved["filter"]["kept"] == 2
    assert saved["filter"]["web_min_score"] == 2 and saved["filter"]["web_level"] == "balanced"
    assert saved["filter"]["papers_min_score"] == 2
    assert ("status", "Judging the relevance of 3 results...") in events


def test_relevance_filter_failure_shows_everything_with_a_notice(monkeypatch):
    seen = _filter_setup(monkeypatch)
    _fake_judge(monkeypatch, {}, fail=True)
    session = core.new_session()
    events = list(core.chat_turn(session, "q?", use_memory=False, use_papers=True))
    assert any(k == "notice" and "Relevance filter failed" in t for k, t in events)
    assert "Hearing study" in seen["messages"][0][0]["content"]
    assert "filter" not in session["messages"][-1]
    assert "relevance" not in session["messages"][-1]["papers"][0]


def test_when_everything_is_filtered_out_the_model_is_told_so(monkeypatch):
    seen = _filter_setup(monkeypatch)
    _fake_judge(monkeypatch, {"P1": 0, "P2": 1})
    list(core.chat_turn(_s := core.new_session(), "q?", use_memory=False, use_papers=True))
    assert "all were judged not relevant" in seen["messages"][0][0]["content"]
    assert [r["relevance"]["kept"] for r in _s["messages"][-1]["papers"]] == [False, False]


def test_judge_relevance_parses_scores_and_reasons(monkeypatch):
    reply = {"scores": {"P1": 3, "P2": 0}, "reasons": {"P2": "unrelated"}}

    class Message:
        content = json.dumps(reply)

    monkeypatch.setattr(core.ollama, "chat", lambda **kw: type("R", (), {"message": Message})())
    out = core.judge_relevance("q", core.new_session(), {"P1": "a", "P2": "b", "P3": "c"})
    assert out == {"P1": {"score": 3, "reason": ""}, "P2": {"score": 0, "reason": "unrelated"}}


def test_strict_level_keeps_only_direct_hits_and_tells_the_judge_the_threshold(monkeypatch):
    seen = _filter_setup(monkeypatch)
    _fake_judge(monkeypatch, {"W1": 3, "P1": 2, "P2": 0})
    session = core.new_session()
    list(core.chat_turn(session, "q?", use_memory=False, use_web=True, use_papers=True))
    saved = session["messages"][-1]
    assert [r["relevance"]["kept"] for r in saved["papers"]] == [False, False]
    assert saved["web"][0]["relevance"]["kept"] is True
    assert saved["filter"]["web_level"] == "strict" and saved["filter"]["web_min_score"] == 3
    assert "Good paper" not in seen["messages"][0][0]["content"]
    assert "below 3" in core.relevance_system(3) and "below 2" in core.relevance_system(2)


def test_without_duplicates_matches_arxiv_and_jstor_url_variants():
    papers = [
        {"url": "https://arxiv.org/abs/2605.00370"},
        {"url": "https://www.jstor.org/stable/48707477?ab_segments=x"},
    ]
    web = [
        {"url": "https://arxiv.org/html/2605.00370v2"},
        {"url": "https://www.jstor.org/stable/pdf/48707477.pdf"},
        {"url": "https://Example.com/a/?q=1"},
    ]
    assert core.without_duplicates(web, papers) == [{"url": "https://Example.com/a/?q=1"}]


def test_chat_turn_does_not_judge_or_list_a_web_result_twice(monkeypatch):
    _filter_setup(monkeypatch)
    monkeypatch.setattr(
        core,
        "search_web",
        lambda q: [
            {"title": "Dup", "url": "https://doi.org/1", "snippet": ""},
            {"title": "New", "url": "https://b.org", "snippet": ""},
        ],
    )
    paper = {
        "cite": "(A, 2020)",
        "reference": "A. (2020). Good paper. https://doi.org/1",
        "url": "https://doi.org/1",
        "source": "OpenAlex",
        "abstract": "",
        "open_access_url": None,
        "cited_by": None,
    }
    monkeypatch.setattr(core, "search_papers", lambda q: ([paper], []))
    judged = []

    def judge(question, session, items, model=core.MODEL, minimum=3):
        judged.extend(items)
        return {label: {"score": 3, "reason": ""} for label in items}

    monkeypatch.setattr(core, "judge_relevance", judge)
    session = core.new_session()
    list(core.chat_turn(session, "q?", use_memory=False, use_web=True, use_papers=True))
    assert judged == ["W1", "P1"]
    assert [r["title"] for r in session["messages"][-1]["web"]] == ["New"]


def test_history_file_stores_thinking_and_response_as_foldable_line_lists(tmp_path):
    session = core.new_session()
    core.add_message(session, "user", "q")
    text = "First line\n\nthird line after a blank\nends with newline\n"
    core.add_message(session, "assistant", text, thinking="one\ntwo", sources=["s"])
    path = core.save_session(session, tmp_path)

    saved = json.loads(path.read_text(encoding="utf-8"))["messages"][1]
    assert saved["thinking"] == ["one", "two", ""]
    assert saved["response"] == [*text.split("\n"), ""] and saved["sources"] == ["s"]
    loaded = core.load_session(session["id"], tmp_path)["messages"][1]
    assert loaded["response"] == text and loaded["thinking"] == "one\ntwo"
    assert session["messages"][1]["response"] == text  # saving does not change the live session


def test_history_files_with_plain_string_slots_still_load(tmp_path):
    old = {
        "id": "x",
        "title": "t",
        "created": "c",
        "messages": [{"role": "assistant", "time": "t", "thinking": "hmm", "response": "a\nb"}],
    }
    (tmp_path / "x.json").write_text(json.dumps(old))
    message = core.load_session("x", tmp_path)["messages"][0]
    assert message["thinking"] == "hmm" and message["response"] == "a\nb"


def test_chats_have_a_rating_that_defaults_to_5(tmp_path):
    session = core.new_session()
    assert list(session)[-2:] == ["rating", "messages"] and session["rating"] == 5
    old = {"id": "o", "model": "m", "title": "t", "created": "c", "messages": []}
    (tmp_path / "o.json").write_text(json.dumps(old))
    loaded = core.load_session("o", tmp_path)
    assert list(loaded) == ["id", "model", "title", "rating", "created", "messages"]
    bad = {**old, "id": "b", "rating": 11}
    (tmp_path / "b.json").write_text(json.dumps(bad))
    assert {s["id"]: s["rating"] for s in core.list_sessions(tmp_path)} == {"o": 5, "b": 5}


def _fake_embeddings(monkeypatch):
    """Embed a text as a direction by the topic word it contains; return the texts embedded."""
    embedded = []

    def embed(texts, prefix):
        embedded.extend(texts)
        return [[float("cats" in t), float("dogs" in t), 0.1] for t in texts]

    monkeypatch.setattr(core, "_embed", embed)
    return embedded


def test_find_relevant_chats_ranks_by_similarity_and_skips_low_rated_and_current(
    tmp_path, monkeypatch
):
    embedded = _fake_embeddings(monkeypatch)
    cats = _chat(tmp_path, "all about cats", "2026-01-01T10:00:00")
    _chat(tmp_path, "all about dogs", "2026-01-02T10:00:00")
    hated = _chat(tmp_path, "cats again", "2026-01-03T10:00:00")
    current = _chat(tmp_path, "cats now", "2026-01-04T10:00:00")
    for chat, rating in ((hated, 3), (cats, 9)):
        core.save_session({**chat, "rating": rating}, tmp_path)
    index = tmp_path / "index" / "chats.json"

    results, digests, eligible = core.find_relevant_chats(
        "cats?", current["id"], tmp_path, index, limit=2
    )
    assert eligible == 2
    assert [r["title"] for r in results] == ["all about cats", "all about dogs"]
    assert results[0]["rating"] == 9 and results[0]["similarity"] > results[1]["similarity"]
    assert "all about cats" in digests[cats["id"]] and hated["id"] not in digests
    assert sum("about" in t for t in embedded) == 2  # the two eligible chats, once each

    embedded.clear()
    core.find_relevant_chats("dogs?", current["id"], tmp_path, index)
    assert embedded == ["dogs?"]  # the chat embeddings came from the cache


def test_chat_turn_recalls_kept_chats_into_the_context(monkeypatch):
    seen = _filter_setup(monkeypatch)
    chats = [
        {"session_id": "a", "title": "About X", "created": "2026-01-01T10:00:00", "rating": 7,
         "similarity": 0.9},
        {"session_id": "b", "title": "About Y", "created": "2026-01-02T10:00:00", "rating": 5,
         "similarity": 0.5},
    ]  # fmt: skip
    monkeypatch.setattr(
        core,
        "find_relevant_chats",
        lambda q, current: (chats, {"a": "X digest", "b": "Y digest"}, 9),
    )
    _fake_judge(monkeypatch, {"C1": 3, "C2": 1}, {"C2": "Different topic"})
    included = {}

    def fake_context(session, **kw):
        included["chats"] = kw["relevant_chats"]
        return "SYSTEM", []

    monkeypatch.setattr(core, "build_context", fake_context)
    session = core.new_session()
    list(core.chat_turn(session, "q?", use_memory=False, use_recall=True))

    assert [c["session_id"] for c in included["chats"]] == ["a"]
    saved = session["messages"][-1]
    assert saved["options"]["recall"] is True
    assert [c["relevance"]["kept"] for c in saved["recalled_chats"]] == [True, False]
    assert saved["filter"]["judged"] == 2 and saved["filter"]["kept"] == 1
    assert seen["messages"]


def test_failed_recall_is_reported_and_the_answer_goes_on(monkeypatch):
    _filter_setup(monkeypatch)

    def fail(question, current):
        raise ConnectionError("no embedding model")

    monkeypatch.setattr(core, "find_relevant_chats", fail)
    session = core.new_session()
    events = list(core.chat_turn(session, "q?", use_memory=False, use_recall=True))
    assert any(k == "notice" and "Recalling earlier chats failed" in t for k, t in events)
    assert "recalled_chats" not in session["messages"][-1]
    assert session["messages"][-1]["response"] == "An answer."


def test_build_context_adds_relevant_chats_without_repeating_recent_ones(tmp_path):
    modelfile = tmp_path / "Modelfile"
    modelfile.write_text('SYSTEM """You are MYbot."""\n')
    history = tmp_path / "h"
    recent = _chat(history, "recent topic", "2026-02-01T10:00:00")
    other = _chat(history, "other topic", "2026-01-01T10:00:00")
    chats = [
        {"session_id": s["id"], "title": s["title"], "created": s["created"], "rating": 8}
        for s in (recent, other)
    ]
    session = core.new_session()
    prompt, items = core.build_context(
        session, history, tmp_path, tmp_path, modelfile, memory=False, relevant_chats=chats
    )
    assert [i["kind"] for i in items] == ["identity", "relevant_chat", "relevant_chat"]
    assert "Earlier chats relevant" in prompt and "rated this chat 8 of 9" in prompt
    _, items = core.build_context(
        session, history, tmp_path, tmp_path, modelfile, relevant_chats=chats
    )
    assert [i["kind"] for i in items].count("relevant_chat") == 0  # both are recent already


def test_recall_level_is_separate_from_the_web_filter_and_warns_when_more_may_exist(
    monkeypatch,
):
    _filter_setup(monkeypatch)
    chats = [
        {"session_id": c, "title": c, "created": "2026-01-01T10:00:00", "rating": 5,
         "similarity": 0.5}
        for c in "ab"
    ]  # fmt: skip
    monkeypatch.setattr(
        core,
        "find_relevant_chats",
        lambda q, current: ([dict(c) for c in chats], {"a": "A", "b": "B"}, 30),
    )
    _fake_judge(monkeypatch, {"C1": 1, "C2": 1, "W1": 1, "P1": 3, "P2": 3})
    included = {}

    def fake_context(session, **kw):
        included.update(kw)
        return "SYSTEM", []

    monkeypatch.setattr(core, "build_context", fake_context)
    session = core.new_session()
    events = list(
        core.chat_turn(
            session,
            "q?",
            use_memory=False,
            use_web=True,
            use_papers=True,
            use_recall=True,
            recall_relevance="balanced",
        )
    )
    saved = session["messages"][-1]
    assert [c["relevance"]["kept"] for c in saved["recalled_chats"]] == [False, False]
    assert saved["web"][0]["relevance"]["kept"] is False  # strict for web, balanced for chats
    assert (
        saved["filter"]["web_level"] == "strict" and saved["filter"]["recall_level"] == "balanced"
    )
    assert saved["filter"]["recall_min_score"] == 2 and saved["filter"]["kept"] == 2
    assert included["recent_sessions"] == core.RECENT_WITH_RECALL
    assert not any("more of your" in t for k, t in events if k == "notice")

    session = core.new_session()
    events = list(
        core.chat_turn(session, "q?", use_memory=False, use_recall=True, recall_relevance="off")
    )
    assert [c["session_id"] for c in included["relevant_chats"]] == ["a", "b"]  # all kept
    assert "filter" not in session["messages"][-1]  # nothing to judge
    assert any(k == "notice" and "30 rated chats" in t for k, t in events)


def test_searcher_rereads_changed_references(tmp_path, monkeypatch):
    pytest.importorskip("bm25s")
    import library_search

    refs = tmp_path / "references.json"
    refs.write_text(json.dumps({"documents": [{"id": "a", "year": 2010}]}))
    monkeypatch.setattr(library_search, "REFS", refs)
    searcher = library_search.Searcher.__new__(library_search.Searcher)
    searcher.refs_stamp = None
    searcher.refresh_references()
    assert searcher.refs["a"]["year"] == 2010
    refs.write_text(json.dumps({"documents": [{"id": "a", "year": 1975}]}))
    searcher.refresh_references()
    assert searcher.refs["a"]["year"] == 1975
