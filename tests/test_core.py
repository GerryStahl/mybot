import json
import sys
from pathlib import Path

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
    assert core.library_sources(results) == ["(Stahl, 2026, p. 3) Group Cognition"]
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

    events = list(core.chat_turn(session, "and why?", use_memory=False, use_library=True))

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
            session, "q?", use_memory=False, use_web=True, use_papers=True, relevance="off"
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
            session, "again", use_memory=False, use_web=True, use_papers=True, relevance="off"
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


def test_assistant_message_slots_are_ordered_and_empty_ones_dropped():
    session = core.new_session()
    core.add_message(session, "user", "q")
    core.add_message(
        session,
        "assistant",
        "the answer",
        thinking="hmm",
        sources=["s"],
        papers=[],  # searched, found nothing: kept
        web=None,
        notices=[],
        options={"memory": True},
    )
    user, assistant = session["messages"]
    assert list(user) == ["role", "time", "content"]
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


def test_older_chats_load_with_the_answer_under_response(tmp_path):
    old = core.new_session()
    old["messages"] = [
        {"role": "user", "content": "q", "time": "t"},
        {"role": "assistant", "content": "a", "time": "t", "thinking": "hmm", "sources": ["s"]},
    ]
    core.save_session(old, tmp_path)
    loaded = core.load_session(old["id"], tmp_path)
    assert list(loaded["messages"][1]) == ["role", "time", "thinking", "response", "sources"]
    assert core.message_text(loaded["messages"][1]) == "a"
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
    events = list(core.chat_turn(session, "what?", use_memory=True, use_library=True))

    context = next(text for kind, text in events if kind == "context")
    assert context["options"]["library"] and context["memory"] == [{"kind": "identity"}]
    saved = session["messages"][-1]
    assert saved["options"] == {
        "memory": True,
        "library": True,
        "web": False,
        "papers": False,
        "filter": "strict",
        "user": "Ann",
        "model": core.MODEL,
    }
    assert saved["library"][0]["passages"] == [{"cite": "(Stahl, 2026, p. 1)", "text": "passage"}]
    assert saved["memory"] == [{"kind": "identity"}] and saved["context_chars"] == len("SYSTEM")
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
            session, "q?", use_memory=False, use_web=True, use_papers=True, relevance="balanced"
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
    assert saved["filter"]["min_score"] == 2 and saved["filter"]["level"] == "balanced"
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
    assert saved["filter"]["level"] == "strict" and saved["filter"]["min_score"] == 3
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
