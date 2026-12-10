import pytest

from bot.config import Budgets
from bot.context_builder import (
    build_context,
    choose_template,
    needs_full_attachment,
    render_turns,
)
from bot.models import Chunk, SlackFile, ThreadState, Turn

PERSONA = "You are Noah Bot. " * 50


def user(ts, text, author="alex", files=None):
    return Turn(role="user", text=text, ts=ts, author=author, files=files or [])


def bot(ts, text):
    return Turn(role="assistant", text=text, ts=ts)


def state():
    return ThreadState(thread_key="T:C:1")


def all_text(ctx):
    return "\n".join(m["content"] for m in ctx.messages)


def extras(ctx):
    """The trailing per-turn context message."""
    assert ctx.messages[-1]["content"].startswith("<context>")
    return ctx.messages[-1]["content"]


def question(ctx):
    return ctx.messages[-2]["content"]


def test_simple_question_layers_and_message_shape():
    ctx = build_context(persona=PERSONA, turns=[user("1", "Is this a good idea?")],
                        state=state(), budgets=Budgets())
    assert ctx.system == PERSONA  # sent as the first (system) message, byte-identical
    assert [m["role"] for m in ctx.messages] == ["user", "user"]
    assert all(isinstance(m["content"], str) for m in ctx.messages)
    # the question comes first; per-turn extras go in a trailing context message
    assert question(ctx) == "alex: Is this a good idea?"
    assert "<format>" in extras(ctx)
    assert ctx.state.topic == "Is this a good idea?" and ctx.state_changed
    assert set(ctx.layer_tokens) >= {"persona", "retrieval", "attachment", "history",
                                     "summary", "background", "question", "total"}


def test_last_turn_must_be_user():
    with pytest.raises(ValueError):
        build_context(persona=PERSONA, turns=[bot("1", "hi")], state=state(), budgets=Budgets())


def test_retrieved_examples_only_in_current_turn():
    chunks = [Chunk(content="Noah said X about team.", source="s1", tags={"sector": "ai"})]
    turns = [user("1", "first q"), bot("2", "first a"), user("3", "second q")]
    ctx = build_context(persona=PERSONA, turns=turns, state=state(), budgets=Budgets(),
                        retrieved=chunks)
    assert "<noah_examples>" in extras(ctx)
    for m in ctx.messages[:-1]:
        assert "<noah_examples>" not in m["content"]


def test_history_prefix_is_stable_between_turns():
    """Turn N+1 re-renders turn N's messages byte-identically (prompt caching)."""
    t1 = [user("1", "q1")]
    t2 = t1 + [bot("2", "a1"), user("3", "q2")]
    c1 = build_context(persona=PERSONA, turns=t1, state=state(), budgets=Budgets(),
                       retrieved=[Chunk("ex", "s")])
    c2 = build_context(persona=PERSONA, turns=t2, state=state(), budgets=Budgets())
    # turn 1's question message reappears unchanged; its extras message does not
    assert c2.messages[0] == c1.messages[0]
    assert [m["role"] for m in c2.messages] == ["user", "assistant", "user", "user"]
    assert "<context>" not in c2.messages[1]["content"] + c2.messages[2]["content"]


def test_assistant_turns_carry_empty_reasoning_field():
    """The Jais 3 chat template raises on assistant messages without a thinking field."""
    msgs = render_turns([user("1", "q"), bot("2", "a")])
    assert msgs[1] == {"role": "assistant", "content": "a", "reasoning_content": ""}
    assert "reasoning_content" not in msgs[0]


def test_consecutive_same_role_turns_merged_and_alternate():
    msgs = render_turns([user("1", "a", "alex"), user("2", "b", "sam"), bot("3", "c")])
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["content"] == "alex: a\n\nsam: b"


def test_history_starting_with_assistant_gets_placeholder_user():
    b = Budgets(history_compact_threshold=10, verbatim_turns=1)
    turns = [user("1", "x" * 200), bot("2", "y" * 200), user("3", "now?")]
    ctx = build_context(persona=PERSONA, turns=turns, state=state(), budgets=b,
                        summarize=lambda prev, new: "SUMMARY")
    assert ctx.messages[0]["role"] == "user"
    roles = [m["role"] for m in ctx.messages[:-1]]  # the trailing context message is extra
    assert all(roles[i] != roles[i + 1] for i in range(len(roles) - 1))


def test_rolling_summary_compacts_older_turns():
    calls = []

    def summarize(prev, new):
        calls.append((prev, new))
        return "Earlier: discussed FAKECO deck."

    b = Budgets(history_compact_threshold=100, verbatim_turns=2)
    turns = []
    for i in range(10):
        turns += [user(f"{2 * i + 1:03d}", f"question {i} " + "w" * 100),
                  bot(f"{2 * i + 2:03d}", f"answer {i} " + "z" * 100)]
    turns.append(user("999", "latest question"))
    ctx = build_context(persona=PERSONA, turns=turns, state=state(), budgets=b,
                        summarize=summarize)
    assert len(calls) == 1
    assert ctx.state.summary == "Earlier: discussed FAKECO deck."
    assert ctx.state.summarized_through_ts == "018"
    first = ctx.messages[0]["content"]
    assert first.startswith("<thread_summary>")
    text = all_text(ctx)
    assert "question 0" not in text and "answer 9" in text and "latest question" in text

    # next turn: nothing new to fold in yet -> no summarizer call, same summary used
    turns2 = turns + [bot("1000", "reply"), user("1001", "follow-up")]
    ctx2 = build_context(persona=PERSONA, turns=turns2, state=ctx.state, budgets=b,
                         summarize=summarize)
    assert len(calls) == 1
    assert ctx2.messages[0]["content"].startswith("<thread_summary>")


def test_summary_not_recomputed_while_under_threshold():
    calls = []
    b = Budgets(history_compact_threshold=1000, verbatim_turns=2)
    s = ThreadState(thread_key="k", summary="old summary", summarized_through_ts="005")
    turns = [user("001", "old"), bot("005", "old a"), user("006", "new q"), bot("007", "a"),
             user("008", "latest")]
    ctx = build_context(persona=PERSONA, turns=turns, state=s, budgets=b,
                        summarize=lambda p, n: calls.append(1) or "x")
    assert not calls
    text = all_text(ctx)
    assert "old summary" in text and "alex: old" not in text and "new q" in text


def test_history_max_drops_oldest_verbatim_turns():
    b = Budgets(history_compact_threshold=10**9, history_max=60)
    turns = [user("1", "a" * 200), bot("2", "b" * 200), user("3", "c" * 100), bot("4", "d" * 100),
             user("5", "now")]
    ctx = build_context(persona=PERSONA, turns=turns, state=state(), budgets=b)
    text = all_text(ctx)
    assert "a" * 200 not in text and "now" in text
    assert any("history_max" in n for n in ctx.notes)


def test_new_attachment_full_then_condensed_then_full_on_slide_question():
    deck = "[Page/slide 1]\nFAKECO\n[Page/slide 2]\nTraction: 40 users"
    turns = [user("1", "review my deck", files=[SlackFile("F1", "deck.pdf", "application/pdf", "u")])]
    ctx = build_context(persona=PERSONA, turns=turns, state=state(), budgets=Budgets(),
                        new_attachment_text=deck, new_attachment_file_ids=["F1"],
                        condense=lambda t: "CONDENSED: 40 users")
    ex = extras(ctx)
    assert "Full text of the attached" in ex and "Traction: 40 users" in ex
    assert ctx.template == "deck_review"
    assert ctx.state.attachment_file_ids == ["F1"]
    assert ctx.state.attachment_condensed == "CONDENSED: 40 users"
    # the turn text notes the file name so history stays readable
    assert "[attached: deck.pdf]" in question(ctx)

    t2 = turns + [bot("2", "feedback"), user("3", "what's the biggest risk?")]
    ctx2 = build_context(persona=PERSONA, turns=t2, state=ctx.state, budgets=Budgets())
    ex2 = extras(ctx2)
    assert "CONDENSED: 40 users" in ex2 and "[Page/slide 2]" not in ex2

    t3 = t2 + [bot("4", "x"), user("5", "look at slide 2 again")]
    ctx3 = build_context(persona=PERSONA, turns=t3, state=ctx2.state, budgets=Budgets())
    assert "[Page/slide 2]" in extras(ctx3)


def test_attachment_truncated_to_budget_with_note():
    b = Budgets(attachment_full=50)
    ctx = build_context(persona=PERSONA, turns=[user("1", "review")], state=state(), budgets=b,
                        new_attachment_text="word " * 1000)
    assert "Attachment cut here" in ctx.state.attachment_full
    assert "attachment truncated to budget" in ctx.notes


def test_background_included_and_labeled():
    bg = [user("0.5", "here's the FAKECO deck link", author="sam")]
    ctx = build_context(persona=PERSONA, turns=[user("1", "thoughts?")], state=state(),
                        budgets=Budgets(), background=bg)
    ex = extras(ctx)
    assert "<channel_background>" in ex and "sam: here's the FAKECO deck link" in ex
    assert ctx.layer_tokens["background"] > 0


def test_soft_cap_suggests_new_thread():
    b = Budgets(soft_cap_turns=2)
    turns = [user("1", "a"), bot("2", "b"), user("3", "c"), bot("4", "d"), user("5", "e")]
    assert build_context(persona=PERSONA, turns=turns, state=state(), budgets=b).suggest_new_thread
    assert not build_context(persona=PERSONA, turns=turns[:3], state=state(),
                             budgets=b).suggest_new_thread


def test_template_and_full_attachment_heuristics():
    assert choose_template("critique my memo", True) == "memo_critique"
    assert choose_template("thoughts?", True) == "deck_review"
    assert choose_template("What would Noah think of FAKECO?", False) == "company_take"
    assert choose_template("how do I network?", False) == "general"
    assert needs_full_attachment("what does slide 4 say")
    assert needs_full_attachment("quote the exact wording")
    assert not needs_full_attachment("what's the biggest risk?")


def test_assistant_turns_replay_raw_content_and_reasoning_and_count_toward_budget():
    a1 = Turn(role="assistant", text="slack text", ts="2", raw_content="**raw** answer",
              reasoning="trace " * 50)
    a2 = Turn(role="assistant", text="Something went wrong", ts="3")  # no stored reply
    turns = [user("1", "q"), a1, a2, user("4", "again?")]
    ctx = build_context(persona=PERSONA, turns=turns, state=state(), budgets=Budgets())
    assistants = [m for m in ctx.messages if m["role"] == "assistant"]
    assert assistants == [  # never merged; verbatim content + trace
        {"role": "assistant", "content": "**raw** answer", "reasoning_content": "trace " * 50},
        {"role": "assistant", "content": "Something went wrong", "reasoning_content": ""},
    ]
    assert ctx.layer_tokens["history"] >= 75  # the trace is counted


def test_reasoning_traces_trigger_compaction():
    calls = []
    b = Budgets(history_compact_threshold=200, verbatim_turns=2)
    turns = [user("1", "q1"),
             Turn(role="assistant", text="a1", ts="2", raw_content="a1", reasoning="r" * 2000),
             user("3", "q2"), Turn(role="assistant", text="a2", ts="4", raw_content="a2"),
             user("5", "q3")]
    ctx = build_context(persona=PERSONA, turns=turns, state=state(), budgets=b,
                        summarize=lambda prev, new: calls.append(new) or "S")
    assert calls and "r" * 50 not in calls[0]  # summarizer sees text, not traces
    assert "r" * 2000 not in str(ctx.messages)  # folded turn's trace is dropped
