"""End-to-end pipeline with Slack, the LLM and the DB faked out."""

from bot.config import Config
from bot.embeddings import FakeEmbedder
from bot.llm import LLMResult
from bot.retriever import Retriever
from bot.router import route
from bot.store import InMemoryStore, NewChunk, Usage
from bot.pipeline import Pipeline, REFUSAL_TEXT

BOT = "UBOT"
NOAH = "CNOAH"


class FakeSlack:
    def __init__(self, thread):
        self.thread = thread
        self.posted, self.reactions = [], []

    def conversations_replies(self, channel, ts, limit, cursor=None):
        return {"messages": list(self.thread)}

    def conversations_history(self, **kw):
        return {"messages": [{"ts": "99.0", "user": "U2", "text": "here's FAKECO's deck link"}]}

    def users_info(self, user):
        return {"user": {"profile": {"display_name": {"U1": "alex", "U2": "sam"}.get(user, user)}}}

    def chat_postMessage(self, **kw):
        self.posted.append(kw)
        self.thread.append({"ts": f"{len(self.thread) + 1000}.0", "user": BOT,
                            "bot_id": "BME", "text": kw["text"]})

    def reactions_add(self, **kw):
        self.reactions.append(("add", kw["name"]))

    def reactions_remove(self, **kw):
        self.reactions.append(("remove", kw["name"]))


class FakeLLM:
    def __init__(self, text="*Top concern*: the market is tiny.", refused=False):
        self.text, self.refused, self.calls = text, refused, []

    last_daily_remaining = None
    last_daily_limit = None

    def effort_for(self, template):
        return "high" if template in ("deck_review", "memo_critique") else "low"

    def answer(self, system, messages, effort=None, session_id=None):
        self.calls.append((system, messages))
        return LLMResult(text=self.text, usage=Usage(100, 50, cost_usd=0.001),
                         stop_reason="refusal" if self.refused else "end_turn",
                         model="jais-test", refused=self.refused)

    def summarize(self, prev, new):
        return "summary"

    def condense(self, text):
        return "condensed"


def make(llm=None, rate_limit=30):
    store = InMemoryStore()
    emb = FakeEmbedder(64)
    store.insert_chunks([NewChunk("Noah on tiny markets: FAKE example", "fake.md",
                                  emb.embed(["tiny markets"])[0])])
    cfg = Config(noah_channel_id=NOAH, rate_limit_per_day=rate_limit)
    llm = llm or FakeLLM()
    p = Pipeline(cfg, store, llm, Retriever(store, emb), "PERSONA", bot_user_id=BOT, bot_id="BME")
    return p, store, llm


def run(p, event, etype, slack, event_id="Ev1"):
    d = route(event, etype, bot_user_id=BOT, noah_channel_id=NOAH)
    assert d.respond
    p.handle(d, event, {"event_id": event_id, "team_id": "T1"}, slack)
    return d


def test_answers_in_thread_with_feedback_buttons_and_reaction():
    event = {"channel": NOAH, "ts": "100.0", "user": "U1", "text": "Is FAKECO a good idea?"}
    slack = FakeSlack([dict(event)])
    p, store, llm = make()
    run(p, event, "message", slack)

    [post] = slack.posted
    assert post["thread_ts"] == "100.0" and post["channel"] == NOAH
    assert any(b["type"] == "actions" for b in post["blocks"])
    assert slack.reactions == [("add", "hourglass_flowing_sand"), ("remove", "hourglass_flowing_sand")]
    system, messages = llm.calls[0]
    assert system == "PERSONA"
    assert "Noah on tiny markets" in messages[-1]["content"]
    assert store.count_requests_since("U1", __import__("datetime").datetime.min.replace(
        tzinfo=__import__("datetime").timezone.utc)) == 1


def test_duplicate_event_id_answers_once():
    event = {"channel": NOAH, "ts": "100.0", "user": "U1", "text": "hi"}
    slack = FakeSlack([dict(event)])
    p, _, llm = make()
    run(p, event, "message", slack, "EvDup")
    run(p, event, "message", slack, "EvDup")
    assert len(llm.calls) == 1 and len(slack.posted) == 1


def test_follow_up_includes_prior_bot_answer():
    first = {"channel": NOAH, "ts": "100.0", "user": "U1", "text": "Is FAKECO good?"}
    slack = FakeSlack([dict(first)])
    p, _, llm = make()
    run(p, first, "message", slack, "Ev1")
    reply = {"channel": NOAH, "ts": "2000.0", "thread_ts": "100.0", "user": "U1", "text": "why?"}
    slack.thread.append(dict(reply))
    run(p, reply, "message", slack, "Ev2")
    _, messages = llm.calls[1]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "user"]
    assert "Top concern" in messages[1]["content"]


def test_rate_limit_blocks_without_calling_llm():
    event = {"channel": NOAH, "ts": "100.0", "user": "U1", "text": "hi"}
    slack = FakeSlack([dict(event)])
    p, store, llm = make(rate_limit=1)
    store.record_request("U1", "k", Usage())
    run(p, event, "message", slack)
    assert not llm.calls and "limit" in slack.posted[0]["text"]


def test_refusal_posts_fallback_text():
    event = {"channel": NOAH, "ts": "100.0", "user": "U1", "text": "hi"}
    slack = FakeSlack([dict(event)])
    p, _, _ = make(FakeLLM(text="", refused=True))
    run(p, event, "message", slack)
    assert slack.posted[0]["text"] == REFUSAL_TEXT


def test_top_level_mention_elsewhere_pulls_background():
    event = {"channel": "CGEN", "ts": "100.0", "user": "U1", "text": f"<@{BOT}> thoughts?"}
    slack = FakeSlack([dict(event)])
    p, _, llm = make()
    run(p, event, "app_mention", slack)
    _, messages = llm.calls[0]
    extras = messages[-1]["content"]
    assert "<channel_background>" in extras and "sam: here's FAKECO's deck link" in extras
    assert messages[-2]["content"] == "alex: thoughts?"


def test_llm_error_posts_apology_and_removes_reaction():
    class Boom(FakeLLM):
        def answer(self, system, messages, effort=None, session_id=None):
            raise RuntimeError("boom")

    event = {"channel": NOAH, "ts": "100.0", "user": "U1", "text": "hi"}
    slack = FakeSlack([dict(event)])
    p, _, _ = make(Boom())
    run(p, event, "message", slack)
    assert "went wrong" in slack.posted[0]["text"]
    assert slack.reactions[-1] == ("remove", "hourglass_flowing_sand")
