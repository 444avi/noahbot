"""LLM layer with the OpenAI client mocked: request shape, retries, daily cap,
reasoning never posted to Slack but replayed verbatim on the next turn."""

from types import SimpleNamespace

import httpx2
import openai
import pytest

from bot.config import Config
from bot.embeddings import FakeEmbedder
from bot.llm import (
    LLM,
    DailyTokenCapReached,
    OpenAICompatibleProvider,
    strip_reasoning,
)
from bot.pipeline import Pipeline
from bot.retriever import Retriever
from bot.router import route
from bot.store import InMemoryStore

REASONING = "SECRET-REASONING: the member seems nervous, so I'll go easy."
DAILY_HEADERS = {"x-ratelimit-remaining-tokens-daily": "1500000",
                 "x-ratelimit-limit-tokens-daily": "10000000"}


def response(content, reasoning=REASONING, finish="stop", model="IFM/Jais-3-MoVA-36B-A4B"):
    message = SimpleNamespace(content=content, reasoning_content=reasoning,
                              reasoning=reasoning, role="assistant")
    return SimpleNamespace(
        id="chatcmpl-1",
        model=model,
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage=SimpleNamespace(
            prompt_tokens=120, completion_tokens=40,
            prompt_tokens_details=SimpleNamespace(cached_tokens=100),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=30),
        ),
    )


class Raw:
    def __init__(self, resp, headers):
        self._resp, self.headers = resp, headers

    def parse(self):
        return self._resp


def api_error(status, headers=None, body=None):
    req = httpx2.Request("POST", "https://api.ifm.ai/v1/chat/completions")
    resp = httpx2.Response(status, headers=headers or {}, request=req)
    cls = {429: openai.RateLimitError, 400: openai.BadRequestError,
           503: openai.InternalServerError}.get(status, openai.APIStatusError)
    return cls("error", response=resp, body=body)


class FakeCompletions:
    """Returns queued items in order: an exception to raise, or response content."""

    def __init__(self, *items, headers=DAILY_HEADERS):
        self.items = list(items) or ["ok"]
        self.headers, self.calls = headers, []
        self.with_raw_response = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if isinstance(item, Exception):
            raise item
        return Raw(response(item), self.headers)


def make_llm(*items, sleeps=None, **llm_kw):
    completions = FakeCompletions(*items)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    provider = OpenAICompatibleProvider(
        base_url="https://api.ifm.ai/v1", model="IFM/Jais-3-MoVA-36B-A4B",
        client=client, sleep=(sleeps.append if sleeps is not None else lambda s: None),
    )
    return LLM(provider, **llm_kw), completions


# ---------------------------------------------------------------- request shape

def test_request_shape_and_usage():
    llm, completions = make_llm("Answer.")
    res = llm.answer("PERSONA", [{"role": "user", "content": "hi"}], session_id="nb_abc")
    call = completions.calls[0]
    assert call["model"] == "IFM/Jais-3-MoVA-36B-A4B"
    assert call["messages"][0] == {"role": "system", "content": "PERSONA"}
    assert call["max_tokens"] == 32768  # always explicit
    assert call["temperature"] == 1.0 and call["top_p"] == 0.95
    assert call["extra_body"] == {"chat_template_kwargs": {"reasoning_effort": "low"},
                                  "top_k": 20}
    assert call["extra_headers"] == {"X-Session-ID": "nb_abc"}
    assert res.usage.input_tokens == 120 and res.usage.output_tokens == 40
    assert res.usage.cache_read_tokens == 100 and res.reasoning_tokens == 30
    assert res.daily_remaining == 1_500_000 and res.daily_limit == 10_000_000
    assert res.reasoning == REASONING and res.raw_content == "Answer."
    assert res.usage.cost_usd == 0.0


@pytest.mark.parametrize("placement, expected", [
    ("chat_template_kwargs", {"chat_template_kwargs": {"reasoning_effort": "high"}}),
    ("top_level", {"reasoning_effort": "high"}),
    ("both", {"chat_template_kwargs": {"reasoning_effort": "high"}, "reasoning_effort": "high"}),
])
def test_effort_placement(placement, expected):
    completions = FakeCompletions("ok")
    provider = OpenAICompatibleProvider(
        "u", "m", top_k=None, effort_placement=placement,
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    provider.chat([{"role": "user", "content": "x"}], max_tokens=10, reasoning_effort="high")
    assert completions.calls[0]["extra_body"] == expected


def test_effort_validation_and_document_effort():
    with pytest.raises(ValueError):
        LLM(provider=None, reasoning_effort="medium")  # Jais 3 has no medium
    with pytest.raises(ValueError):
        OpenAICompatibleProvider("u", "m", effort_placement="header", client=object())
    llm, _ = make_llm("ok")
    assert llm.effort_for("deck_review") == "high"
    assert llm.effort_for("memo_critique") == "high"
    assert llm.effort_for("general") == "low"


def test_helpers_use_same_client_with_low_effort():
    llm, completions = make_llm("summary text")
    assert llm.summarize("", "alex: hi") == "summary text"
    assert llm.condense("deck text") == "summary text"
    assert len(completions.calls) == 2
    for call in completions.calls:
        assert call["extra_body"]["chat_template_kwargs"] == {"reasoning_effort": "low"}
        assert call["max_tokens"] == 8192


# ---------------------------------------------------------------- retries / daily cap

def test_retries_transient_errors_honouring_retry_after():
    sleeps = []
    llm, completions = make_llm(api_error(429, {"retry-after": "7"}), api_error(503), "ok",
                                sleeps=sleeps)
    assert llm.answer("P", [{"role": "user", "content": "x"}]).text == "ok"
    assert len(completions.calls) == 3
    assert sleeps[0] == 7.0  # Retry-After honoured
    assert 1 <= sleeps[1] <= 3  # backoff with jitter


def test_gives_up_after_max_retries():
    llm, completions = make_llm(api_error(503))
    with pytest.raises(openai.InternalServerError):
        llm.answer("P", [{"role": "user", "content": "x"}])
    assert len(completions.calls) == 4  # 1 + 3 retries


def test_non_retryable_error_raises_immediately():
    llm, completions = make_llm(api_error(400))
    with pytest.raises(openai.BadRequestError):
        llm.answer("P", [{"role": "user", "content": "x"}])
    assert len(completions.calls) == 1


@pytest.mark.parametrize("err", [
    api_error(429, {"x-ratelimit-remaining-tokens-daily": "0", "retry-after": "40000"}),
    api_error(429, {"retry-after": "30000"}),
    api_error(429, body={"error": {"type": "rate_limit_error", "code": "daily_token_limit"}}),
])
def test_daily_cap_is_not_retried(err):
    llm, completions = make_llm(err)
    with pytest.raises(DailyTokenCapReached):
        llm.answer("P", [{"role": "user", "content": "x"}])
    assert len(completions.calls) == 1


# ---------------------------------------------------------------- reasoning scrubbing

@pytest.mark.parametrize("raw, expected", [
    ("Plain answer.", "Plain answer."),
    ("<ifm|think>\nhmm\n</ifm|think>Answer.", "Answer."),
    ("<ifm|think_faster>quick</ifm|think_faster>\n\nAnswer.", "Answer."),
    ("<think>generic</think> Answer.", "Answer."),
    ("leaked reasoning\n</ifm|think>Answer.", "Answer."),
    ("Answer.<ifm|think_faster>", "Answer."),  # trailing end-of-trace token
    ("<ifm|think>still thinking when max_tokens hit", ""),
    ("", ""),
])
def test_strip_reasoning(raw, expected):
    assert strip_reasoning(raw) == expected


# ---------------------------------------------------------------- through the pipeline

class FakeSlack:
    def __init__(self, event):
        self.thread, self.posted = [dict(event)], []

    def conversations_replies(self, **kw):
        return {"messages": list(self.thread)}

    def users_info(self, user):
        return {"user": {"profile": {"display_name": "alex"}}}

    def chat_postMessage(self, **kw):
        self.posted.append(kw)
        ts = f"{100 + len(self.posted)}.0"
        self.thread.append({"ts": ts, "user": "UBOT", "bot_id": "BME", "text": kw["text"]})
        return {"ok": True, "ts": ts}

    def reactions_add(self, **kw):
        pass

    def reactions_remove(self, **kw):
        pass


def pipeline(llm, store=None):
    store = store or InMemoryStore()
    return Pipeline(Config(noah_channel_id="CNOAH"), store, llm,
                    Retriever(store, FakeEmbedder(32)), "PERSONA",
                    bot_user_id="UBOT", bot_id="BME"), store


def ask(p, slack, ts, text, thread_ts=None, eid="E1"):
    event = {"channel": "CNOAH", "ts": ts, "user": "U1", "text": text}
    if thread_ts:
        event["thread_ts"] = thread_ts
        slack.thread.append(dict(event))
    d = route(event, "message", bot_user_id="UBOT", noah_channel_id="CNOAH")
    p.handle(d, event, {"event_id": eid, "team_id": "T"}, slack)


@pytest.mark.parametrize("content", [
    "*Top concern*: market size.",
    f"<ifm|think>{REASONING}</ifm|think>*Top concern*: market size.",
    f"{REASONING}</ifm|think>*Top concern*: market size.",
    f"<think>{REASONING}</think>*Top concern*: market size.",
])
def test_reasoning_never_reaches_slack(content):
    llm, _ = make_llm(content)
    p, _ = pipeline(llm)
    slack = FakeSlack({"channel": "CNOAH", "ts": "1.0", "user": "U1", "text": "review my idea"})
    ask(p, slack, "1.0", "review my idea")
    [post] = slack.posted
    blob = repr(post)
    assert "SECRET-REASONING" not in blob and "think>" not in blob
    assert "Top concern" in post["text"]


def test_follow_up_replays_previous_reply_and_reasoning_verbatim():
    raw = "**Top concern**: market size."  # Slack shows *Top concern*; replay keeps the raw text
    llm, completions = make_llm(raw)
    p, store = pipeline(llm)
    slack = FakeSlack({"channel": "CNOAH", "ts": "1.0", "user": "U1", "text": "review my idea"})
    ask(p, slack, "1.0", "review my idea", eid="E1")
    ask(p, slack, "200.0", "why?", thread_ts="1.0", eid="E2")

    messages = completions.calls[1]["messages"]
    assistant = [m for m in messages if m["role"] == "assistant"]
    assert assistant == [{"role": "assistant", "content": raw, "reasoning_content": REASONING}]
    # same opaque session id on both turns of the thread
    assert completions.calls[0]["extra_headers"] == completions.calls[1]["extra_headers"]
    assert completions.calls[0]["extra_headers"]["X-Session-ID"].startswith("nb_")
    assert "T:CNOAH:1.0" not in completions.calls[0]["extra_headers"]["X-Session-ID"]


def test_daily_cap_posts_out_of_juice_message():
    llm, _ = make_llm(api_error(429, {"x-ratelimit-remaining-tokens-daily": "0"}))
    p, _ = pipeline(llm)
    slack = FakeSlack({"channel": "CNOAH", "ts": "1.0", "user": "U1", "text": "hi"})
    ask(p, slack, "1.0", "hi")
    assert "out of juice for today" in slack.posted[0]["text"]


def test_daily_usage_warning_logged_once(caplog):
    llm, completions = make_llm("ok")
    completions.headers = {"x-ratelimit-remaining-tokens-daily": "1000000",
                           "x-ratelimit-limit-tokens-daily": "10000000"}  # 90% used
    p, _ = pipeline(llm)
    slack = FakeSlack({"channel": "CNOAH", "ts": "1.0", "user": "U1", "text": "hi"})
    with caplog.at_level("WARNING"):
        ask(p, slack, "1.0", "hi", eid="E1")
        ask(p, slack, "300.0", "more", thread_ts="1.0", eid="E2")
    warnings = [r for r in caplog.records if "DAILY CAP" in r.getMessage()]
    assert len(warnings) == 1 and "90%" in warnings[0].getMessage()
