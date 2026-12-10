"""LLM access behind a small provider interface.

Default provider: any OpenAI-compatible chat endpoint via the `openai` SDK with a
custom `base_url`. The main setup is IFM's hosted API (https://api.ifm.ai/v1,
model `IFM/Jais-3-MoVA-36B-A4B`); self-hosted vLLM/SGLang/MLX/Ollama servers
speak the same protocol. To support a non-OpenAI-style API, implement
`ChatProvider.chat()` and construct `LLM` with it.

Reasoning
- Effort (`low` | `high` for Jais 3) goes in `chat_template_kwargs` via
  `extra_body` by default; `LLM_REASONING_EFFORT_PLACEMENT` can switch it to a
  top-level `reasoning_effort` field, or send both (IFM's docs show both forms).
- The trace comes back in `reasoning_content`. It is never posted to Slack, but
  it is returned to the caller so the pipeline can store it: IFM requires each
  assistant turn to be replayed with its trace verbatim on later turns.
- `content` is scrubbed of think tags (`<ifm|think>`, `<ifm|think_faster>`, ...)
  as a safety net.

Limits (IFM): 10M tokens/day per key, resetting 00:00 UTC. A 429 carries
`Retry-After`; the daily-cap 429 is raised as `DailyTokenCapReached` instead of
being retried. Other transient errors are retried with backoff + jitter.
"""

from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Protocol

from .store import Usage

log = logging.getLogger(__name__)

REASONING_EFFORTS = ("low", "high")  # Jais 3: "medium" is not supported
EFFORT_PLACEMENTS = ("chat_template_kwargs", "top_level", "both")
RETRYABLE_STATUS = {408, 429, 499, 500, 502, 503, 504, 529}

SUMMARY_PROMPT = """You maintain a running summary of a Slack thread between club members \
and Noah Bot (an AI that gives startup and investing feedback in the style of the club \
president). Update the existing summary with the new messages. Keep: what is being \
discussed (company, deck, memo), the main points of feedback already given, open \
questions, and anything a member asked the bot to remember for this thread. Drop \
pleasantries. At most 250 words, plain prose."""

CONDENSE_PROMPT = """Condense this pitch deck or memo into a reference sheet of at most \
900 words for someone giving feedback on it. Keep slide/page numbers. Keep every concrete \
number (revenue, growth, users, pricing, market size, raise amount, valuation, burn), \
team backgrounds, the product, business model, competition, and the ask. No commentary."""

# <ifm|think>...</ifm|think>, <ifm|think_fast>, <ifm|think_faster>, generic <think>
_THINK_NAMES = r"(?:ifm\|)?think(?:_fast|_faster)?"
_THINK_BLOCK = re.compile(rf"<{_THINK_NAMES}>.*?</{_THINK_NAMES}>", re.DOTALL | re.IGNORECASE)
_THINK_CLOSE = re.compile(rf"</{_THINK_NAMES}>", re.IGNORECASE)
_THINK_OPEN_UNCLOSED = re.compile(rf"<{_THINK_NAMES}>.*\Z", re.DOTALL | re.IGNORECASE)
_THINK_TAG = re.compile(rf"</?{_THINK_NAMES}>", re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Remove any reasoning or think tags that leaked into `content`."""
    if not text:
        return ""
    text = _THINK_BLOCK.sub("", text)
    m = _THINK_CLOSE.search(text)  # template pre-filled the open tag: answer follows the close
    if m:
        text = text[m.end():]
    text = _THINK_OPEN_UNCLOSED.sub("", text)  # cut off mid-reasoning: drop it
    text = _THINK_TAG.sub("", text)
    return text.strip()


class DailyTokenCapReached(Exception):
    """The API key's daily token allowance is used up (IFM: resets 00:00 UTC)."""

    def __init__(self, retry_after: float | None = None) -> None:
        super().__init__("daily token cap reached")
        self.retry_after = retry_after


@dataclass
class ChatResult:
    text: str  # final answer, think tags removed
    reasoning: str  # reasoning_content, verbatim ("" if none); never shown to users
    raw_content: str  # content exactly as returned, for verbatim replay
    usage: Usage
    finish_reason: str | None
    model: str
    reasoning_tokens: int = 0
    daily_remaining: int | None = None
    daily_limit: int | None = None
    request_id: str | None = None


@dataclass
class LLMResult:
    text: str
    usage: Usage
    stop_reason: str | None
    model: str
    reasoning: str = ""
    raw_content: str = ""
    reasoning_tokens: int = 0
    daily_remaining: int | None = None
    daily_limit: int | None = None
    refused: bool = False  # open models don't signal refusals; kept for the pipeline
    request_id: str | None = None


class ChatProvider(Protocol):
    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        reasoning_effort: str,
        session_id: str | None = None,
    ) -> ChatResult: ...


def _int_header(headers, name: str) -> int | None:
    try:
        val = headers.get(name)
        return int(float(val)) if val not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _retry_after(headers) -> float | None:
    try:
        val = headers.get("retry-after") if headers is not None else None
        return float(val) if val not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _error_code(exc) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("code") or err.get("type") or "")
    return ""


def is_daily_cap(exc, retry_after_cap: float) -> bool:
    """A 429 for the daily allowance, as opposed to a short per-minute guard."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None and _int_header(headers, "x-ratelimit-remaining-tokens-daily") == 0:
        return True
    if "daily" in _error_code(exc).lower():
        return True
    wait = _retry_after(headers)
    return wait is not None and wait > max(retry_after_cap, 900)


class OpenAICompatibleProvider:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        temperature: float | None = 1.0,
        top_p: float | None = 0.95,
        top_k: int | None = 20,
        effort_placement: str = "chat_template_kwargs",
        timeout: float = 600.0,
        max_retries: int = 3,
        retry_max_wait: float = 60.0,
        client=None,
        sleep=time.sleep,
    ) -> None:
        if effort_placement not in EFFORT_PLACEMENTS:
            raise ValueError(f"LLM_REASONING_EFFORT_PLACEMENT must be one of {EFFORT_PLACEMENTS}")
        if client is None:
            from openai import OpenAI

            # retries are handled here (Retry-After, daily cap), not by the SDK
            client = OpenAI(base_url=base_url, api_key=api_key or "not-needed",
                            timeout=timeout, max_retries=0)
        self.client, self.model = client, model
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.effort_placement = effort_placement
        self.max_retries, self.retry_max_wait = max_retries, retry_max_wait
        self._sleep = sleep

    def _request_kwargs(self, messages, max_tokens, reasoning_effort, session_id) -> dict:
        extra_body: dict = {}
        if self.effort_placement in ("chat_template_kwargs", "both"):
            extra_body["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
        if self.effort_placement in ("top_level", "both"):
            extra_body["reasoning_effort"] = reasoning_effort
        if self.top_k is not None:
            extra_body["top_k"] = self.top_k  # an "extended" parameter on IFM
        kwargs: dict = dict(model=self.model, messages=messages, max_tokens=max_tokens,
                            extra_body=extra_body)
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if session_id:
            kwargs["extra_headers"] = {"X-Session-ID": session_id}
        return kwargs

    def _call_with_retries(self, kwargs):
        import openai

        attempt = 0
        while True:
            try:
                return self.client.chat.completions.with_raw_response.create(**kwargs)
            except openai.RateLimitError as exc:
                if is_daily_cap(exc, self.retry_max_wait):
                    raise DailyTokenCapReached(_retry_after(exc.response.headers)) from exc
                err, wait_hint = exc, _retry_after(exc.response.headers)
            except openai.APIStatusError as exc:
                if exc.status_code not in RETRYABLE_STATUS:
                    raise
                err, wait_hint = exc, _retry_after(exc.response.headers)
            except (openai.APITimeoutError, openai.APIConnectionError) as exc:
                err, wait_hint = exc, None
            if attempt >= self.max_retries:
                raise err
            backoff = min(self.retry_max_wait, 2 ** attempt) + random.uniform(0, 1)
            wait = min(self.retry_max_wait, max(wait_hint or 0, backoff))
            attempt += 1
            log.warning("model request failed (%s); retry %d/%d in %.1fs",
                        type(err).__name__, attempt, self.max_retries, wait)
            self._sleep(wait)

    def chat(self, messages, *, max_tokens, reasoning_effort, session_id=None):
        raw = self._call_with_retries(
            self._request_kwargs(messages, max_tokens, reasoning_effort, session_id)
        )
        resp = raw.parse()
        headers = raw.headers
        choice = resp.choices[0]
        msg = choice.message
        raw_content = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning is None:
            reasoning = getattr(msg, "reasoning", None)
        u = resp.usage
        p_details = getattr(u, "prompt_tokens_details", None) if u else None
        c_details = getattr(u, "completion_tokens_details", None) if u else None
        usage = Usage(
            input_tokens=(u.prompt_tokens or 0) if u else 0,
            output_tokens=(u.completion_tokens or 0) if u else 0,
            cache_read_tokens=(getattr(p_details, "cached_tokens", 0) or 0) if p_details else 0,
        )
        return ChatResult(
            text=strip_reasoning(raw_content),
            reasoning=reasoning or "",
            raw_content=raw_content,
            usage=usage,
            finish_reason=choice.finish_reason,
            model=resp.model or self.model,
            reasoning_tokens=(getattr(c_details, "reasoning_tokens", 0) or 0) if c_details else 0,
            daily_remaining=_int_header(headers, "x-ratelimit-remaining-tokens-daily"),
            daily_limit=_int_header(headers, "x-ratelimit-limit-tokens-daily"),
            request_id=getattr(resp, "id", None),
        )


class LLM:
    """What the bot calls. Main answers, summaries and condensing share one provider."""

    def __init__(
        self,
        provider: ChatProvider,
        reasoning_effort: str = "low",
        document_reasoning_effort: str = "high",
        max_tokens: int = 32768,
        helper_max_tokens: int = 8192,
        price_in_per_mtok: float = 0.0,
        price_out_per_mtok: float = 0.0,
    ) -> None:
        for name, val in (("LLM_REASONING_EFFORT", reasoning_effort),
                          ("LLM_REASONING_EFFORT_DOCUMENTS", document_reasoning_effort)):
            if val not in REASONING_EFFORTS:
                raise ValueError(f"{name} must be one of {REASONING_EFFORTS}, got {val!r}")
        self.provider = provider
        self.reasoning_effort = reasoning_effort
        self.document_reasoning_effort = document_reasoning_effort
        self.max_tokens, self.helper_max_tokens = max_tokens, helper_max_tokens
        self.price_in, self.price_out = price_in_per_mtok, price_out_per_mtok
        self.last_daily_remaining: int | None = None
        self.last_daily_limit: int | None = None

    def effort_for(self, template: str) -> str:
        """Deeper reasoning for deck reviews and memo critiques."""
        if template in ("deck_review", "memo_critique"):
            return self.document_reasoning_effort
        return self.reasoning_effort

    def _track(self, res: ChatResult) -> None:
        if res.daily_remaining is not None:
            self.last_daily_remaining = res.daily_remaining
        if res.daily_limit is not None:
            self.last_daily_limit = res.daily_limit

    def answer(
        self,
        system: str,
        messages: list[dict],
        *,
        effort: str | None = None,
        session_id: str | None = None,
    ) -> LLMResult:
        res = self.provider.chat(
            [{"role": "system", "content": system}, *messages],
            max_tokens=self.max_tokens,
            reasoning_effort=effort or self.reasoning_effort,
            session_id=session_id,
        )
        self._track(res)
        res.usage.cost_usd = (res.usage.input_tokens * self.price_in
                              + res.usage.output_tokens * self.price_out) / 1e6
        if res.finish_reason == "length":
            log.warning("answer hit max_tokens=%s (reasoning may have used the budget)",
                        self.max_tokens)
        return LLMResult(
            text=res.text, usage=res.usage, stop_reason=res.finish_reason, model=res.model,
            reasoning=res.reasoning, raw_content=res.raw_content,
            reasoning_tokens=res.reasoning_tokens, daily_remaining=res.daily_remaining,
            daily_limit=res.daily_limit, request_id=res.request_id,
        )

    def _helper(self, system: str, user: str) -> str:
        res = self.provider.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=self.helper_max_tokens,
            reasoning_effort="low",
        )
        self._track(res)
        log.info("helper call: in=%d out=%d reasoning=%d daily_remaining=%s",
                 res.usage.input_tokens, res.usage.output_tokens, res.reasoning_tokens,
                 res.daily_remaining)
        if not res.text:
            raise RuntimeError(f"helper call returned no text (finish_reason={res.finish_reason})")
        return res.text

    def summarize(self, previous_summary: str, new_turns: str) -> str:
        user = (
            f"<existing_summary>\n{previous_summary or '(none yet)'}\n</existing_summary>\n\n"
            f"<new_messages>\n{new_turns}\n</new_messages>"
        )
        return self._helper(SUMMARY_PROMPT, user)

    def condense(self, attachment_text: str) -> str:
        return self._helper(CONDENSE_PROMPT, attachment_text)


def make_llm(config) -> LLM:
    provider = OpenAICompatibleProvider(
        base_url=config.llm_base_url,
        model=config.llm_model,
        api_key=config.llm_api_key,
        temperature=config.llm_temperature,
        top_p=config.llm_top_p,
        top_k=config.llm_top_k,
        effort_placement=config.llm_reasoning_effort_placement,
        timeout=config.llm_timeout,
        max_retries=config.llm_max_retries,
        retry_max_wait=config.llm_retry_max_wait,
    )
    return LLM(
        provider,
        reasoning_effort=config.llm_reasoning_effort,
        document_reasoning_effort=config.llm_reasoning_effort_documents,
        max_tokens=config.llm_max_tokens,
        helper_max_tokens=config.llm_helper_max_tokens,
        price_in_per_mtok=config.llm_price_in_per_mtok,
        price_out_per_mtok=config.llm_price_out_per_mtok,
    )
