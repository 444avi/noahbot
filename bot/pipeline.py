"""The per-request flow: dedupe → rate limit → load → clean → retrieve → build → answer → post.

Kept separate from the Bolt wiring in `app.py` so it can be exercised with a
fake Slack client.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
from datetime import timedelta

import openai

from . import attachments as attachments_mod
from .cleaner import clean_messages
from .config import Config
from .context_builder import build_context
from .llm import LLM, DailyTokenCapReached
from .models import ThreadState, Turn, thread_key
from .responder import answer_blocks
from .retriever import Retriever
from .router import Decision
from .store import Store, utcnow
from .thread_loader import UserNames, load_background, load_thread

log = logging.getLogger("noahbot.pipeline")

THINKING_REACTION = "hourglass_flowing_sand"

REFUSAL_TEXT = (
    "I couldn't come up with an answer to that one. Try rephrasing, or ask Noah directly."
)
ERROR_TEXT = "Something went wrong on my side and I couldn't answer. Try again in a minute."


def out_of_juice_text(now=None) -> str:
    now = now or utcnow()
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    hours = max(1, round((tomorrow - now).total_seconds() / 3600))
    return (
        "Noah Bot is out of juice for today: the club's shared daily allowance is used up. "
        f"It resets at midnight UTC (in about {hours} hour{'s' if hours != 1 else ''})."
    )


class Pipeline:
    def __init__(
        self,
        config: Config,
        store: Store,
        llm: LLM,
        retriever: Retriever,
        persona: str,
        *,
        bot_user_id: str,
        bot_id: str = "",
        extract_files=attachments_mod.extract_files,
    ) -> None:
        self.config, self.store, self.llm, self.retriever = config, store, llm, retriever
        self.persona = persona
        self.bot_user_id, self.bot_id = bot_user_id, bot_id
        self.extract_files = extract_files
        self._names: UserNames | None = None
        salt = config.llm_session_salt or secrets.token_hex(16)
        self._session_salt = salt.encode()
        self._warned_day: str | None = None

    def session_id(self, key: str) -> str:
        """Opaque, stable per thread, unguessable: routes a thread to the same
        inference node so its prefix stays cached (IFM X-Session-ID)."""
        return "nb_" + hmac.new(self._session_salt, key.encode(), hashlib.sha256).hexdigest()[:32]

    # ------------------------------------------------------------ helpers

    def _names_for(self, client) -> UserNames:
        if self._names is None or self._names.client is not client:
            self._names = UserNames(client)
        return self._names

    def _over_rate_limit(self, user_id: str) -> bool:
        limit = self.config.rate_limit_per_day
        if limit <= 0:
            return False
        since = utcnow() - timedelta(days=1)
        return self.store.count_requests_since(user_id, since) >= limit

    def _check_daily_usage(self, remaining: int | None, limit: int | None) -> None:
        """Warn once per UTC day when token use passes DAILY_CAP_WARN_FRACTION of the cap."""
        if remaining is None or not limit:
            return
        used = 1 - remaining / limit
        today = utcnow().strftime("%Y-%m-%d")
        if used >= self.config.daily_cap_warn_fraction and self._warned_day != today:
            self._warned_day = today
            log.warning("DAILY CAP: %.0f%% of today's %d-token allowance used (%d left)",
                        used * 100, limit, remaining)

    @staticmethod
    def _react(client, method: str, channel: str, ts: str) -> None:
        try:
            getattr(client, method)(channel=channel, timestamp=ts, name=THINKING_REACTION)
        except Exception:
            log.debug("%s failed", method)

    # ------------------------------------------------------------ main entry

    def handle(self, decision: Decision, event: dict, body: dict, client) -> None:
        event_id = body.get("event_id") or f"{event.get('channel')}:{event.get('ts')}"
        if not self.store.mark_event_processed(event_id):
            log.info("duplicate event %s ignored", event_id)
            return

        channel, user_id = event["channel"], event["user"]
        team_id = body.get("team_id") or event.get("team", "")
        key = thread_key(team_id, channel, decision.thread_ts)

        if self._over_rate_limit(user_id):
            client.chat_postMessage(
                channel=channel,
                thread_ts=decision.thread_ts,
                text=(
                    f"<@{user_id}> you've hit today's limit of "
                    f"{self.config.rate_limit_per_day} questions. The club shares one daily "
                    "token allowance, so this keeps some for everyone. Try again tomorrow."
                ),
            )
            return

        self._react(client, "reactions_add", channel, event["ts"])
        try:
            self._answer(decision, event, client, channel, user_id, key)
        except DailyTokenCapReached:
            log.warning("daily token cap reached")
            self._post_error(client, channel, decision.thread_ts, out_of_juice_text())
        except openai.RateLimitError:
            log.exception("model server rate limit after retries")
            self._post_error(client, channel, decision.thread_ts,
                             "I'm getting too many requests right now. Try again in a few minutes.")
        except openai.APITimeoutError:
            log.exception("model server timed out")
            self._post_error(client, channel, decision.thread_ts,
                             "That took too long to think through. Try a narrower question.")
        except openai.APIConnectionError:
            log.exception("could not reach the model server")
            self._post_error(client, channel, decision.thread_ts,
                             "I can't reach my model server right now. Try again later.")
        except openai.APIStatusError as exc:
            log.exception("model server error status=%s", exc.status_code)
            self._post_error(client, channel, decision.thread_ts, ERROR_TEXT)
        except Exception:
            log.exception("unhandled error answering %s", key)
            self._post_error(client, channel, decision.thread_ts, ERROR_TEXT)
        finally:
            self._react(client, "reactions_remove", channel, event["ts"])

    @staticmethod
    def _post_error(client, channel, thread_ts, text):
        try:
            client.chat_postMessage(channel=channel, thread_ts=thread_ts, text=text)
        except Exception:
            log.exception("could not post error message")

    def _answer(self, decision: Decision, event: dict, client, channel, user_id, key) -> None:
        cfg, b = self.config, self.config.budgets
        names = self._names_for(client)

        raw = load_thread(client, channel, decision.thread_ts)
        if not any(m.get("ts") == event["ts"] for m in raw):
            raw.append(event)  # the reply may not be visible via the API yet
        raw = [m for m in raw if float(m.get("ts", 0)) <= float(event["ts"])]
        turns = clean_messages(raw, bot_user_id=self.bot_user_id, name_for=names, bot_id=self.bot_id)
        if not turns or turns[-1].ts != event["ts"] or turns[-1].role != "user":
            log.info("triggering message had no usable content; not answering")
            return

        # replay earlier bot replies exactly as the model returned them, with reasoning
        bot_ts = [t.ts for t in turns if t.role == "assistant"]
        stored = self.store.get_replies(key, bot_ts) if bot_ts else {}
        for t in turns:
            if t.role == "assistant" and t.ts in stored:
                t.raw_content, t.reasoning = stored[t.ts]

        background: list[Turn] = []
        if decision.include_background:
            bg_raw = load_background(client, channel, event["ts"], b.background_messages,
                                     b.background_window_s)
            background = clean_messages(bg_raw, bot_user_id=self.bot_user_id, name_for=names,
                                        bot_id=self.bot_id)

        state = self.store.get_thread_state(key) or ThreadState(thread_key=key)

        # files in this thread (or background) not processed yet
        seen = set(state.attachment_file_ids)
        new_files = [f for t in background + turns if t.role == "user" for f in t.files
                     if f.id not in seen]
        new_text, file_errors = "", []
        if new_files:
            new_text, file_errors = self.extract_files(new_files, cfg.slack_bot_token)

        current = turns[-1]
        retrieved = self.retriever.retrieve(
            current.text, state.topic, budget_tokens=b.retrieval
        )

        ctx = build_context(
            persona=self.persona,
            turns=turns,
            state=state,
            budgets=b,
            retrieved=retrieved,
            background=background,
            new_attachment_text=new_text,
            new_attachment_file_ids=[f.id for f in new_files] if new_text else [],
            summarize=self.llm.summarize,
            condense=self.llm.condense,
        )
        if ctx.state_changed:
            self.store.save_thread_state(ctx.state, cfg.thread_ttl_days)

        log.info("context %s layers=%s notes=%s", key, json.dumps(ctx.layer_tokens), ctx.notes)

        effort = self.llm.effort_for(ctx.template)
        result = self.llm.answer(ctx.system, ctx.messages, effort=effort,
                                 session_id=self.session_id(key))
        log.info(
            "answer %s model=%s effort=%s stop=%s in=%d out=%d cached=%d reasoning=%d "
            "daily_remaining=%s id=%s",
            key, result.model, effort, result.stop_reason, result.usage.input_tokens,
            result.usage.output_tokens, result.usage.cache_read_tokens,
            result.reasoning_tokens, result.daily_remaining, result.request_id,
        )

        text = REFUSAL_TEXT if result.refused or not result.text else result.text
        if file_errors:
            text = "\n".join(file_errors) + "\n\n" + text
        posted = client.chat_postMessage(
            channel=channel,
            thread_ts=decision.thread_ts,
            text=text,
            blocks=answer_blocks(text, key, ctx.suggest_new_thread),
            unfurl_links=False,
        )
        posted_ts = posted.get("ts") if posted is not None else None
        if posted_ts and result.text:
            self.store.save_reply(key, posted_ts, result.raw_content, result.reasoning,
                                  cfg.thread_ttl_days)
        self.store.record_request(user_id, key, result.usage)
        self._check_daily_usage(self.llm.last_daily_remaining, self.llm.last_daily_limit)
