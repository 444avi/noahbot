"""Noah Bot entrypoint: Slack Bolt app.

Run locally (Socket Mode, no public URL needed):
    python -m bot.app

Run behind HTTP (production alternative):
    python -m bot.app --http --port 3000
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from slack_bolt import App

from .config import Config
from .embeddings import make_embedder
from . import tokens
from .llm import make_llm
from .persona import load_persona
from .pipeline import Pipeline
from .responder import FEEDBACK_ACTIONS, parse_feedback_value
from .retriever import Retriever
from .router import route
from .store import make_store

log = logging.getLogger("noahbot")

REQUIRED = ("SLACK_BOT_TOKEN", "SLACK_SIGNING_SECRET", "NOAH_CHANNEL_ID")


def create_app(config: Config, *, token_verification: bool = True) -> App:
    app = App(
        token=config.slack_bot_token,
        signing_secret=config.slack_signing_secret,
        token_verification_enabled=token_verification,
    )

    store = make_store(config.database_url)
    embedder = make_embedder(
        config.embeddings_provider, config.embeddings_api_key,
        config.embeddings_model, config.embedding_dim,
    )
    tokens.configure(config.llm_tokenizer, config.llm_tokenizer_trust_remote_code)
    llm = make_llm(config)
    retriever = Retriever(store, embedder, config.retrieval_top_k)
    persona = load_persona(config.persona_dir)

    bot_user_id, bot_id = "", ""
    if token_verification:
        auth = app.client.auth_test()
        bot_user_id, bot_id = auth["user_id"], auth.get("bot_id", "")
        log.info("connected as %s (%s) in team %s", auth.get("user"), bot_user_id, auth.get("team"))

    pipeline = Pipeline(config, store, llm, retriever, persona,
                        bot_user_id=bot_user_id, bot_id=bot_id)
    app._noahbot_pipeline = pipeline  # for tests / introspection

    def dispatch(event_type: str, event: dict, body: dict, client) -> None:
        decision = route(
            event,
            event_type,
            bot_user_id=pipeline.bot_user_id,
            noah_channel_id=config.noah_channel_id,
            team_id=body.get("team_id", ""),
            allowed_team_id=config.allowed_team_id,
        )
        if not decision.respond:
            log.debug("skip %s: %s", event_type, decision.reason)
            return
        pipeline.handle(decision, event, body, client)

    @app.event("app_mention")
    def on_mention(event, body, client):
        dispatch("app_mention", event, body, client)

    @app.event("message")
    def on_message(event, body, client):
        dispatch("message", event, body, client)

    def on_feedback(ack, body, action, client):
        ack()
        try:
            key, rating = parse_feedback_value(action["value"])
        except Exception:
            log.warning("bad feedback payload")
            return
        user = body["user"]["id"]
        message_ts = (body.get("message") or {}).get("ts", "")
        store.save_feedback(key, message_ts, user, rating)
        channel = (body.get("channel") or {}).get("id")
        if channel:
            client.chat_postEphemeral(
                channel=channel, user=user, thread_ts=key.rsplit(":", 1)[-1],
                text="Thanks, feedback saved. It goes into the weekly review with Noah.",
            )

    for action_id in FEEDBACK_ACTIONS:
        app.action(action_id)(on_feedback)

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Noah Bot")
    parser.add_argument("--http", action="store_true", help="serve HTTP events instead of Socket Mode")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 3000)))
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    missing = [k for k in REQUIRED if not os.environ.get(k)]
    if not args.http and not os.environ.get("SLACK_APP_TOKEN"):
        missing.append("SLACK_APP_TOKEN (needed for Socket Mode)")
    base_url = os.environ.get("LLM_BASE_URL") or "https://api.ifm.ai/v1"
    if "api.ifm.ai" in base_url and not os.environ.get("LLM_API_KEY"):
        missing.append("LLM_API_KEY (required for the hosted IFM API)")
    if missing:
        sys.exit("Missing environment variables: " + ", ".join(missing) + ". See .env.example.")

    config = Config.from_env()
    if not config.database_url:
        log.warning("DATABASE_URL not set: using the in-memory store (nothing persists)")
    if config.embeddings_provider == "fake":
        log.warning("EMBEDDINGS_PROVIDER=fake: retrieval is not semantic (dev only)")

    app = create_app(config)
    # load the tokenizer now rather than on the first question
    if config.llm_tokenizer and not tokens.tokenizer_loaded():
        log.warning("token budgets use a ~4 chars/token estimate (tokenizer not loaded)")
    if args.http:
        app.start(port=args.port)
    else:
        from slack_bolt.adapter.socket_mode import SocketModeHandler

        SocketModeHandler(app, config.slack_app_token).start()


if __name__ == "__main__":
    main()
