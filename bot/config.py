"""Runtime configuration, read from environment variables (and `.env` if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional in tests
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else default


def _opt_float(name: str, default: float | None) -> float | None:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else default


def _opt_int(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    return raw.strip().lower() in ("1", "true", "yes", "on") if raw else default


@dataclass(frozen=True)
class Budgets:
    """Token budgets per prompt layer (see BUILD_PLAN.md §4)."""

    retrieval: int = 5000  # retrieved Noah examples, re-fetched every turn
    attachment_full: int = 20000  # full deck/memo text on first sight
    attachment_condensed: int = 1500  # condensed deck/memo on later turns
    history_compact_threshold: int = 16000  # above this, roll older turns into a summary
    history_max: int = 24000  # hard cap after compaction
    verbatim_turns: int = 6  # most recent turns kept word-for-word
    soft_cap_turns: int = 15  # after this many user turns, suggest a new thread
    background_messages: int = 5  # pre-mention channel context (top-level mentions)
    background_window_s: int = 15 * 60


@dataclass(frozen=True)
class Config:
    slack_bot_token: str = ""
    slack_app_token: str = ""  # xapp- token, Socket Mode only
    slack_signing_secret: str = ""
    noah_channel_id: str = ""  # the dedicated #noah-bot channel's ID
    allowed_team_id: str = ""  # ignore events from any other workspace when set

    # OpenAI-compatible chat endpoint. Default: IFM's hosted API.
    llm_base_url: str = "https://api.ifm.ai/v1"
    llm_api_key: str = ""
    llm_model: str = "IFM/Jais-3-MoVA-36B-A4B"
    llm_reasoning_effort: str = "low"  # Jais 3: low | high. low keeps Slack replies quick
    llm_reasoning_effort_documents: str = "high"  # deck reviews and memo critiques
    # where to send the effort: chat_template_kwargs | top_level | both
    llm_reasoning_effort_placement: str = "chat_template_kwargs"
    llm_max_tokens: int = 32768  # always explicit: reasoning + answer must fit
    llm_helper_max_tokens: int = 8192  # summaries + condensing attachments
    llm_temperature: float | None = 1.0  # IFM docs: 1.0 when thinking (English), 0.7 Arabic
    llm_top_p: float | None = 0.95
    llm_top_k: int | None = 20
    llm_timeout: float = 600.0
    llm_max_retries: int = 3
    llm_retry_max_wait: float = 60.0  # seconds; longer Retry-After waits are not retried
    # warn in the logs once today's token use passes this share of the daily cap
    daily_cap_warn_fraction: float = 0.8
    # secret salt for the per-thread X-Session-ID (random per process when empty)
    llm_session_salt: str = ""
    # Hugging Face tokenizer for budgeting; "" -> ~4 chars/token estimate
    llm_tokenizer: str = "inception42/Jais-3-MoVA-36B-A4B"
    llm_tokenizer_trust_remote_code: bool = False
    # optional per-token cost accounting; 0 = off (IFM's free tier has no per-token price)
    llm_price_in_per_mtok: float = 0.0
    llm_price_out_per_mtok: float = 0.0

    database_url: str = ""  # empty -> in-memory store (local dev only)
    embeddings_provider: str = "fake"  # "voyage" or "fake"
    embeddings_api_key: str = ""
    embeddings_model: str = "voyage-3.5"
    embedding_dim: int = 1024

    rate_limit_per_day: int = 30
    thread_ttl_days: int = 30
    retrieval_top_k: int = 8

    persona_dir: Path = ROOT / "persona"
    budgets: Budgets = field(default_factory=Budgets)

    @classmethod
    def from_env(cls) -> "Config":
        e = os.environ.get
        return cls(
            slack_bot_token=e("SLACK_BOT_TOKEN", ""),
            slack_app_token=e("SLACK_APP_TOKEN", ""),
            slack_signing_secret=e("SLACK_SIGNING_SECRET", ""),
            noah_channel_id=e("NOAH_CHANNEL_ID", ""),
            allowed_team_id=e("ALLOWED_TEAM_ID", ""),
            llm_base_url=e("LLM_BASE_URL", "https://api.ifm.ai/v1"),
            llm_api_key=e("LLM_API_KEY", ""),
            llm_model=e("LLM_MODEL", "IFM/Jais-3-MoVA-36B-A4B"),
            llm_reasoning_effort=e("LLM_REASONING_EFFORT", "low"),
            llm_reasoning_effort_documents=e("LLM_REASONING_EFFORT_DOCUMENTS", "high"),
            llm_reasoning_effort_placement=e("LLM_REASONING_EFFORT_PLACEMENT",
                                             "chat_template_kwargs"),
            llm_max_tokens=_int("LLM_MAX_TOKENS", 32768),
            llm_helper_max_tokens=_int("LLM_HELPER_MAX_TOKENS", 8192),
            llm_temperature=_opt_float("LLM_TEMPERATURE", 1.0),
            llm_top_p=_opt_float("LLM_TOP_P", 0.95),
            llm_top_k=_opt_int("LLM_TOP_K", 20),
            llm_timeout=_float("LLM_TIMEOUT", 600.0),
            llm_max_retries=_int("LLM_MAX_RETRIES", 3),
            llm_retry_max_wait=_float("LLM_RETRY_MAX_WAIT", 60.0),
            daily_cap_warn_fraction=_float("DAILY_CAP_WARN_FRACTION", 0.8),
            llm_session_salt=e("LLM_SESSION_SALT", ""),
            llm_tokenizer=e("LLM_TOKENIZER", "inception42/Jais-3-MoVA-36B-A4B"),
            llm_tokenizer_trust_remote_code=_bool("LLM_TOKENIZER_TRUST_REMOTE_CODE", False),
            llm_price_in_per_mtok=_float("LLM_PRICE_IN_PER_MTOK", 0.0),
            llm_price_out_per_mtok=_float("LLM_PRICE_OUT_PER_MTOK", 0.0),
            database_url=e("DATABASE_URL", ""),
            embeddings_provider=e("EMBEDDINGS_PROVIDER", "fake"),
            embeddings_api_key=e("EMBEDDINGS_API_KEY", ""),
            embeddings_model=e("EMBEDDINGS_MODEL", "voyage-3.5"),
            embedding_dim=_int("EMBEDDING_DIM", 1024),
            rate_limit_per_day=_int("RATE_LIMIT_PER_DAY", 30),
            thread_ttl_days=_int("THREAD_TTL_DAYS", 30),
            retrieval_top_k=_int("RETRIEVAL_TOP_K", 8),
        )
