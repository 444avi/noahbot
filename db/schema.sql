-- Noah Bot schema (BUILD_PLAN.md §5). Postgres 15+ with the pgvector extension.
-- Apply with:  psql "$DATABASE_URL" -f db/schema.sql
--
-- The embedding dimension (1024) matches Voyage's voyage-3.5 default. If you
-- switch embedding models, change vector(1024) and EMBEDDING_DIM together and
-- re-run knowledge/ingest.py.

CREATE EXTENSION IF NOT EXISTS vector;

-- Noah's source material, chunked and embedded by knowledge/ingest.py
CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id            BIGSERIAL PRIMARY KEY,
    source        TEXT        NOT NULL,          -- document name or link
    content       TEXT        NOT NULL,
    embedding     vector(1024) NOT NULL,
    sector        TEXT,
    feedback_type TEXT,                          -- e.g. deck_review, memo_critique, general
    stage         TEXT,                          -- e.g. pre-seed, seed, series-a
    doc_date      DATE,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS knowledge_chunks_source_idx ON knowledge_chunks (source);
CREATE INDEX IF NOT EXISTS knowledge_chunks_embedding_idx
    ON knowledge_chunks USING hnsw (embedding vector_cosine_ops);

-- Derived per-thread data. Slack itself stays the source of truth for messages.
CREATE TABLE IF NOT EXISTS thread_state (
    thread_key            TEXT PRIMARY KEY,      -- team_id:channel_id:thread_ts
    summary               TEXT NOT NULL DEFAULT '',
    summarized_through_ts TEXT NOT NULL DEFAULT '',
    attachment_full       TEXT NOT NULL DEFAULT '',
    attachment_condensed  TEXT NOT NULL DEFAULT '',
    attachment_file_ids   TEXT[] NOT NULL DEFAULT '{}',
    topic                 TEXT NOT NULL DEFAULT '',
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at            TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS thread_state_expires_idx ON thread_state (expires_at);

-- Each bot reply exactly as the model returned it, with its reasoning trace.
-- IFM requires assistant turns to be replayed verbatim (content + reasoning_content)
-- on later turns. Same 30-day retention as thread_state; never shown to users.
CREATE TABLE IF NOT EXISTS bot_replies (
    thread_key  TEXT NOT NULL,
    message_ts  TEXT NOT NULL,                   -- Slack ts of the posted reply
    content     TEXT NOT NULL,
    reasoning   TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at  TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (thread_key, message_ts)
);
CREATE INDEX IF NOT EXISTS bot_replies_expires_idx ON bot_replies (expires_at);

-- 👍 / 👎 / "Noah wouldn't say this"
CREATE TABLE IF NOT EXISTS feedback (
    id          BIGSERIAL PRIMARY KEY,
    thread_key  TEXT NOT NULL,
    message_ts  TEXT NOT NULL,
    user_id     TEXT NOT NULL,
    rating      TEXT NOT NULL CHECK (rating IN ('up', 'down', 'not_noah')),
    comment     TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Slack retry dedupe; rows older than a day are deleted by jobs/expire_threads.py
CREATE TABLE IF NOT EXISTS processed_events (
    event_id    TEXT PRIMARY KEY,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per answered request: rate limiting and spend tracking.
CREATE TABLE IF NOT EXISTS request_log (
    id                  BIGSERIAL PRIMARY KEY,
    user_id             TEXT NOT NULL,
    thread_key          TEXT NOT NULL,
    input_tokens        INTEGER NOT NULL DEFAULT 0,
    output_tokens       INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens   INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens  INTEGER NOT NULL DEFAULT 0,
    cost_usd            NUMERIC(10, 5) NOT NULL DEFAULT 0,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS request_log_user_time_idx ON request_log (user_id, created_at);
