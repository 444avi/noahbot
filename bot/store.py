"""Persistence: Postgres + pgvector in production, in-memory for local dev/tests.

`make_store(config)` returns a PostgresStore when DATABASE_URL is set, else an
InMemoryStore (nothing survives a restart, and retrieval is a brute-force scan).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Protocol

from .models import Chunk, ThreadState


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class NewChunk:
    content: str
    source: str
    embedding: list[float]
    sector: str | None = None
    feedback_type: str | None = None
    stage: str | None = None
    doc_date: str | None = None  # YYYY-MM-DD


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0


class Store(Protocol):
    def mark_event_processed(self, event_id: str) -> bool:
        """Record an event id. Returns False if it was already seen (a Slack retry)."""

    def get_thread_state(self, key: str) -> ThreadState | None: ...
    def save_thread_state(self, state: ThreadState, ttl_days: int) -> None: ...

    def search_chunks(
        self, embedding: list[float], k: int, filters: dict[str, str] | None = None
    ) -> list[Chunk]: ...
    def insert_chunks(self, chunks: list[NewChunk]) -> int: ...
    def delete_source(self, source: str) -> int: ...

    def record_request(self, user_id: str, thread_key: str, usage: Usage) -> None: ...
    def count_requests_since(self, user_id: str, since: datetime) -> int: ...
    def spend_since(self, since: datetime) -> float: ...

    def save_feedback(
        self, thread_key: str, message_ts: str, user_id: str, rating: str, comment: str = ""
    ) -> None: ...

    def save_reply(
        self, thread_key: str, message_ts: str, content: str, reasoning: str, ttl_days: int
    ) -> None:
        """Store a bot reply's raw content and reasoning trace for verbatim replay."""

    def get_replies(self, thread_key: str, message_ts: list[str]) -> dict[str, tuple[str, str]]:
        """message ts -> (content, reasoning) for the stored replies among `message_ts`."""

    def expire(self) -> dict[str, int]: ...


# ---------------------------------------------------------------- in-memory


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class InMemoryStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.events: dict[str, datetime] = {}
        self.threads: dict[str, tuple[ThreadState, datetime]] = {}
        self.chunks: list[NewChunk] = []
        self.requests: list[tuple[str, str, Usage, datetime]] = []
        self.feedback: list[dict] = []
        self.replies: dict[tuple[str, str], tuple[str, str, datetime]] = {}

    def mark_event_processed(self, event_id: str) -> bool:
        with self._lock:
            if event_id in self.events:
                return False
            self.events[event_id] = utcnow()
            return True

    def get_thread_state(self, key: str) -> ThreadState | None:
        item = self.threads.get(key)
        if not item or item[1] < utcnow():
            return None
        return replace(item[0])

    def save_thread_state(self, state: ThreadState, ttl_days: int) -> None:
        self.threads[state.thread_key] = (replace(state), utcnow() + timedelta(days=ttl_days))

    def search_chunks(self, embedding, k, filters=None):
        filters = filters or {}
        scored = []
        for c in self.chunks:
            if any(getattr(c, f, None) != v for f, v in filters.items()):
                continue
            scored.append((_cosine(embedding, c.embedding), c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            Chunk(
                content=c.content,
                source=c.source,
                tags={
                    t: getattr(c, t)
                    for t in ("sector", "feedback_type", "stage", "doc_date")
                    if getattr(c, t)
                },
                score=s,
            )
            for s, c in scored[:k]
        ]

    def insert_chunks(self, chunks):
        self.chunks.extend(chunks)
        return len(chunks)

    def delete_source(self, source):
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.source != source]
        return before - len(self.chunks)

    def record_request(self, user_id, thread_key, usage):
        self.requests.append((user_id, thread_key, usage, utcnow()))

    def count_requests_since(self, user_id, since):
        return sum(1 for u, _, _, t in self.requests if u == user_id and t >= since)

    def spend_since(self, since):
        return sum(us.cost_usd for _, _, us, t in self.requests if t >= since)

    def save_feedback(self, thread_key, message_ts, user_id, rating, comment=""):
        self.feedback.append(
            dict(thread_key=thread_key, message_ts=message_ts, user_id=user_id,
                 rating=rating, comment=comment)
        )

    def save_reply(self, thread_key, message_ts, content, reasoning, ttl_days):
        self.replies[(thread_key, message_ts)] = (
            content, reasoning, utcnow() + timedelta(days=ttl_days))

    def get_replies(self, thread_key, message_ts):
        now, out = utcnow(), {}
        for ts in message_ts:
            item = self.replies.get((thread_key, ts))
            if item and item[2] > now:
                out[ts] = (item[0], item[1])
        return out

    def expire(self):
        now = utcnow()
        threads = [k for k, (_, exp) in self.threads.items() if exp < now]
        for k in threads:
            del self.threads[k]
        events = [k for k, t in self.events.items() if t < now - timedelta(days=1)]
        for k in events:
            del self.events[k]
        replies = [k for k, v in self.replies.items() if v[2] < now]
        for k in replies:
            del self.replies[k]
        return {"thread_state": len(threads), "processed_events": len(events),
                "bot_replies": len(replies)}


# ---------------------------------------------------------------- postgres


class PostgresStore:
    def __init__(self, database_url: str) -> None:
        import psycopg
        from pgvector.psycopg import register_vector
        from psycopg_pool import ConnectionPool  # type: ignore[import-not-found]

        self._pool = ConnectionPool(
            database_url,
            min_size=1,
            max_size=5,
            configure=lambda conn: register_vector(conn),
            open=True,
        )
        self._psycopg = psycopg

    def _conn(self):
        return self._pool.connection()

    def mark_event_processed(self, event_id):
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO processed_events (event_id) VALUES (%s) "
                "ON CONFLICT DO NOTHING",
                (event_id,),
            )
            return cur.rowcount == 1

    def get_thread_state(self, key):
        with self._conn() as conn:
            row = conn.execute(
                "SELECT thread_key, summary, summarized_through_ts, attachment_full, "
                "attachment_condensed, attachment_file_ids, topic FROM thread_state "
                "WHERE thread_key = %s AND expires_at > now()",
                (key,),
            ).fetchone()
        if not row:
            return None
        return ThreadState(*row[:5], attachment_file_ids=list(row[5] or []), topic=row[6])

    def save_thread_state(self, state, ttl_days):
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO thread_state (thread_key, summary, summarized_through_ts,
                    attachment_full, attachment_condensed, attachment_file_ids, topic,
                    updated_at, expires_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, now(), now() + make_interval(days => %s))
                ON CONFLICT (thread_key) DO UPDATE SET
                    summary = EXCLUDED.summary,
                    summarized_through_ts = EXCLUDED.summarized_through_ts,
                    attachment_full = EXCLUDED.attachment_full,
                    attachment_condensed = EXCLUDED.attachment_condensed,
                    attachment_file_ids = EXCLUDED.attachment_file_ids,
                    topic = EXCLUDED.topic,
                    updated_at = now(),
                    expires_at = EXCLUDED.expires_at
                """,
                (
                    state.thread_key, state.summary, state.summarized_through_ts,
                    state.attachment_full, state.attachment_condensed,
                    state.attachment_file_ids, state.topic, ttl_days,
                ),
            )

    _TAGS = ("sector", "feedback_type", "stage")

    def search_chunks(self, embedding, k, filters=None):
        import numpy as np

        where, params = [], []
        for col, val in (filters or {}).items():
            if col in self._TAGS:
                where.append(f"{col} = %s")
                params.append(val)
        sql = (
            "SELECT content, source, sector, feedback_type, stage, doc_date, "
            "1 - (embedding <=> %s) AS score FROM knowledge_chunks "
            + (("WHERE " + " AND ".join(where)) if where else "")
            + " ORDER BY embedding <=> %s LIMIT %s"
        )
        vec = np.array(embedding, dtype=np.float32)
        with self._conn() as conn:
            rows = conn.execute(sql, [vec, *params, vec, k]).fetchall()
        out = []
        for content, source, sector, ftype, stage, ddate, score in rows:
            tags = {k_: v for k_, v in (("sector", sector), ("feedback_type", ftype),
                                         ("stage", stage), ("doc_date", ddate)) if v}
            out.append(Chunk(content=content, source=source,
                             tags={k_: str(v) for k_, v in tags.items()}, score=float(score)))
        return out

    def insert_chunks(self, chunks):
        import numpy as np

        with self._conn() as conn, conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO knowledge_chunks (source, content, embedding, sector, "
                "feedback_type, stage, doc_date) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (c.source, c.content, np.array(c.embedding, dtype=np.float32),
                     c.sector, c.feedback_type, c.stage, c.doc_date)
                    for c in chunks
                ],
            )
        return len(chunks)

    def delete_source(self, source):
        with self._conn() as conn:
            return conn.execute(
                "DELETE FROM knowledge_chunks WHERE source = %s", (source,)
            ).rowcount

    def record_request(self, user_id, thread_key, usage):
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO request_log (user_id, thread_key, input_tokens, output_tokens, "
                "cache_read_tokens, cache_write_tokens, cost_usd) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (user_id, thread_key, usage.input_tokens, usage.output_tokens,
                 usage.cache_read_tokens, usage.cache_write_tokens, usage.cost_usd),
            )

    def count_requests_since(self, user_id, since):
        with self._conn() as conn:
            return conn.execute(
                "SELECT count(*) FROM request_log WHERE user_id = %s AND created_at >= %s",
                (user_id, since),
            ).fetchone()[0]

    def spend_since(self, since):
        with self._conn() as conn:
            val = conn.execute(
                "SELECT coalesce(sum(cost_usd), 0) FROM request_log WHERE created_at >= %s",
                (since,),
            ).fetchone()[0]
        return float(val)

    def save_feedback(self, thread_key, message_ts, user_id, rating, comment=""):
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO feedback (thread_key, message_ts, user_id, rating, comment) "
                "VALUES (%s, %s, %s, %s, %s)",
                (thread_key, message_ts, user_id, rating, comment or None),
            )

    def save_reply(self, thread_key, message_ts, content, reasoning, ttl_days):
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO bot_replies (thread_key, message_ts, content, reasoning, expires_at) "
                "VALUES (%s, %s, %s, %s, now() + make_interval(days => %s)) "
                "ON CONFLICT (thread_key, message_ts) DO UPDATE SET content = EXCLUDED.content, "
                "reasoning = EXCLUDED.reasoning, expires_at = EXCLUDED.expires_at",
                (thread_key, message_ts, content, reasoning, ttl_days),
            )

    def get_replies(self, thread_key, message_ts):
        if not message_ts:
            return {}
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT message_ts, content, reasoning FROM bot_replies "
                "WHERE thread_key = %s AND message_ts = ANY(%s) AND expires_at > now()",
                (thread_key, list(message_ts)),
            ).fetchall()
        return {ts: (content, reasoning) for ts, content, reasoning in rows}

    def expire(self):
        with self._conn() as conn:
            t = conn.execute("DELETE FROM thread_state WHERE expires_at < now()").rowcount
            e = conn.execute(
                "DELETE FROM processed_events WHERE created_at < now() - interval '1 day'"
            ).rowcount
            r = conn.execute("DELETE FROM bot_replies WHERE expires_at < now()").rowcount
        return {"thread_state": t, "processed_events": e, "bot_replies": r}


def make_store(database_url: str) -> Store:
    if database_url:
        return PostgresStore(database_url)
    return InMemoryStore()
