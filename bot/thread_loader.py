"""Reads threads and channel context from Slack (Slack is the source of truth)."""

from __future__ import annotations

import logging
import threading

log = logging.getLogger(__name__)

MAX_THREAD_MESSAGES = 1000


def load_thread(client, channel: str, thread_ts: str) -> list[dict]:
    messages: list[dict] = []
    cursor = None
    while True:
        resp = client.conversations_replies(
            channel=channel, ts=thread_ts, limit=200, cursor=cursor
        )
        messages.extend(resp.get("messages", []))
        cursor = (resp.get("response_metadata") or {}).get("next_cursor")
        if not cursor or len(messages) >= MAX_THREAD_MESSAGES:
            break
    messages.sort(key=lambda m: float(m.get("ts", 0)))
    return messages


def load_background(
    client, channel: str, before_ts: str, limit: int, window_s: int
) -> list[dict]:
    """The last `limit` top-level messages within `window_s` seconds before `before_ts`."""
    oldest = f"{float(before_ts) - window_s:.6f}"
    try:
        resp = client.conversations_history(
            channel=channel, latest=before_ts, oldest=oldest, limit=limit, inclusive=False
        )
    except Exception:
        log.exception("could not load channel background")
        return []
    return sorted(resp.get("messages", []), key=lambda m: float(m.get("ts", 0)))


class UserNames:
    """Caches Slack user id -> display name."""

    def __init__(self, client) -> None:
        self.client = client
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()

    def __call__(self, user_id: str) -> str:
        if not user_id:
            return "someone"
        with self._lock:
            if user_id in self._cache:
                return self._cache[user_id]
        name = user_id
        try:
            user = self.client.users_info(user=user_id)["user"]
            profile = user.get("profile", {})
            name = (
                profile.get("display_name")
                or profile.get("real_name")
                or user.get("real_name")
                or user.get("name")
                or user_id
            )
        except Exception:
            log.warning("users_info failed for %s", user_id)
        with self._lock:
            self._cache[user_id] = name
        return name
