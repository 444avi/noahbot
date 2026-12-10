"""Decides whether Noah Bot should respond to a Slack event (BUILD_PLAN.md §3).

| Where            | Starts a conversation              | Continues it                        |
|------------------|------------------------------------|-------------------------------------|
| #noah-bot        | any top-level message              | any reply in that thread            |
| other channels   | @mention (always answers in thread)| thread replies that @mention the bot|
| DMs              | any message                        | thread replies                      |

Slack sends an `app_mention` event AND a `message` event for a message that
mentions the bot. To answer exactly once:
- in #noah-bot and DMs we act on `message` events and ignore `app_mention`;
- everywhere else we act on `app_mention` and ignore `message`.

This module is pure (no Slack calls) so it can be unit tested directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Kind = Literal["noah_channel", "mention", "dm"]

# message subtypes that are never a question for the bot
IGNORED_SUBTYPES = {
    "message_changed",
    "message_deleted",
    "message_replied",
    "channel_join",
    "channel_leave",
    "group_join",
    "group_leave",
    "channel_topic",
    "channel_purpose",
    "channel_name",
    "pinned_item",
    "unpinned_item",
    "bot_message",
    "ekm_access_denied",
    "tombstone",
}
# Allowed: "file_share" (a member posting a deck with a question) and
# "thread_broadcast" (a thread reply also sent to the channel).


@dataclass(frozen=True)
class Decision:
    respond: bool
    reason: str
    kind: Kind | None = None
    thread_ts: str = ""  # thread to load and reply into
    is_new_thread: bool = False
    # top-level mention outside #noah-bot: include a little preceding channel context
    include_background: bool = False


def _skip(reason: str) -> Decision:
    return Decision(respond=False, reason=reason)


def route(
    event: dict,
    event_type: str,
    *,
    bot_user_id: str,
    noah_channel_id: str,
    team_id: str = "",
    allowed_team_id: str = "",
) -> Decision:
    if allowed_team_id and team_id and team_id != allowed_team_id:
        return _skip("other workspace")

    if event.get("bot_id") or event.get("user") == bot_user_id:
        return _skip("from a bot")
    subtype = event.get("subtype")
    if subtype in IGNORED_SUBTYPES:
        return _skip(f"ignored subtype {subtype}")
    if not event.get("user"):
        return _skip("no user")

    channel = event.get("channel", "")
    channel_type = event.get("channel_type", "")
    ts = event.get("ts", "")
    parent_ts = event.get("thread_ts")
    is_reply = bool(parent_ts) and parent_ts != ts
    thread_ts = parent_ts if is_reply else ts

    is_dm = channel_type == "im" or channel.startswith("D")
    is_noah = bool(noah_channel_id) and channel == noah_channel_id

    if is_dm or is_noah:
        kind: Kind = "dm" if is_dm else "noah_channel"
        if event_type == "app_mention":
            return _skip("mention in dm/noah channel is handled via the message event")
        if event_type != "message":
            return _skip(f"unhandled event {event_type}")
        return Decision(True, "dm/noah channel message", kind, thread_ts, not is_reply)

    # any other channel: only explicit mentions
    if event_type != "app_mention":
        return _skip("non-mention message outside #noah-bot")
    mention = f"<@{bot_user_id}>"
    if bot_user_id and mention not in event.get("text", ""):
        return _skip("app_mention without our mention token")  # defensive
    return Decision(
        True,
        "mention",
        "mention",
        thread_ts,
        is_new_thread=not is_reply,
        include_background=not is_reply,
    )
