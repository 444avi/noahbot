"""Turns raw Slack messages into clean `Turn`s for the prompt.

Strips Slack noise (joins, emoji-only replies, other bots) and converts Slack
markup to plain text:  <@U123> -> @name, <#C1|general> -> #general,
<https://x|label> -> label (https://x), <!here> -> @here, &amp; -> &.
"""

from __future__ import annotations

import html
import re
from typing import Callable, Iterable

from .models import SlackFile, Turn

NOISE_SUBTYPES = {
    "channel_join",
    "channel_leave",
    "group_join",
    "group_leave",
    "channel_topic",
    "channel_purpose",
    "channel_name",
    "pinned_item",
    "unpinned_item",
    "message_deleted",
    "tombstone",
}

_EMOJI_ONLY = re.compile(r"^(\s*:[a-z0-9_+\-']+:\s*)+$", re.IGNORECASE)
_USER = re.compile(r"<@([UW][A-Z0-9]+)(?:\|([^>]+))?>")
_CHANNEL = re.compile(r"<#([CG][A-Z0-9]+)(?:\|([^>]*))?>")
_SPECIAL = re.compile(r"<!(here|channel|everyone)(?:\|[^>]*)?>")
_SUBTEAM = re.compile(r"<!subteam\^[A-Z0-9]+(?:\|([^>]+))?>")
_LINK = re.compile(r"<((?:https?|mailto):[^|>]+)(?:\|([^>]+))?>")

NameLookup = Callable[[str], str]


def clean_text(text: str, name_for: NameLookup, bot_user_id: str = "") -> str:
    if not text:
        return ""
    if bot_user_id:  # the bot's own mention carries no meaning in the question
        text = re.sub(rf"<@{bot_user_id}(?:\|[^>]+)?>\s*", "", text)
    text = _USER.sub(lambda m: "@" + (m.group(2) or name_for(m.group(1))), text)
    text = _CHANNEL.sub(lambda m: "#" + (m.group(2) or m.group(1)), text)
    text = _SPECIAL.sub(lambda m: "@" + m.group(1), text)
    text = _SUBTEAM.sub(lambda m: "@" + (m.group(1) or "group").lstrip("@"), text)

    def _link(m: re.Match) -> str:
        url, label = m.group(1), m.group(2)
        if not label or label == url:
            return url.removeprefix("mailto:")
        return f"{label} ({url})"

    text = _LINK.sub(_link, text)
    text = html.unescape(text)
    return re.sub(r"[ \t]+\n", "\n", text).strip()


def is_noise(msg: dict, bot_user_id: str, bot_id: str = "") -> bool:
    if msg.get("subtype") in NOISE_SUBTYPES:
        return True
    from_us = msg.get("user") == bot_user_id or (bot_id and msg.get("bot_id") == bot_id)
    if (msg.get("bot_id") or msg.get("subtype") == "bot_message") and not from_us:
        return True  # other bots
    text = (msg.get("text") or "").strip()
    has_files = bool(msg.get("files"))
    if not text and not has_files:
        return True
    if text and _EMOJI_ONLY.match(text) and not has_files:
        return True
    return False


def _files(msg: dict) -> list[SlackFile]:
    out = []
    for f in msg.get("files") or []:
        url = f.get("url_private_download") or f.get("url_private")
        if not url:
            continue
        out.append(
            SlackFile(
                id=f.get("id", ""),
                name=f.get("name", "file"),
                mimetype=f.get("mimetype", ""),
                url=url,
            )
        )
    return out


def clean_messages(
    messages: Iterable[dict],
    *,
    bot_user_id: str,
    name_for: NameLookup,
    bot_id: str = "",
) -> list[Turn]:
    turns: list[Turn] = []
    for msg in messages:
        if is_noise(msg, bot_user_id, bot_id):
            continue
        from_us = msg.get("user") == bot_user_id or (bot_id and msg.get("bot_id") == bot_id)
        text = clean_text(msg.get("text", ""), name_for, bot_user_id)
        files = [] if from_us else _files(msg)
        if not text and not files:
            continue
        turns.append(
            Turn(
                role="assistant" if from_us else "user",
                text=text,
                ts=msg.get("ts", ""),
                author="" if from_us else name_for(msg.get("user", "")),
                files=files,
            )
        )
    return turns
