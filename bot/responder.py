"""Formats answers as Slack Block Kit messages with feedback buttons."""

from __future__ import annotations

import json
import re

DISCLAIMER = "🤖 AI approximation of Noah, not Noah himself. Not a decision or commitment by the fund."
NEW_THREAD_NOTE = (
    "_This thread is getting long. For a new topic, start a fresh thread so I stay focused._"
)
SECTION_LIMIT = 2900  # Slack caps section text at 3000 chars
FEEDBACK_ACTIONS = {
    "feedback_up": ("👍", "up"),
    "feedback_down": ("👎", "down"),
    "feedback_not_noah": ("Noah wouldn't say this", "not_noah"),
}


def to_slack_mrkdwn(text: str) -> str:
    """Defensive conversion of common Markdown to Slack mrkdwn."""
    text = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)  # **bold** -> *bold*
    text = re.sub(r"^#{1,6}\s+(.+)$", r"*\1*", text, flags=re.MULTILINE)  # headings
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"<\2|\1>", text)  # links
    return text


def split_sections(text: str, limit: int = SECTION_LIMIT) -> list[str]:
    chunks, buf = [], ""
    for para in text.split("\n\n"):
        while len(para) > limit:  # one huge paragraph
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(para[:limit])
            para = para[limit:]
        candidate = f"{buf}\n\n{para}" if buf else para
        if len(candidate) > limit:
            chunks.append(buf)
            buf = para
        else:
            buf = candidate
    if buf:
        chunks.append(buf)
    return chunks or [""]


def answer_blocks(text: str, thread_key: str, suggest_new_thread: bool = False) -> list[dict]:
    body = to_slack_mrkdwn(text)
    blocks: list[dict] = [
        {"type": "section", "text": {"type": "mrkdwn", "text": part}}
        for part in split_sections(body)
    ][:45]
    if suggest_new_thread:
        blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": NEW_THREAD_NOTE}]})
    blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": DISCLAIMER}]})
    blocks.append(
        {
            "type": "actions",
            "block_id": "noahbot_feedback",
            "elements": [
                {
                    "type": "button",
                    "action_id": action_id,
                    "text": {"type": "plain_text", "text": label, "emoji": True},
                    "value": json.dumps({"k": thread_key, "r": rating}),
                }
                for action_id, (label, rating) in FEEDBACK_ACTIONS.items()
            ],
        }
    )
    return blocks


def parse_feedback_value(value: str) -> tuple[str, str]:
    data = json.loads(value)
    return data["k"], data["r"]
