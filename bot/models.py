"""Plain data types shared across modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Role = Literal["user", "assistant"]


@dataclass
class SlackFile:
    id: str
    name: str
    mimetype: str
    url: str  # url_private_download


@dataclass
class Turn:
    """One cleaned message in a thread."""

    role: Role
    text: str
    ts: str
    author: str = ""  # display name for user turns
    files: list[SlackFile] = field(default_factory=list)
    # assistant turns only: the model's reply exactly as returned, and its reasoning
    # trace, replayed verbatim on later turns (IFM requires it). None = not stored
    # (e.g. an error message the bot posted), replayed as Slack text with "" reasoning.
    raw_content: str | None = None
    reasoning: str = ""


@dataclass
class Chunk:
    """A piece of Noah's source material, as returned by retrieval."""

    content: str
    source: str
    tags: dict[str, str] = field(default_factory=dict)
    score: float = 0.0


@dataclass
class ThreadState:
    thread_key: str
    summary: str = ""
    summarized_through_ts: str = ""
    attachment_full: str = ""
    attachment_condensed: str = ""
    attachment_file_ids: list[str] = field(default_factory=list)
    topic: str = ""


def thread_key(team_id: str, channel_id: str, thread_ts: str) -> str:
    return f"{team_id}:{channel_id}:{thread_ts}"
