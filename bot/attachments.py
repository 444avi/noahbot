"""Downloads Slack files and extracts their text (PDF decks/memos, text files)."""

from __future__ import annotations

import io
import logging

import httpx

from .models import SlackFile

log = logging.getLogger(__name__)

MAX_BYTES = 25 * 1024 * 1024
TEXT_MIMES = ("text/", "application/json", "application/markdown")


def download(file: SlackFile, bot_token: str) -> bytes:
    resp = httpx.get(
        file.url,
        headers={"Authorization": f"Bearer {bot_token}"},
        follow_redirects=True,
        timeout=60,
    )
    resp.raise_for_status()
    if len(resp.content) > MAX_BYTES:
        raise ValueError(f"{file.name} is larger than {MAX_BYTES // (1024 * 1024)} MB")
    return resp.content


def extract_text(name: str, mimetype: str, data: bytes) -> str:
    if mimetype == "application/pdf" or name.lower().endswith(".pdf"):
        return _pdf_text(data)
    if mimetype.startswith(TEXT_MIMES) or name.lower().endswith((".txt", ".md")):
        return data.decode("utf-8", errors="replace")
    raise ValueError(f"unsupported file type for {name} ({mimetype}); send a PDF or text file")


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        pages.append(f"[Page/slide {i}]\n{text or '(no extractable text: likely an image)'}")
    return "\n\n".join(pages)


def extract_files(files: list[SlackFile], bot_token: str) -> tuple[str, list[str]]:
    """Returns (combined text, errors to tell the user about)."""
    parts, errors = [], []
    for f in files:
        try:
            text = extract_text(f.name, f.mimetype, download(f, bot_token))
            parts.append(f"=== {f.name} ===\n{text}")
        except Exception as exc:
            log.warning("could not read %s: %s", f.name, exc)
            errors.append(f"Couldn't read *{f.name}*: {exc}")
    return "\n\n".join(parts), errors
