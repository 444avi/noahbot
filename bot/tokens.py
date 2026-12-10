"""Token counts for budgeting prompt layers.

Uses the model's own Hugging Face tokenizer when one is configured and loads;
otherwise falls back to ~4 characters per token. Call `configure()` once at
startup (bot.app does). The tokenizer is loaded on first use after that, and a
failed load is logged once and never retried.

Real usage still comes from the server's `usage` field after each call.
"""

from __future__ import annotations

import logging
import threading

log = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4

_name: str = ""
_trust_remote_code = False
_tokenizer = None
_failed = False
_lock = threading.Lock()


def configure(name: str, trust_remote_code: bool = False) -> None:
    """Set the Hugging Face tokenizer to use ("" disables it)."""
    global _name, _trust_remote_code, _tokenizer, _failed
    with _lock:
        _name, _trust_remote_code = name, trust_remote_code
        _tokenizer, _failed = None, False


def _get_tokenizer():
    global _tokenizer, _failed
    if _tokenizer is not None or _failed or not _name:
        return _tokenizer
    with _lock:
        if _tokenizer is None and not _failed:
            try:
                from transformers import AutoTokenizer

                _tokenizer = AutoTokenizer.from_pretrained(
                    _name, trust_remote_code=_trust_remote_code
                )
                log.info("loaded tokenizer %s", _name)
            except Exception as exc:
                _failed = True
                log.warning(
                    "could not load tokenizer %s (%s); using a ~4 chars/token estimate",
                    _name, exc,
                )
    return _tokenizer


def tokenizer_loaded() -> bool:
    return _get_tokenizer() is not None


def estimate(text: str) -> int:
    if not text:
        return 0
    tok = _get_tokenizer()
    if tok is not None:
        try:
            return len(tok.encode(text, add_special_tokens=False))
        except Exception:
            log.debug("tokenizer encode failed; falling back to estimate")
    return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


def truncate_to(text: str, max_tokens: int) -> tuple[str, bool]:
    """Cut `text` to roughly `max_tokens`. Returns (text, was_truncated)."""
    if estimate(text) <= max_tokens:
        return text, False
    # proportional cut by characters, then tighten
    ratio = max_tokens / max(estimate(text), 1)
    max_chars = int(len(text) * ratio)
    cut = text[:max_chars]
    for sep in ("\n\n", "\n", ". "):  # end on a paragraph or sentence boundary when close
        idx = cut.rfind(sep)
        if idx > max_chars * 0.8:
            cut = cut[: idx + len(sep)]
            break
    while cut and estimate(cut) > max_tokens:
        cut = cut[: int(len(cut) * 0.95)]
    return cut.rstrip(), True
