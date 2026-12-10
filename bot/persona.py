"""Loads the persona spec and response templates into one stable system prompt.

Keep this text byte-identical between requests (no dates, IDs or per-user
details): it is the cached prefix of every call.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

PLACEHOLDER_MARKER = "TODO(persona)"


def load_persona(persona_dir: Path) -> str:
    system = (persona_dir / "system_prompt.md").read_text(encoding="utf-8")
    system = re.sub(r"<!--.*?-->", "", system, flags=re.DOTALL).strip()  # editor notes
    templates_dir = persona_dir / "templates"
    parts = [system, "\n# Response templates\n"]
    for path in sorted(templates_dir.glob("*.md")):
        parts.append(f'<template name="{path.stem}">\n{path.read_text(encoding="utf-8").strip()}\n</template>')
    text = "\n\n".join(parts)
    if PLACEHOLDER_MARKER in text:
        log.warning(
            "persona still contains %s placeholders: answers will not sound like Noah yet",
            PLACEHOLDER_MARKER,
        )
    return text
