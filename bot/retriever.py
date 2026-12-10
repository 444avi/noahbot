"""Finds examples of how Noah handled similar questions.

Re-run on every turn with the *current* question plus a one-line thread topic.
Results go into the current turn only and are never stored in thread history.
"""

from __future__ import annotations

import logging

from .embeddings import Embedder
from .models import Chunk
from .store import Store
from .tokens import estimate

log = logging.getLogger(__name__)


class Retriever:
    def __init__(self, store: Store, embedder: Embedder, top_k: int = 8) -> None:
        self.store, self.embedder, self.top_k = store, embedder, top_k

    def retrieve(
        self,
        question: str,
        topic: str = "",
        *,
        budget_tokens: int,
        filters: dict[str, str] | None = None,
    ) -> list[Chunk]:
        query = f"{topic}\n{question}".strip() if topic else question
        if not query:
            return []
        try:
            [vec] = self.embedder.embed([query], "query")
            chunks = self.store.search_chunks(vec, self.top_k, filters)
            if not chunks and filters:  # tag filter too narrow: fall back to unfiltered
                chunks = self.store.search_chunks(vec, self.top_k, None)
        except Exception:  # retrieval is best-effort; answer from the persona alone
            log.exception("retrieval failed")
            return []
        return fit_budget(chunks, budget_tokens)


def fit_budget(chunks: list[Chunk], budget_tokens: int) -> list[Chunk]:
    kept, used = [], 0
    for c in chunks:
        cost = estimate(c.content) + 20  # + label overhead
        if used + cost > budget_tokens:
            continue  # a shorter, lower-ranked chunk may still fit
        kept.append(c)
        used += cost
    return kept
