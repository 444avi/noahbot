"""Embedding providers behind one small interface.

- VoyageEmbedder: production (Claude has no embeddings endpoint of its own).
- FakeEmbedder:  deterministic hashed bag-of-words; no network, no key. Good
  enough for local dev and tests, useless for real semantic search.

Add another provider by implementing `embed(texts, input_type)`.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Literal, Protocol

InputType = Literal["query", "document"]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str], input_type: InputType) -> list[list[float]]: ...


class FakeEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def embed(self, texts, input_type="document"):
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class VoyageEmbedder:
    URL = "https://api.voyageai.com/v1/embeddings"
    BATCH = 128

    def __init__(self, api_key: str, model: str = "voyage-3.5", dim: int = 1024) -> None:
        if not api_key:
            raise ValueError("EMBEDDINGS_API_KEY is required for the voyage provider")
        self.api_key, self.model, self.dim = api_key, model, dim

    def embed(self, texts, input_type="document"):
        import httpx

        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            resp = httpx.post(
                self.URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "input": texts[i : i + self.BATCH],
                    "model": self.model,
                    "input_type": input_type,
                    "output_dimension": self.dim,
                },
                timeout=60,
            )
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            out.extend(d["embedding"] for d in data)
        return out


def make_embedder(provider: str, api_key: str = "", model: str = "", dim: int = 1024) -> Embedder:
    if provider == "voyage":
        return VoyageEmbedder(api_key, model or "voyage-3.5", dim)
    if provider == "fake":
        return FakeEmbedder(dim)
    raise ValueError(f"unknown EMBEDDINGS_PROVIDER {provider!r}")
