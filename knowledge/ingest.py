"""Chunk, tag, embed and store Noah's source material.

Put files in knowledge/raw/ (gitignored): .md, .txt or .pdf. Tag a file by
adding a front-matter block at the top of a .md/.txt file:

    ---
    source: Feedback on Acme deck (Slack, 2026-03)
    sector: fintech
    feedback_type: deck_review      # deck_review | memo_critique | company_take | general
    stage: seed
    date: 2026-03-14
    ---

or a sidecar `<file>.meta` with the same `key: value` lines (for PDFs).

Usage:
    python -m knowledge.ingest                 # ingest everything in knowledge/raw
    python -m knowledge.ingest path/to/file.md # one file
    python -m knowledge.ingest --dry-run       # print chunks, embed/store nothing

Re-ingesting a file replaces its previous chunks (matched by `source`).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot.config import Config  # noqa: E402
from bot.embeddings import make_embedder  # noqa: E402
from bot.store import NewChunk, make_store  # noqa: E402
from bot.tokens import estimate  # noqa: E402

RAW_DIR = ROOT / "knowledge" / "raw"
TAG_KEYS = {"source", "sector", "feedback_type", "stage", "date"}
CHUNK_TOKENS = 400
OVERLAP_TOKENS = 50


def parse_meta(text: str) -> dict[str, str]:
    meta = {}
    for line in text.splitlines():
        m = re.match(r"^\s*([a-z_]+)\s*:\s*(.*?)\s*(#.*)?$", line)
        if m and m.group(1) in TAG_KEYS and m.group(2):
            meta[m.group(1)] = m.group(2)
    return meta


def read_document(path: Path) -> tuple[str, dict[str, str]]:
    meta: dict[str, str] = {}
    sidecar = path.with_suffix(path.suffix + ".meta")
    if sidecar.exists():
        meta.update(parse_meta(sidecar.read_text(encoding="utf-8")))
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        text = "\n\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    else:
        text = path.read_text(encoding="utf-8")
        fm = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
        if fm:
            meta.update(parse_meta(fm.group(1)))
            text = text[fm.end():]
    meta.setdefault("source", path.name)
    return text.strip(), meta


def chunk_text(text: str, max_tokens: int = CHUNK_TOKENS, overlap: int = OVERLAP_TOKENS) -> list[str]:
    """Paragraph-aware chunks of ~max_tokens with a short overlap between them."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    # split oversized paragraphs on sentences
    pieces: list[str] = []
    for p in paras:
        if estimate(p) <= max_tokens:
            pieces.append(p)
            continue
        buf = ""
        for sent in re.split(r"(?<=[.!?])\s+", p):
            if buf and estimate(buf + " " + sent) > max_tokens:
                pieces.append(buf)
                buf = sent
            else:
                buf = f"{buf} {sent}".strip()
        if buf:
            pieces.append(buf)

    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        if buf and estimate(buf + "\n\n" + piece) > max_tokens:
            chunks.append(buf)
            tail = buf[-overlap * 4:]  # ~overlap tokens of context carried forward
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            buf = f"{tail}\n\n{piece}" if overlap else piece
        else:
            buf = f"{buf}\n\n{piece}" if buf else piece
    if buf:
        chunks.append(buf)
    return chunks


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    files = args.paths or sorted(
        p for p in RAW_DIR.rglob("*")
        if p.suffix.lower() in {".md", ".txt", ".pdf"} and p.is_file()
    )
    if not files:
        sys.exit(f"No material found. Put .md/.txt/.pdf files in {RAW_DIR}")

    config = Config.from_env()
    if not args.dry_run and not config.database_url:
        sys.exit("DATABASE_URL is required to store chunks (or use --dry-run).")
    embedder = None if args.dry_run else make_embedder(
        config.embeddings_provider, config.embeddings_api_key,
        config.embeddings_model, config.embedding_dim,
    )
    store = None if args.dry_run else make_store(config.database_url)

    total = 0
    for path in files:
        text, meta = read_document(path)
        chunks = chunk_text(text)
        print(f"{path.name}: {len(chunks)} chunks  tags={meta}")
        if args.dry_run:
            for i, c in enumerate(chunks):
                print(f"  --- chunk {i} (~{estimate(c)} tokens)\n  {c[:200]!r}")
            continue
        vectors = embedder.embed(chunks, "document")
        store.delete_source(meta["source"])
        total += store.insert_chunks([
            NewChunk(
                content=c, source=meta["source"], embedding=v,
                sector=meta.get("sector"), feedback_type=meta.get("feedback_type"),
                stage=meta.get("stage"), doc_date=meta.get("date"),
            )
            for c, v in zip(chunks, vectors)
        ])
    if not args.dry_run:
        print(f"Stored {total} chunks.")


if __name__ == "__main__":
    main()
