"""Run Noah Bot on the eval cases and produce a blind rating sheet for Noah.

Each case in evals/cases.jsonl:
    {"id": "...", "task": "deck_review|memo_critique|company_take|general",
     "input": "member's message", "attachment_text": "optional extracted text",
     "reference": "what Noah actually said"}

Output (evals/out/<timestamp>/):
    blind_sheet.csv  for Noah: the input and two unlabeled answers (A/B) per case,
                     one the bot's and one his real answer, with empty rating columns
                     (1-5 "sounds like me", 1-5 "would I say this").
    key.json         which of A/B is the bot, per case. Don't share with Noah.
    responses.jsonl  raw bot outputs, token layers and usage, for debugging.

Then score with:  python -m evals.run_evals --score evals/out/<timestamp>

Every non-dry run sends one request per case (plus helper calls for
attachments) to LLM_BASE_URL, which counts against the API key's daily token
cap. --dry-run builds the prompts only.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot import tokens  # noqa: E402
from bot.config import Config  # noqa: E402
from bot.context_builder import build_context  # noqa: E402
from bot.embeddings import make_embedder  # noqa: E402
from bot.models import ThreadState, Turn  # noqa: E402
from bot.persona import load_persona  # noqa: E402
from bot.retriever import Retriever  # noqa: E402
from bot.store import make_store  # noqa: E402

CASES = ROOT / "evals" / "cases.jsonl"
OUT = ROOT / "evals" / "out"


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(cases: list[dict], dry_run: bool, seed: int) -> Path:
    config = Config.from_env()
    tokens.configure(config.llm_tokenizer, config.llm_tokenizer_trust_remote_code)
    persona = load_persona(config.persona_dir)
    store = make_store(config.database_url)
    retriever = Retriever(
        store,
        make_embedder(config.embeddings_provider, config.embeddings_api_key,
                      config.embeddings_model, config.embedding_dim),
        config.retrieval_top_k,
    )
    llm = None
    if not dry_run:
        from bot.llm import make_llm

        llm = make_llm(config)

    out_dir = OUT / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    key, rows = {}, []

    with (out_dir / "responses.jsonl").open("w") as raw:
        for case in cases:
            turns = [Turn(role="user", text=case["input"], ts="1.0", author="Member")]
            retrieved = retriever.retrieve(case["input"], budget_tokens=config.budgets.retrieval)
            ctx = build_context(
                persona=persona, turns=turns, state=ThreadState(thread_key=case["id"]),
                budgets=config.budgets, retrieved=retrieved,
                new_attachment_text=case.get("attachment_text", ""),
                condense=llm.condense if llm else None,
            )
            if dry_run:
                print(f"--- {case['id']} template={ctx.template} layers={ctx.layer_tokens}")
                continue
            result = llm.answer(ctx.system, ctx.messages, effort=llm.effort_for(ctx.template))
            print(f"{case['id']}: {result.usage.output_tokens} output tokens "
                  f"({result.reasoning_tokens} reasoning), finish={result.stop_reason}, "
                  f"daily tokens left={result.daily_remaining}")
            raw.write(json.dumps({
                "id": case["id"], "answer": result.text, "stop_reason": result.stop_reason,
                "layers": ctx.layer_tokens, "usage": vars(result.usage),
            }) + "\n")
            bot_is_a = rng.random() < 0.5
            a, b = (result.text, case["reference"]) if bot_is_a else (case["reference"], result.text)
            key[case["id"]] = "A" if bot_is_a else "B"
            rows.append({"id": case["id"], "input": case["input"], "answer_A": a, "answer_B": b,
                         "A_sounds_like_me_1to5": "", "A_would_say_this_1to5": "",
                         "B_sounds_like_me_1to5": "", "B_would_say_this_1to5": "", "notes": ""})

    if not dry_run:
        with (out_dir / "blind_sheet.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (out_dir / "key.json").write_text(json.dumps(key, indent=2))
        print(f"Wrote {out_dir}/blind_sheet.csv (share) and key.json (keep private)")
    return out_dir


def score(out_dir: Path) -> None:
    key = json.loads((out_dir / "key.json").read_text())
    with (out_dir / "blind_sheet.csv").open() as f:
        rows = list(csv.DictReader(f))
    bot, ref = [], []
    for row in rows:
        side = key[row["id"]]
        other = "B" if side == "A" else "A"
        for s, bucket in ((side, bot), (other, ref)):
            vals = [row[f"{s}_sounds_like_me_1to5"], row[f"{s}_would_say_this_1to5"]]
            if all(v.strip() for v in vals):
                bucket.append(sum(float(v) for v in vals) / 2)
    if not bot:
        sys.exit("No ratings filled in yet.")
    print(f"Bot average:            {sum(bot) / len(bot):.2f} over {len(bot)} cases (target >= 4)")
    if ref:
        print(f"Real-answer average:    {sum(ref) / len(ref):.2f} (sanity check)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", type=Path, default=CASES)
    p.add_argument("--dry-run", action="store_true", help="build prompts only, no API calls")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--score", type=Path, help="score a filled-in run directory")
    args = p.parse_args()
    if args.score:
        score(args.score)
    else:
        run(load_cases(args.cases), args.dry_run, args.seed)


if __name__ == "__main__":
    main()
