# Noah Bot

A Slack bot that gives startup and investing feedback in the voice and judgment of
Noah, president of The Silo Fund. It's an AI approximation, labeled as such on every
answer. The full plan is in [BUILD_PLAN.md](BUILD_PLAN.md).

The language model is **Jais-3-MoVA-36B-A4B**, called through IFM's hosted,
OpenAI-compatible API. See [The language model](#the-language-model). Self-hosting is
an [optional alternative](#alternative-self-hosting-the-model).

> **Status:** the code skeleton is complete and tested, but the bot has **no real Noah
> material yet**. The persona and templates are placeholders (search for
> `TODO(persona)`), the eval cases are fake, and the knowledge base is empty. Until
> those are filled in with Noah, answers will be generic, not Noah-like. See
> [What still needs real material](#what-still-needs-real-material).

## How it works

- **Where it answers:** any top-level message or thread reply in `#noah-bot`; an
  `@Noah Bot` mention in any other channel (it always replies in a thread, and replies
  there need another mention); DMs.
- **One Slack thread = one conversation.** Each turn the bot re-reads the thread from
  Slack, cleans it, and builds a layered prompt with a token budget for each layer
  (`bot/context_builder.py`):
  1. persona spec + templates (identical on every request, so the provider's prefix cache can reuse it)
  2. retrieved examples of Noah's past feedback (re-fetched every turn, never kept in history)
  3. attached deck/memo: full text on the first turn, a condensed version after
     (full again when you ask about a specific slide or page)
  4. thread history: the last turns word-for-word (bot replies replayed exactly as the
     model returned them, with their reasoning trace), older turns rolled into a summary
  5. the current question
- The model reasons before answering. Its reasoning (`reasoning_content`, or any
  leftover think tags) is always discarded; only the final answer is posted.
- Duplicate Slack deliveries are dropped by `event_id`, there's a ⏳ reaction while it
  works, a per-user daily limit, and 👍 / 👎 / "Noah wouldn't say this" buttons.

```
bot/
  app.py             Bolt entrypoint (Socket Mode or HTTP)
  router.py          when to answer (BUILD_PLAN §3)
  thread_loader.py   reads threads, pre-mention channel context, user names
  cleaner.py         Slack markup → plain text, drops noise
  attachments.py     downloads Slack files, extracts PDF/text
  retriever.py       searches Noah's material
  embeddings.py      Voyage or fake embedder behind one interface
  context_builder.py the layered prompt, budgets, rolling summary
  llm.py             provider interface + OpenAI-compatible client, reasoning stripped
  tokens.py          token counts via the model's HF tokenizer (or a char estimate)
  responder.py       Slack blocks + feedback buttons
  pipeline.py        the request flow, end to end
  store.py           Postgres+pgvector store, or in-memory for dev
db/schema.sql        tables (BUILD_PLAN §5)
knowledge/ingest.py  chunk, tag, embed and store source material
evals/               eval cases + blind rating sheet generator
jobs/                nightly 30-day cleanup
persona/             system prompt and response templates (placeholders)
tests/               pytest suite (Slack, DB and LLM mocked)
```

## Setup

### 1. Python

Python 3.11+ (developed on 3.14).

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python -m pytest
```

### 2. Create the Slack app

At <https://api.slack.com/apps> → **Create New App** → From scratch.

- **OAuth & Permissions → Bot Token Scopes:** `app_mentions:read`, `chat:write`,
  `channels:history`, `groups:history`, `im:history`, `files:read`, `reactions:write`,
  `users:read`. Install to the workspace and copy the **Bot User OAuth Token**
  (`xoxb-…`) to `SLACK_BOT_TOKEN`.
- **Basic Information:** copy the **Signing Secret** to `SLACK_SIGNING_SECRET`.
- **Socket Mode** (local dev): enable it and create an app-level token with
  `connections:write`; copy it (`xapp-…`) to `SLACK_APP_TOKEN`.
- **Event Subscriptions:** enable, and subscribe to bot events `app_mention`,
  `message.channels`, `message.groups`, `message.im`. (With Socket Mode no Request URL
  is needed; for HTTP mode use `https://<host>/slack/events`.)
- **Interactivity & Shortcuts:** enable (for the feedback buttons). Socket Mode needs
  no URL; HTTP mode uses the same `/slack/events` URL.
- **App Home:** turn on the Messages tab if you want DMs.
- Create `#noah-bot`, `/invite @Noah Bot`, and put its channel ID in `NOAH_CHANNEL_ID`.
  Invite the bot to any private channel where members want to use it.

### 3. Language model API key

Get an API key for IFM's API (usage is tracked in the [IFM Platform](https://platform.ifm.ai)).
You'll put it in `.env` as `LLM_API_KEY` in the next step. `LLM_BASE_URL` and
`LLM_MODEL` already default to IFM's hosted Jais 3. Keep the key out of git: `.env` is
gitignored, and `.env.example` must stay blank.

### 4. Environment

```bash
cp .env.example .env
```

Fill in the values. With `DATABASE_URL` empty the bot uses an in-memory store
(nothing survives a restart) and with `EMBEDDINGS_PROVIDER=fake` retrieval isn't
semantic: fine for trying it out, not for real use.

### 5. Database (for real use)

Any Postgres with pgvector (Supabase and Neon both have it):

```bash
psql "$DATABASE_URL" -f db/schema.sql
```

### 6. Run

The bot needs `LLM_API_KEY` set (or a running self-hosted server, if you went that way).

```bash
.venv/bin/python -m bot.app
```

That's Socket Mode. For HTTP events behind a public URL: `python -m bot.app --http --port 3000`.

Schedule the cleanup job nightly (deletes thread state older than `THREAD_TTL_DAYS`):

```bash
.venv/bin/python -m jobs.expire_threads
```

## The language model

The bot calls **Jais-3-MoVA-36B-A4B** (`IFM/Jais-3-MoVA-36B-A4B`) through IFM's hosted
API at `https://api.ifm.ai/v1`, an OpenAI-compatible `POST /chat/completions` with
`Authorization: Bearer <key>`. Jais 3 is a mixture-of-experts reasoning model
(36B parameters, about 4B active per token, 512K context, Arabic and English).

The client is the `openai` Python SDK with `base_url` set, behind a small provider
interface in `bot/llm.py` (`ChatProvider`). To use an API that isn't OpenAI-style,
implement `chat()` for it and pass it to `LLM`.

### What the bot sends

- **The persona as a real `system` message**, byte-identical on every request.
- **Reasoning effort.** Jais 3 supports only `low` or `high`. `LLM_REASONING_EFFORT`
  (default `low`, for quick Slack replies) applies to most questions;
  `LLM_REASONING_EFFORT_DOCUMENTS` (default `high`) applies to deck reviews and memo
  critiques. IFM's docs show two placements, so it's configurable:
  `LLM_REASONING_EFFORT_PLACEMENT=chat_template_kwargs` (default, sent in `extra_body`),
  `top_level`, or `both`.
- **Sampling** per IFM's Jais 3 guidance for thinking mode: temperature 1.0 (use 0.7
  for mostly-Arabic use), top_p 0.95, and top_k 20, sent in `extra_body` because it's
  an extended parameter. Other penalties stay at their defaults.
- **An explicit `max_tokens`** (`LLM_MAX_TOKENS`, default 32768). The API otherwise
  defaults to the remaining context, and reasoning tokens count against it.
- **`X-Session-ID`**: an opaque per-thread ID (an HMAC of the thread key, never a user
  name), so turns of one thread reach the node that already holds its cached prefix.
  This is best effort and doesn't change results.

### Reasoning traces

The answer is `choices[0].message.content`. The reasoning comes back separately in
`reasoning_content` (mirrored in `reasoning`), and **is never posted to Slack**. As a
safety net, any think tags in `content` (`<ifm|think>`, `<ifm|think_faster>`, ...) are
stripped before posting.

IFM requires multi-turn conversations to **replay each assistant turn exactly as
returned, including its reasoning trace**. So the bot stores each reply's raw content
and trace in `bot_replies` (keyed by thread and Slack message ts, deleted after
`THREAD_TTL_DAYS` like the rest of the thread state) and attaches them to the bot turns
that history keeps word-for-word.

The cost is extra input tokens on every follow-up: each replayed trace adds its
reasoning tokens, typically small at `low` effort and larger at `high`. The traces
count against the history budget, so a long or heavily reasoned thread reaches the
summary threshold sooner. Turns folded into the rolling summary drop their traces.

### Limits and cost

IFM's usage is **free up to 10,000,000 tokens per day per API key** (prompt plus
completion, resetting at 00:00 UTC). The real constraint is that daily cap, not money:

- Each response's `x-ratelimit-remaining-tokens-daily` header is logged. Once today's
  use passes `DAILY_CAP_WARN_FRACTION` (default 80%) of the cap, a warning is logged
  once that day.
- When the cap is reached, the bot posts *"Noah Bot is out of juice for today…"* in the
  thread, with the time until reset.
- Other 429s and transient 5xx/timeout errors are retried up to `LLM_MAX_RETRIES` times
  with backoff and jitter, honouring `Retry-After` (capped at `LLM_RETRY_MAX_WAIT`).
- The per-member daily question limit (`RATE_LIMIT_PER_DAY`) keeps one person from
  using up the club's shared allowance.

Per-request logs include input, output, cached and reasoning tokens. The per-token price
settings default to 0 and can stay there.

## Alternative: self-hosting the model

Jais-3-MoVA-36B-A4B's weights are Apache-2.0, so you can run it yourself instead of
using the hosted API. Point `LLM_BASE_URL` at your server, set `LLM_MODEL` to the name
it serves, and leave `LLM_API_KEY` empty unless your server requires one. Everything
else above applies, except that IFM's limits and session routing don't. Self-hosted
servers need `--enable-prefix-caching` to get the shared-prefix savings.

#### Local development on a Mac

The 4-bit MLX build needs roughly 20 GB for weights, so use a Mac with 32 GB+ of
unified memory.

```bash
pip install mlx-lm
```

```bash
mlx_lm.server --model inception42/Jais-3-MoVA-36B-A4B-MLX-4bit --port 8080
```

Then set `LLM_BASE_URL=http://localhost:8080/v1` and
`LLM_MODEL=inception42/Jais-3-MoVA-36B-A4B-MLX-4bit`.

Or use the GGUF build with llama.cpp's `llama-server` (start it with `--jinja` so it
uses the model's chat template and honors `chat_template_kwargs`) or with Ollama
(`LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL` = the local model tag). Pick a
quantization from the `-GGUF` repo that fits your RAM.

Caveats, not verified here: whether `mlx_lm.server` and Ollama pass
`chat_template_kwargs` through to the template (if not, the effort setting is ignored
and the template's default, `high`, applies), and whether they split reasoning into
`reasoning_content`. The bot strips think tags from the answer either way.

#### Production with vLLM

The model card's recipe (vLLM ≥ 0.30). BF16 on 2×H100 80GB:

```bash
vllm serve inception42/Jais-3-MoVA-36B-A4B --trust-remote-code --dtype bfloat16 --tensor-parallel-size 2 --enable-expert-parallel --reasoning-parser k2_horizon --enable-auto-tool-choice --tool-call-parser k2_horizon --enable-prefix-caching --max-model-len 65536 --port 8000
```

Or the FP8 variant on a single 80 GB GPU (about 36 GB of weights, leaving room for the
KV cache):

```bash
vllm serve inception42/Jais-3-MoVA-36B-A4B-FP8 --trust-remote-code --reasoning-parser k2_horizon --enable-prefix-caching --max-model-len 65536 --port 8000
```

- `--reasoning-parser k2_horizon` makes vLLM return reasoning in `reasoning_content`,
  separate from the answer.
- `--enable-prefix-caching` reuses the KV cache for the shared persona and thread
  prefix. It's on by default in recent vLLM; passing it is harmless.
- `--max-model-len 65536` caps context well below the 512K maximum, which keeps KV-cache
  memory sane. The bot's prompts stay under ~60K tokens with the default budgets.
- Add `--api-key <secret>` and set `LLM_API_KEY` if the server is reachable from the
  internet.
- `--trust-remote-code` runs Python code from the model repo. Review it before
  deploying.

SGLang (≥ 0.5.20) also works: `--tp 2 --ep 2 --reasoning-parser k2_horizon`.

#### What self-hosting costs

Only relevant if you self-host. GPU time replaces the free hosted tier:

- **Always-on rented GPU** (RunPod, Lambda, Modal and similar): roughly $1–3 per GPU-hour
  for an 80 GB card, so about **$700–2,200/month for one GPU**, double that for BF16 on
  two. Check current prices; they move.
- **Scale-to-zero serverless GPU** (e.g. Modal, RunPod Serverless): you pay only while
  requests run, which fits a club bot that is idle most of the day, often tens of dollars
  a month at club volume. The catch is **cold starts**: loading ~36 GB of weights can
  take a minute or more, so the first question after a quiet spell is slow. The ⏳
  reaction covers it; consider a longer idle timeout during busy hours.
- **A Mac in the club room** running the MLX build costs nothing extra but is a single
  point of failure and slower.

Watch spend in your GPU provider's dashboard; per-token prices don't map onto GPU billing.

## Adding Noah's material

Put `.md`, `.txt` or `.pdf` files in `knowledge/raw/` (gitignored). Tag them with a
front-matter block (or a `<file>.meta` sidecar for PDFs):

```
---
source: Feedback on a pitch, Slack 2026-03
sector: fintech
feedback_type: deck_review
stage: seed
date: 2026-03-14
---
```

Preview the chunks, then ingest (needs `DATABASE_URL` and `EMBEDDINGS_PROVIDER=voyage`):

```bash
.venv/bin/python -m knowledge.ingest --dry-run
```

```bash
.venv/bin/python -m knowledge.ingest
```

Re-ingesting a file replaces its old chunks.

## Evals

`evals/cases.jsonl` holds the test cases: input, optional attachment text, and what
Noah actually said. Build prompts without calling the API:

```bash
.venv/bin/python -m evals.run_evals --dry-run
```

A real run sends one request per case to the model API (it counts against the daily
token cap) and writes a blind A/B rating sheet for Noah plus a private key:

```bash
.venv/bin/python -m evals.run_evals
```

After Noah fills in the ratings:

```bash
.venv/bin/python -m evals.run_evals --score evals/out/<run>
```

## What still needs real material

| Piece | Now | Needs |
|---|---|---|
| `persona/system_prompt.md` | Ground rules are real; **Voice** and **Investment framework** are `TODO(persona)` | Written with Noah from his real feedback (BUILD_PLAN Phase 1). The bot logs a warning at startup while placeholders remain. |
| `persona/templates/*.md` | Placeholder structures | Noah confirms how he actually structures each kind of feedback |
| `knowledge/raw/` | Empty | His past feedback, threads, transcripts, interview recordings, tagged |
| `evals/cases.jsonl` | 4 obviously fake cases | ~30 real past cases with what Noah said |
| Embeddings | `fake` provider by default | A Voyage API key (`EMBEDDINGS_PROVIDER=voyage`) |

## Other open gaps

- **Not tested against the live IFM API.** Request shape, retries, daily-cap handling
  and reasoning replay are covered by mocked tests only. Things to check on the first
  real call: which `reasoning_effort` placement the API honours (the docs show both),
  that the daily-cap 429 is recognised (the bot treats `remaining-tokens-daily: 0`, an
  error code containing "daily", or a very long `Retry-After` as the daily cap), and the
  actual size of reasoning traces at each effort level.
- **Tokenizer loading wasn't verified.** The repo's tokenizer config names a standard
  `PreTrainedTokenizerFast`, so it should load without `trust_remote_code`; set
  `LLM_TOKENIZER_TRUST_REMOTE_CODE=true` if it doesn't. If it can't load, the bot logs
  a warning and falls back to ~4 characters per token. Arabic text tokenizes very
  differently, so the real tokenizer matters for Arabic threads.
- **Cached-token counts** (`cached` in the logs) come from
  `usage.prompt_tokens_details.cached_tokens`. IFM returns them; a self-hosted vLLM only
  does when started with `--enable-prompt-tokens-details`.
- **"Noah wouldn't say this"** stores the rating but doesn't yet ask for a comment
  (a Slack modal would), and there's no weekly digest job yet (BUILD_PLAN Phase 6).
- **Image-only PDF slides** have no extractable text; the bot says so per page. OCR or
  a vision-capable model would fix it.
- **The Voyage request** follows Voyage's documented REST shape but hasn't been run
  against the live API here. Run `knowledge.ingest` on one file first.
- **Not tested against live Slack or Postgres.** The suite mocks both. The first live
  run is the real integration test.
