# Noah Bot — Build Plan

A Slack bot that gives feedback in the voice and judgment of Noah, president of The Silo Fund. You can call it in any channel with an @mention, and it has its own dedicated `#noah-bot` channel.

---

## 0. Ground rules (before any code)

- [ ] **Get Noah's explicit consent.** He co-owns the persona and approves the voice.
- [ ] **Label it as AI everywhere.** The bot's Slack profile and a footer note say something like *"AI approximation of Noah, not Noah himself."*
- [ ] **No commitments.** The bot never speaks for the fund: no deal approvals, no promises.
- [ ] **Privacy policy for members.** Members may paste confidential decks. Write down what's stored, for how long (30 days), and who can see it.
- [ ] **Decide what happens when Noah steps down:** retire the bot or rebuild it for the next president.

---

## 1. Architecture overview

```
Slack (Events API)
   │  app_mention / message events
   ▼
Bot server (Python + Slack Bolt)
   │
   ├─► Router ............ decides whether to respond (see §3)
   ├─► Thread loader ..... fetches the thread from Slack (conversations.replies)
   ├─► Cleaner ........... removes Slack noise (joins, emoji-only, other bots, markup)
   ├─► Attachment parser . extracts PDF/deck text → stored by thread
   ├─► Retriever ......... searches Noah's material for relevant examples (re-run every turn)
   ├─► Context builder ... assembles the layered prompt within size limits (see §4)
   ├─► LLM API ........... Jais-3-MoVA-36B-A4B via IFM's hosted OpenAI-compatible API (persona prefix cached; reasoning traces replayed)
   └─► Responder ......... posts the answer in the thread, adds a feedback button
   │
   ▼
Postgres (+ pgvector)
   ├─ knowledge_chunks   (Noah's material + embeddings + tags)
   ├─ thread_state       (rolling summary, condensed attachment text, expires after 30 days)
   └─ feedback           (👍/👎/"Noah wouldn't say this", thread link)
```

### Recommended stack

| Piece | Choice | Why |
|---|---|---|
| Language / framework | Python + `slack_bolt` | Official Slack SDK; simple event handling |
| LLM | Jais-3-MoVA-36B-A4B through IFM's hosted API (`https://api.ifm.ai/v1`), called with the `openai` SDK behind a small provider interface. Self-hosting (vLLM/SGLang/MLX/Ollama) is an optional alternative | Arabic + English reasoning model, 512K context; free hosted tier; open weights if we ever need to self-host |
| Database | Postgres + pgvector (Supabase or Neon free tier) | One store for vectors, thread state and feedback |
| Embeddings | Voyage AI (or any hosted embedding API) | The chat model doesn't provide embeddings |
| PDF parsing | `pypdf` / `pymupdf` | Decks and memos |
| Hosting | Railway / Fly.io / Render for the bot; the model is hosted by IFM | Cheap, always-on, HTTPS for Slack events. A GPU host is only needed if we self-host (see §7) |
| Dev mode | Slack Socket Mode | No public URL needed while building locally |

---

## 2. Phases

### Phase 1: Persona and material (Week 1, mostly no code)

**Goal:** capture how Noah thinks and talks.

- [ ] Collect material:
  - Written feedback on pitches, memos and decks
  - Slack/email threads where he analyzes deals
  - Transcripts of pitch reviews and meetings
  - Any memos, posts or talks
- [ ] **Interview session:** run 15–20 sample pitches past Noah and record and transcribe his reactions.
- [ ] Write the **persona spec** (`persona/system_prompt.md`) with Noah:
  - **Voice:** tone, bluntness, sentence length, signature phrases, how he opens and closes, words he'd never use
  - **Framework:** what he checks first, red flags, sector opinions, how he weighs things against each other, his standard follow-up questions
  - **Uncertainty behavior:** "Noah hasn't weighed in on this, but based on his framework…"
  - **Guardrails:** no fund commitments, no made-up market data
- [ ] Write **response templates** for the main tasks:
  - Pitch deck review → top concern → questions → verdict
  - Investment memo critique
  - "What would Noah think of X?"
  - General advice
- [ ] Try the persona quickly in a Claude Project before building anything.

**Exit criteria:** Noah reads 10 sample outputs and says "yeah, that's roughly me."

### Phase 2: Evaluation set (Week 1–2)

- [ ] Build `evals/cases.jsonl`: about 30 real past cases (the input plus what Noah actually said).
- [ ] Write a script that runs the bot on every case and produces a blind comparison sheet.
- [ ] Noah rates each output 1–5 on **sounds like me** and **would I say this**.
- [ ] Iterate on the persona spec until the average is at least 4.
- [ ] Re-run the evals after every persona or retrieval change. This is your regression test.

### Phase 3: Knowledge base and retrieval (Week 2–3)

- [ ] Ingestion script: split material into chunks (~300–500 tokens) → tag (`sector`, `feedback_type`, `stage`, `date`) → embed → store in `knowledge_chunks`.
- [ ] Retriever: top-k (≈5–8) by similarity to *current question + one-line thread topic*, optional tag filters, total limit ~3–6k tokens.
- [ ] Format retrieved chunks as *"Examples of how Noah has responded before"*, not as facts.
- [ ] Re-run the evals with retrieval on and confirm the scores improve.

### Phase 4: Slack bot core (Week 3)

- [ ] Create the Slack app and set it up:
  - Bot scopes: `app_mentions:read`, `chat:write`, `channels:history`, `groups:history`, `im:history`, `files:read`, `reactions:write`, `users:read`
  - Events: `app_mention`, `message.channels`, `message.groups`, `message.im`
  - Interactivity on (for feedback buttons)
- [ ] Bolt app with Socket Mode for local development.
- [ ] Implement the **router** (§3), **thread loader**, **cleaner** and **responder** (always reply in a thread).
- [ ] Show a "thinking…" reaction (⏳) while working; remove it when the reply posts.
- [ ] Handle Slack retries with a dedupe on `event_id`, so the bot never answers twice.

### Phase 5: Context management (Week 3–4)

Implement the layered context builder in §4:
- [ ] Persona prefix with a prompt-cache breakpoint
- [ ] Per-turn retrieval, never added to history
- [ ] Attachment handling: full text on the first turn, condensed version later
- [ ] History: last ~6 turns word-for-word, older turns rolled into a summary above ~15–20k tokens
- [ ] Context from before the mention for top-level mentions outside `#noah-bot`
- [ ] Soft cap: after ~15 turns, suggest starting a new thread
- [ ] Log token counts for each layer on every request (to watch for bloat)

### Phase 6: Feedback, safety and limits (Week 4)

- [ ] Feedback buttons under each answer: 👍 / 👎 / "Noah wouldn't say this" → `feedback` table
- [ ] Weekly digest of flagged answers for Noah to review → persona spec updates
- [ ] Per-user rate limit (e.g. 30 requests/day) and a monthly spending alert
- [ ] Nightly job that deletes `thread_state` rows older than 30 days
- [ ] Restrict to the club's Slack workspace; ignore events from other workspaces

### Phase 7: Deploy and launch (Week 4–5)

- [ ] Deploy to Railway/Fly/Render; switch from Socket Mode to HTTP events (or keep Socket Mode, which is fine at this scale)
- [ ] Secrets in environment variables: `SLACK_BOT_TOKEN`, `SLACK_SIGNING_SECRET`, `LLM_API_KEY` (plus `LLM_BASE_URL`/`LLM_MODEL` if not using the defaults), `DATABASE_URL`, `EMBEDDINGS_API_KEY`
- [ ] Create `#noah-bot`, pin a "how to use" message (what it's good at, the AI disclaimer, the privacy note)
- [ ] Soft launch with board members for a week → full club launch

### Ongoing

- Add new Noah material each month and re-run the evals
- Review flagged feedback and adjust the persona
- Optional later: opt-in per-user memory ("remember my startup"), kept as a short note per user rather than loading past threads

---

## 3. Routing rules

| Where | Starts a conversation | Continues it |
|---|---|---|
| `#noah-bot` | Any top-level message | Any reply in that thread (no @mention needed) |
| Any other channel | `@Noah Bot` mention → always replies in a thread | Thread replies that **@mention** the bot |
| DMs | Any message | Thread replies |

- The bot must be invited to private channels to work there.
- Ignore messages from bots, including itself, and message edits/deletes.
- The unit of conversation is the **Slack thread** (`thread_ts`). The bot never reads the whole channel history.

---

## 4. Context management

### Layered prompt, each layer with its own limit

```
┌─────────────────────────────────────────────┐
│ 1. Persona spec (voice + framework)         │  fixed, ~3–5k tokens, CACHED
├─────────────────────────────────────────────┤
│ 2. Retrieved Noah examples                  │  ~3–6k, re-fetched EVERY turn,
│                                             │  never piled up in history
├─────────────────────────────────────────────┤
│ 3. Attachment (deck/memo)                   │  full text on turn 1;
│                                             │  condensed version on later turns
├─────────────────────────────────────────────┤
│ 4. Thread history                           │  last ~6 turns word-for-word;
│                                             │  older turns → rolling summary
├─────────────────────────────────────────────┤
│ 5. Current question                         │
└─────────────────────────────────────────────┘
```

### Rules

1. **Slack is the source of truth.** On every turn, fetch the thread again with `conversations.replies`. Store only derived data in `thread_state`.
2. **Retrieved examples are temporary.** Re-run retrieval every turn; they never become part of the history.
3. **Compact the history.** When history goes over ~15–20k tokens, summarize everything except the last ~6 turns into `thread_state.summary` and update the summary as the thread grows.
4. **Process attachments once.** Extract the text on first sight and also save a condensed version (~1–2k tokens) to `thread_state`. Later turns use the condensed version unless the question clearly needs the full text (e.g. "look at slide 7").
5. **Clean the history.** Remove join messages, emoji-only replies, other bots and Slack markup (`<@U123>` → `@name`).
6. **Context before a mention.** For a top-level mention outside `#noah-bot`, include the last 5 messages or the last 15 minutes of the channel, whichever is smaller, labeled as *background* rather than conversation.
7. **Soft cap.** After ~15 turns, the bot suggests starting a fresh thread.
8. **No memory across threads** by default.

### Expected sizes

| Situation | Approx. input tokens |
|---|---|
| Quick question, first message | ~8–10k (mostly cached persona + examples) |
| Deck review, first message | ~20–30k |
| 5th follow-up on a deck | ~15–20k |

---

## 5. Data model (draft)

```
knowledge_chunks
  id, source (doc name/link), content, embedding vector,
  sector, feedback_type, stage, date, created_at

thread_state
  thread_key (team_id:channel_id:thread_ts) PK,
  summary text, summarized_through_ts,
  attachment_full text, attachment_condensed text,
  topic text (one line, used for retrieval),
  updated_at, expires_at (now + 30d)

feedback
  id, thread_key, message_ts, user_id, rating (up/down/not_noah),
  comment, created_at

processed_events
  event_id PK, created_at   -- Slack retry dedupe, short expiry
```

---

## 6. Proposed repo layout

```
noahbot/
├─ BUILD_PLAN.md
├─ persona/
│  ├─ system_prompt.md        # voice + framework (written with Noah)
│  └─ templates/              # deck_review.md, memo_critique.md, ...
├─ knowledge/
│  ├─ raw/                    # source material (gitignored if sensitive)
│  └─ ingest.py
├─ evals/
│  ├─ cases.jsonl
│  └─ run_evals.py
├─ bot/
│  ├─ app.py                  # Bolt entrypoint
│  ├─ router.py
│  ├─ thread_loader.py
│  ├─ cleaner.py
│  ├─ attachments.py
│  ├─ retriever.py
│  ├─ context_builder.py
│  ├─ llm.py
│  └─ feedback.py
├─ db/
│  └─ schema.sql
├─ jobs/
│  └─ expire_threads.py
├─ .env.example
└─ requirements.txt
```

---

## 7. Costs and risks

**Cost:** model usage goes through IFM's hosted API, which is **free up to 10M tokens per day per API key** (resetting 00:00 UTC). API usage is priced per the provider; on this tier the limit that matters is the daily token cap, not money. At club scale that's a lot of headroom, but deck reviews at high reasoning effort and long threads (which replay reasoning traces) use the most. The bot logs remaining daily tokens, warns at 80% of the cap, and posts an "out of juice for today" message if the cap is hit. Per-member daily question limits keep one person from using up the shared allowance. Bot hosting and the database stay on free or cheap tiers.

Self-hosting costs only apply if we choose to self-host. In that case a GPU replaces the API: roughly tens of dollars a month on scale-to-zero serverless GPUs (with cold starts), or about $700–2,200/month for an always-on 80 GB GPU. Details are in the README.

| Risk | Mitigation |
|---|---|
| Bot says something Noah wouldn't | Eval set, feedback button, weekly review, uncertainty phrasing |
| Members treat output as Noah's real opinion | AI label on profile and messages, no-commitments rule |
| Confidential decks leaked or kept too long | 30-day expiry, minimal storage, documented policy |
| Context bloat and cost creep | Layer limits, per-layer token logging, soft cap on thread length |
| Hitting the daily token cap | Per-member daily limits, low reasoning effort by default, 80% warning in logs, friendly "out of juice" message; resets at 00:00 UTC |
| Noah's views change | Monthly material refresh, persona spec under version control |

---

## 8. Open decisions

- [ ] Allow DMs, or channels only?
- [ ] Default reasoning effort (`low` / `high`): currently `low` for everyday questions and `high` for deck and memo reviews
- [ ] Who besides the builder can see feedback and logs?
- [ ] Bot name and avatar (Noah's photo only with his OK)
