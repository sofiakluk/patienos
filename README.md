# PatienOS: virtual patient simulator (MVP backend)

A doctor practices history taking by **talking** to a virtual patient. The
patient comes with a complaint from a JSON *patient case* and answers the way a
selected *personality* (for example chatty or shy) would talk. Some facts are
*hidden*: the patient knows them but says them only when the doctor asks the
right question.

```
mic ─▶ Deepgram STT ─▶ user turn ─▶ LLM (Claude Sonnet 5.5) ─▶ Cartesia TTS ─▶ speaker
        (streaming)     (Silero VAD)   (token streaming)       (WebSocket, per sentence)
                         ▲                                                        │
                         └──────────── LLMContext (dialogue history) ◀────────────┘
                    every stage ─▶ OpenTelemetry spans ─▶ Langfuse
```

## Quick start

```bash
uv sync
cp .env.example .env          # add ANTHROPIC_API_KEY, DEEPGRAM_API_KEY, CARTESIA_API_KEY
(cd frontend && npm install && npm run build)   # once, and after frontend changes
uv run patienos               # web app at http://localhost:7860/app/ (prebuilt test client at /client)
uv run patienos-chat --personality shy   # text-only chat, needs only ANTHROPIC_API_KEY
uv run pytest
```

**No API key yet?** Set `LLM_PROVIDER=claude-cli` to run the patient on the
locally logged-in `claude` CLI (Claude Code with a claude.ai Pro/Max plan). It
is a dev stopgap: each turn starts a headless `claude -p` process (~0.2–2 s
extra), usage counts against the plan's limits, and `ANTHROPIC_API_KEY` is
hidden from the CLI so it always uses the plan login. It plugs into the same
Pipecat Anthropic service (`src/patienos/claude_cli.py`), so streaming and
tracing work unchanged. Switch back with `LLM_PROVIDER=anthropic` once the key
is in `.env`.

The doctor speaks first, as in a real consultation ("Hello, I'm Dr. ..., what
brings you in today?").

**Picking a case and personality.** The prebuilt client uses `DEFAULT_CASE` and
`DEFAULT_PERSONALITY` from `.env`. A custom client passes them per session:

```http
POST /start
{"transport": "webrtc", "body": {"case_id": "acs_chest_pain_template", "personality_id": "shy", "user_id": "doctor-42"}}
```

## API for a custom frontend

`uv run patienos` serves these next to the voice endpoints, on the same port
(CORS is open for local development). Full reference with examples, the WebRTC
handshake and realtime messages: [`docs/api.md`](docs/api.md); live schema at
`http://localhost:7860/docs`.

| Method and path | Purpose |
|---|---|
| `GET /api/cases` | Cases to pick from, with a preview: patient, chief complaint, opening line, setting, `fact_count` (never the hidden or instructor data) |
| `GET /api/personalities` | `personality_id`, `name`, `description` |
| `GET /api/persona` | Persona axes (language proficiency, recall) with their levels and defaults |
| `POST /api/conversations` | New conversation: `{case_id?, personality_id?, persona?, user_id?}` → `201` with its `id` |
| `GET /api/conversations?user_id=` | Previous conversations, newest first, with `message_count` (no messages) |
| `GET /api/conversations/{id}` | One conversation with its transcript |
| `POST /start` | Voice: `{"transport": "webrtc", "body": {"conversation_id": "<id>"}}`. Starts or **resumes** it |

Conversations live in SQLite (`var/conversations.db`, set by `CONVERSATIONS_DB`).
The transcript is saved after every patient reply and when the call ends.
Resuming loads the same case, personality and transcript, then waits for the
doctor to speak. A `/start` without `conversation_id` (the prebuilt client)
creates a new conversation from `case_id` / `personality_id` or the defaults.
In Langfuse, the session id is the conversation id, so every connection to one
conversation is grouped together.

## Web app

`frontend/` is the trainee's web app (Vite, React, TypeScript), built on the
"Clinical Light" design: a case picker and the live consultation.

* **Case picker:** the cases with a preview (patient, opening line, number of
  facts), a personality, and voice or keyboard.
* **Live consultation:** the conversation (spoken or typed), a mic toggle, and a
  **fact map** that lists only the facts the patient has revealed so far, grouped
  by category, with no counts, so it gives no hint of what is left to find. Facts
  come from the fact judge (see [`docs/api.md`](docs/api.md#fact-map)); unrevealed
  facts never reach the browser.

### Opening the app

1. Build the frontend once (and again after changing it). Needs Node.js 20.19+ or 22.12+:

   ```bash
   cd frontend
   npm install
   npm run build
   cd ..
   ```

2. Put `ANTHROPIC_API_KEY` (or `LLM_PROVIDER=claude-cli`), `DEEPGRAM_API_KEY` and
   `CARTESIA_API_KEY` in `.env`. The server refuses to start without the speech keys.
3. Start the backend: `uv run patienos`.
4. Open **http://localhost:7860/app/** in Chrome, Edge or Firefox. The trailing
   `/app/` matters: `http://localhost:7860/` opens Pipecat's test client instead.
5. Pick a case, click **Start consultation** and allow microphone access when the
   browser asks. You speak first. With **Keyboard** chosen, type instead.

If the page says "Couldn't load the cases", the backend isn't running. If it says
"Web app not built" in the server log, repeat step 1.

**Hot reload while working on the frontend:** keep `uv run patienos` running, then
`cd frontend && npm run dev` and open `http://localhost:5173/app/`. Vite forwards
`/api`, `/start` and `/sessions` to port 7860.

## Persona axes: language proficiency and recall

Besides the personality, a conversation picks one level on each **persona axis**.
The levels follow PatientSim (Kyung et al., NeurIPS 2025), and every combination
works with every case and personality.

| Axis | Levels (default in bold) | What changes |
|---|---|---|
| Language proficiency | basic (CEFR A), intermediate (CEFR B), **advanced (CEFR C)** | Vocabulary, sentence length, grammar, asking the doctor to repeat or explain. Separate from the case's `health_literacy`: a fluent speaker can still not know medical terms. |
| Medical history recall | low, **high** | With low recall, facts the case marks `"recall": "detail"` are remembered only in their vague version. |

How it works:

- Each axis is a JSON file in `data/persona/` (the level rules the LLM gets and example
  lines). Adding a level or an axis is a data change.
- The chosen levels go into the system prompt as a `<persona>` section, so they are
  part of `prompt_id`. Precedence: `<disclosure_rules>` win over the persona, and the
  persona wins over the personality's style.
- **Recall is set per fact.** A case author marks the facts a poor memory affects
  with `"recall": "detail"` and writes a `"vague"` version: all the patient can say
  without help. With low recall the patient gives that version and can still recall
  the full fact if the doctor helps: a specific follow-up, a medication list or
  packaging, or a relative who'd know. Forgetting never means contradicting the case.
- The fact map's judge counts a detail fact only once its specifics are said.
- Choose the levels in the web app's case picker, with `persona` in
  `POST /api/conversations`, or in the terminal chat:
  `uv run patienos-chat --persona language=basic --persona recall=low`.

## Project layout

`data/` holds patient cases and personalities (JSON), `src/patienos/` the code,
and `src/patienos/prompts/` all prompt text (Jinja). Every source file, with its
purpose, guarantees (and the test that enforces each one) and limitations, is
described in [`docs/source-files.md`](docs/source-files.md).

## How hidden facts reach the LLM

**Approach used: one structured system prompt with explicit disclosure rules.**
Every patient-visible fact goes into the prompt, in labeled sections:

| Section | Patient behaviour |
|---|---|
| `<presenting_complaint>` | Talks about it freely. Includes the opening statement. |
| `<hidden_facts>` | Each `<fact>` has `content`, `reveal_when` and `sensitivity`. Never volunteered. Said only when a question matches `reveal_when`, and only that fact. |
| `<pertinent_negatives>` | Things that are NOT true. Denied if asked. |
| `<knowledge_limits>` | What the patient doesn't know (lab values, medical terms). |
| `<disclosure_rules>` | Fixed rules: no volunteering, "anything else?" is not enough, consistency, no invented findings, no diagnosis, stay in character. |
| `<personality>` | HOW to talk. A precedence rule says it never changes WHAT is true or WHEN a fact is revealed. |
| `<voice_output_rules>` | Spoken style: no markdown or `*sighs*`, short turns, natural numbers. |

Why this approach for the MVP:

* **Latency.** Nothing extra runs per turn. A tool call such as `recall_fact(topic)` or a separate classifier would add a model round trip before the patient could start speaking.
* **Consistency.** The model sees every fact from turn one, so it doesn't contradict a fact it hasn't "unlocked" yet. Rule 7 makes uncovered questions get bland answers ("not that I've noticed"), not new pathology. The dialogue history then keeps those answers fixed.
* **Granular triggers.** `reveal_when` is written per fact, so authors control difficulty. For example, `sildenafil_last_night` needs a specific question; a general "any medicines?" is not enough.
* **Leak-proof ground truth.** `instructor_only` (diagnosis, vitals, exam, objectives) and each fact's `importance` are **never rendered**. A test checks this.
* **Cacheable.** The prompt is deterministic per (case, personality), so it is prompt-cached. A 12-character hash (`prompt_id`) is attached to traces, so you can compare prompt versions in Langfuse.

Trade-off: the model *could* still volunteer a hidden fact, because it can see it.
The alternatives below shrink that risk at a latency cost.

## LLM settings (Claude Sonnet 5.5)

`llm.py` returns a stock Pipecat `AnthropicLLMService`. That keeps token
streaming, interruption handling, TTFB metrics and LLM spans. Settings chosen
for voice-to-voice latency:

* `thinking: between_tools`: Sonnet 5.5's way to skip up-front thinking.
* `effort: low`: short, fast turns.
* Prompt caching on the static system prompt.
* No `temperature` or `top_p`: current Claude models reject non-default values. Consistency comes from the prompt.

To add a provider, register a factory in `llm.py` (an OpenAI example is in the
docstring). The pipeline, prompt and tracing code don't change.

## Tracing (Langfuse)

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST`. Pipecat's
OpenTelemetry spans are exported over OTLP/HTTP to `{host}/api/public/otel/v1/traces`:

* `conversation` (root) → `turn` → `stt` / `llm` / `tts`, with model, input, output, token usage, TTFB and per-turn user-to-bot latency.
* The root span carries `langfuse.session.id`, `langfuse.user.id`, and tags and metadata for `case_id`, `personality_id` and `prompt_id`.

> ⚠️ The `llm` span input contains the system prompt, including hidden facts.
> That's fine for developers. Don't give trainees access to the Langfuse project.

One consultation is one trace, which Langfuse draws as a graph (trace view →
Graph): `conversation` (agent) → `turn` (chain, one per doctor message, spoken
or typed) → `stt` / `llm` / `tts` (generations). The text chat
(`patienos-chat`) produces the same shape. FastAPI's own per-request HTTP spans
are dropped so they don't show up as extra traces.

Set `TRACING_CONSOLE=true` to print spans locally without Langfuse.

**Local Langfuse (Docker).** A self-hosted stack lives in `~/code_stuff/langfuse`
(`docker-compose.yml` + `.env` with generated secrets):

```bash
cd ~/code_stuff/langfuse
docker compose -p langfuse up -d      # on WSL without Docker Desktop integration: docker.exe compose ...
# UI: http://localhost:3000   (stop: docker compose -p langfuse down; data stays in volumes)
```

Then set `LANGFUSE_HOST=http://localhost:3000` and the project's keys in `.env`.
Langfuse v4 is ingest-only over the legacy API, so read traces in the UI or via
`/api/public/v2/observations`.

## Authoring a case

Copy `data/cases/acs_chest_pain_template.json`. Write `reveal_when` as the
question topics that should unlock each fact. Mark embarrassing facts
`"sensitivity": "sensitive"`; the shy personality hedges on those the first
time. Mark facts a forgetful patient wouldn't remember exactly (medicine names
and doses, what an allergy was to, which relative had what) `"recall": "detail"`
and add a `"vague"` version, for example `"He is allergic to some antibiotic, he
can't remember which."` Keep the diagnosis and exam findings in
`instructor_only`. Validate with `uv run pytest`.

## Not verified yet / known gaps

* **No live end-to-end run yet.** No API keys were available while building. Tests cover the schemas, the prompt and the exact Claude request, using a fake client in the real Pipecat service. The server starts and serves the client UI. The first real voice session is still to do.
* **On the first live run, check:** `cache_read_input_tokens > 0` from the second turn on (in the `llm` span); voice-to-voice latency in the `turn` spans; that the default Cartesia voice suits a 58-year-old man (otherwise set `voice.cartesia_voice_id` in the case).
* **Refusal fallback.** Sonnet 5.5 can stop with `stop_reason: "refusal"`; Pipecat logs it and the patient says nothing that turn. Anthropic's server-side `fallbacks` parameter can't be passed through Pipecat 1.17, which overwrites the `betas` list. Clinical role-play is unlikely to trigger a refusal.
* Pipecat 1.17 pins the `anthropic` SDK below 2.x.

## Ways to improve

**Hidden-fact fidelity**
1. **Disclosure tracker (high value, no latency cost).** After each turn, run a cheap parallel classifier (for example Claude Haiku 5.5 with structured output) that labels which hidden facts the patient revealed and which question unlocked them. Write the labels to Langfuse as scores. This gives you a debrief ("you missed the sildenafil question") and catches leaks.
2. **Gated facts.** Keep hidden facts out of the prompt. Before each turn, a fast classifier matches the doctor's question to `reveal_when` and injects only the unlocked facts (as a mid-conversation system message, so the cache prefix survives). Leaks become impossible, at roughly 100–300 ms per turn. A cheaper hybrid runs the classifier on the interim STT transcript, before the turn ends.
3. **Consistency eval harness.** Script doctor transcripts (good, sloppy, adversarial, "anything else?" probing) for each case × personality. Grade with an LLM judge on: leaks, missed reveals, contradictions, invented facts, broken character. Run it on every prompt or model change.
4. **Fact memory for improvised details.** Record the uncovered details the patient makes up ("my dog's name is Rex") as session facts, so long sessions stay consistent.

**Latency and voice**
5. Deepgram Flux or a smart-turn model for semantic end-of-turn detection: fewer cut-ins on hesitant doctors and less waiting after they finish.
6. Measure voice-to-voice latency at p50/p95 from the `turn` spans. Tune `LLM_EFFORT`, the TTS aggregation and the VAD stop time against it.
7. A voice per case (`voice.cartesia_voice_id`) and personality-driven prosody and emotion. Add filler sounds ("hmm") for shy patients.
8. Use the server-side refusal `fallbacks` once Pipecat lets custom `betas` through.

**Product**
9. Physical exam and investigations: the doctor says "I'll check your blood pressure", and a tool returns `instructor_only.vitals` to a separate examiner voice or the UI, never to the patient.
10. End-of-session feedback: score the transcript against `learning_objectives` and the critical facts from the disclosure tracker.
11. Case management: a case library API, versioning, and Langfuse prompt management for the rule text. Validate every case with a JSON Schema published from `models.py`.
12. Multilingual cases (`language` already flows to STT and the prompt), plus more personalities (anxious, angry, poor historian, interpreter needed).
13. Store transcripts with consent, and keep PII out of traces.
