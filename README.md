# PatienOS: virtual patient simulator

A doctor practices history taking by **talking** to a virtual patient. The
patient comes with a complaint from a JSON *patient case* and answers the way a
selected *personality* (for example chatty or shy) would talk. Some facts are
*hidden*: the patient knows them but says them only when the doctor asks the
right question. The patient has feelings that react to how the doctor talks,
and after the call the student gets an OSCE-style debrief.

The repo holds the backend (voice pipeline, API, debrief, evaluation) and the
trainee's web app (`frontend/`).

```
mic ─▶ Deepgram STT ─▶ user turn ─▶ LLM (Claude, configurable) ─▶ Cartesia TTS ─▶ speaker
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
{"transport": "webrtc", "body": {"case_id": "sarah_celiac_unclear", "personality_id": "shy", "user_id": "doctor-42"}}
```

## Cases and personalities

A **case** (`data/cases/*.json`) says WHAT is true; a **personality**
(`data/personalities/*.json`) says HOW the patient talks. They are independent,
so the same disease can feel very different.

| Case | Patient | Suggested personality | What it trains |
|---|---|---|---|
| `sarah_celiac_unclear` | Sarah Kowalski, 34 | `distrustful` | Undiagnosed coeliac disease after years of "it's IBS / stress" |
| `margaret_heart_failure_hoh` | Margaret Hill, 82, hard of hearing | `overly_positive` | Decompensated heart failure in a patient who downplays everything |
| `walter_pancreatic_bad_news` | Walter Brandt, 67 | `overly_positive` | Breaking bad news: pancreatic cancer on CT |

Personalities: `chatty`, `shy`, `overly_positive`, `distrustful`. Join them with
`+` to blend them (`shy+distrustful`), anywhere a personality id is accepted:
`--personality`, the `/start` body, `DEFAULT_PERSONALITY`, a case's
`suggested_personality`. Without a choice, the case's suggested personality is used.

```bash
uv run patienos-chat --case walter_pancreatic_bad_news --personality shy+distrustful
```

Each case can set its own Cartesia voice, speed and expressiveness (`voice`),
so older patients speak slower.

## API for a custom frontend

`uv run patienos` serves these next to the voice endpoints, on the same port
(CORS is open for local development). Full reference with examples, the WebRTC
handshake and realtime messages: [`docs/api.md`](docs/api.md); live schema at
`http://localhost:7860/docs`.

| Method and path | Purpose |
|---|---|
| `GET /api/cases` | Cases to pick from, with a preview: patient, chief complaint, opening line, setting, `fact_count` (never the hidden or instructor data) |
| `GET /api/personalities` | `personality_id`, `name`, `description` |
| `POST /api/conversations` | New conversation: `{case_id?, personality_id?, user_id?}` → `201` with its `id` |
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
"Clinical Light" design: a case picker, the live consultation and the step
after it.

* **Case picker:** the cases with a preview (patient, opening line, number of
  facts), a personality, and voice or keyboard.
* **Live consultation:** the conversation (spoken or typed), a mic toggle, and a
  **fact map** that lists only the facts the patient has revealed so far, grouped
  by category, with no counts, so it gives no hint of what is left to find. Facts
  come from the fact judge (see [`docs/api.md`](docs/api.md#fact-map)); unrevealed
  facts never reach the browser.
* **Tests panel** (under the fact map): order vital signs, examination, bloods,
  imaging; results show only on screen (see [Ordering tests](#ordering-tests)).
* **After "End consultation":** the student types a suspected diagnosis and sees
  its grade at once, then opens the debrief (or skips straight to it). See
  [Post-call debrief](#post-call-debrief).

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

## Project layout

`data/` holds patient cases and personalities (JSON), `src/patienos/` the code,
and `src/patienos/prompts/` all prompt text (Jinja). Every source file, with its
purpose, guarantees (and the test that enforces each one) and limitations, is
described in [`docs/source-files.md`](docs/source-files.md). Post-call grading
lives in `src/patienos/debrief.py` (hidden facts uncovered, with quotes) and
`src/patienos/dashboard.py` (debrief report → self-contained HTML dashboard).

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
* **Granular triggers.** `reveal_when` is written per fact, so authors control difficulty. For example, Sarah's `diet_link` (bloating after bread) needs a specific question about food triggers; a general "what do you eat?" is not enough.
* **Leak-proof ground truth.** `instructor_only` (diagnosis, vitals, exam, objectives) and each fact's `importance` are **never rendered**. A test checks this.
* **Cacheable.** The prompt is deterministic per (case, personality), so it is prompt-cached. A 12-character hash (`prompt_id`) is attached to traces, so you can compare prompt versions in Langfuse.

Trade-off: the model *could* still volunteer a hidden fact, because it can see it.
The alternatives below shrink that risk at a latency cost. Guarded facts are
also gated in code by the feelings engine (next section).

## Feelings

Each patient has eight feelings from 0 to 100: trust, fear, anger, sadness,
shame, confusion, hope and energy (`src/patienos/feelings.py`). They decide
**what the patient is willing to say** and **how it sounds**.

1. **Appraisal.** After each doctor turn a fast LLM (`APPRAISAL_MODEL`,
   `src/patienos/appraisal.py`) labels what the doctor did: empathy, jargon,
   interrupting, rushing to bad news, an apology… Only the last doctor turn is
   scored.
2. **Update.** Each feeling has a lasting mood and a passing flash. Trust is lost
   faster than it is won, a big drop leaves a scar until the doctor repairs it,
   unaddressed fear turns into anger, a pause after bad news really calms the
   patient. Each case tunes this in its `feelings` block.
3. **Effect.** The LLM never sees a number. It gets a short state in words, which
   guarded facts are open (a `guarded_answer` is said until trust is high enough),
   how long to answer, and one-off moments. The Cartesia voice follows the
   feelings too: graded emotion (anxious → scared → panicked), speed and volume.

The debrief draws the feelings per turn as a chart. `FEELINGS=false` turns the
layer off (the old behaviour), and `patienos-eval --no-feelings` runs the A/B
baseline.

## Delivery feedback

How the doctor speaks matters as much as what they ask
(`src/patienos/delivery.py`). Per spoken doctor turn it measures:

* **loudness** against the first seconds of the doctor's speech (so mic gain
  doesn't matter),
* **pace** in words per minute and the longest pause, from Deepgram word times,
* **interruptions**: the doctor starts talking while the patient speaks,
* **tone** via Pipecat Voice Reader, when `pipecat-ai[expressivity]` is installed
  (`VOICE_TONE`; the model downloads from Hugging Face on first use).

Slips become feeling events (raising your voice costs trust), and the patient may
say it out loud ("could you slow down?"), at most once every three turns per kind.
Thresholds are at the top of `delivery.py`. The measurements also feed the voice
and conduct marks of the OSCE score.

## Ordering tests

During the consultation the doctor can order tests from the **Tests** panel (under
the fact map): vital signs, the examination, common bloods, ECG, chest X-ray, CT and MRCP (17 tests, an MVP set).
The list (`data/investigations.json`) is the same for every case. Results show only
on the doctor's screen; the patient just hears that a test was ordered.

A case gives its results in `instructor_only.investigations`:

```json
{ "id": "cxr", "key": true, "result": "Cardiomegaly ... pulmonary oedema.",
  "images": [{ "file": "margaret_heart_failure_hoh/cxr-....webp", "caption": "...", "source": "PMC..., CC BY" }] }
```

A test the case doesn't list comes back normal, so list every abnormal result. `key`
marks tests the student should order; the debrief lists every order with its turn and
the key tests that were missed. Images live in `data/media/` and are served at `/media`.

**Images from MultiCaRe.** `scripts/multicare_match.py` finds images in the
[MultiCaRe dataset](https://github.com/mauro-nievoff/MultiCaRe_Dataset) (de-identified
PubMed Central case reports) from patients of the same sex and similar age whose
report matches the diagnosis, then copies a chosen one into the case with its
citation and licence:

```bash
uv run --with pandas --with pyarrow --with remotezip python scripts/multicare_match.py \
    search margaret_heart_failure_hoh cxr --terms "heart failure" "pleural effusion"
uv run --with pandas --with pyarrow --with remotezip python scripts/multicare_match.py \
    attach margaret_heart_failure_hoh cxr <file from the search>
```

The tables (~300 MB) download once into `var/multicare/` (git-ignored); single images
are read out of the archives without downloading them. Only CC BY articles are
offered unless `--allow-nc`. The image comes from a different patient, so check that
its caption fits the case's result.

## Post-call debrief

When a call ends (the voice client hangs up, or `/quit` in `patienos-chat`),
`src/patienos/debrief.py` builds the report. The fact results are already there
from the call; the only LLM calls after hang-up are the OSCE examiner and the
diagnosis grade, both below.

1. **The facts come from the live fact checker** (`src/patienos/facts.py`),
   which judged every patient reply during the call (`FACTS_MODEL`, default
   `LLM_MODEL`) and saved, per fact, whether the doctor asked for it and the
   exchange that revealed it. The text chat runs the same check after each
   reply. Hidden facts it never found count as missed.
2. **Scoring in Python:** totals per importance (critical / relevant /
   background) come from the case file. The saved exchange is located in the
   transcript and shown as the doctor question and patient answer, with turn
   numbers.
3. `debriefs/<session_id>.json` and `.html` are written. The voice server
   serves them at `/debrief` (list) and `/debrief/<session_id>`. The text chat
   opens the HTML in the browser.

Set `DEBRIEF_ENABLED=false` to turn it off. With `FACTS_TRACKING=false` there
are no live checks, so every hidden fact shows as missed.

**OSCE score.** The dashboard marks the consultation out of 100 like a
history-taking OSCE station (`src/patienos/osce.py`), with a grade (Fail < 50,
Borderline, Pass ≥ 60, Good ≥ 70, Excellent ≥ 80), the examiner's global rating
and a mark sheet listing every criterion with its evidence:

| Section | Points | From |
|---|---|---|
| Introduction | 5 | examiner: introduces self, confirms identity, purpose and consent, open question |
| Presenting complaint | 25 | symptom facts found, weighted critical 3 / relevant 2 / background 1; told unprompted = half |
| Background history | 20 | past, drug, allergy, family and social history facts, weighted the same way |
| Patient's perspective (ICE) | 10 | examiner: explores ideas, concerns, expectations (4); ICE facts found (6) |
| Communication | 15 | examiner: empathy, questioning, listening, clarity and signposting (13); measured: pace, loudness, tone, safeguarding flags (2) |
| Closing | 5 | examiner: summarises, checks understanding, explains next steps |
| Diagnosis and tests | 15 | the suspected diagnosis grade (closeness / 10); the case's key tests ordered |
| Patient's rating | 5 | the simulated patient's trust at the end |

**The examiner runs while the student types the diagnosis.** At hang-up
`run_debrief` saves a `pending` report with everything measured, then
`src/patienos/examiner.py` has Sonnet (`OSCE_MODEL`, default `LLM_MODEL`) mark the
transcript like an OSCE examiner: 0/1/2 per consultation-skills item with the
turns that show it, a global rating 1-5, and up to three strengths and three
things to improve. It also gets the voice measurements and safeguarding flags.
That took 7-13 s per consultation on the `claude` CLI, which the student spends
typing the suspected diagnosis, so the debrief usually opens complete. If they
skip it, the page opens at once anyway: everything measured is there, and the
score and the examiner's feedback show a loading circle until the marks arrive
(the page polls and swaps them in). Meanwhile the debrief also waits for the
fact check of the patient's last reply, so its facts aren't lost. If the
examiner fails or takes longer than `OSCE_TIMEOUT_S`, the skills items are
estimated from the appraiser's per-turn events instead; `OSCE_EXAM=false` turns
it off. The mark sheet itself is put together when the page is rendered (about
a millisecond).

**Suspected diagnosis.** After "End consultation" the web app asks the student
for their suspected diagnosis. `src/patienos/diagnosis.py` grades it with one
LLM call (`DIAGNOSIS_MODEL`, default `LLM_MODEL`) against the case's
`instructor_only.diagnosis` and differentials: a verdict (correct, partly
correct, a differential, incorrect), how close it was from 0 to 100, and one or
two sentences of feedback. The student sees the grade at once, and it is saved
with the conversation and shown on the debrief dashboard. One answer per
consultation: the grade shows the case diagnosis. The text chat doesn't ask for
one.

## Evaluation (`patienos-eval`)

One lucky run proves nothing, so a fixed suite of scripted doctors talks to every
patient and an LLM judge grades the result (`src/patienos/evaluate.py`).

```bash
uv run patienos-eval                                    # every case, every scenario
uv run patienos-eval --case sarah_celiac_unclear --scenario full_history --repeat 3
uv run patienos-eval --scenario broad_trap --personality shy
uv run patienos-eval --no-feelings                      # A/B baseline without the feelings layer
uv run patienos-eval --provider openai --model <id> --judge-model <id>   # needs OPENAI_API_KEY
```

Scenarios live in `evals/`: `generic.json` runs against every case,
`evals/<case_id>.json` holds the case-specific ones. Each doctor turn can list the
hidden facts it must `reveal`, the ones it must `not_reveal`, and a free-text
`expect`. **Every hidden fact needs a `reveal` turn** (a test enforces it), so add
eval turns whenever you add a case or a fact.

Metrics: disclosure recall (a hint counts for sensitive facts), leaks,
expectations met, judge scores 1-5 (naturalness, lay language, consistency,
personality), invented facts, feelings checks, and median turn latency. Results go
to `evals/results/<timestamp>/` (`results.json` + `report.md`). `--repeat` runs
each scenario several times to show the variance.

## LLM settings and providers

`LLM_PROVIDER` picks the provider; each one returns a stock Pipecat LLM service,
which keeps token streaming, interruption handling, TTFB metrics and LLM spans.

| Provider | Needs | Notes |
|---|---|---|
| `anthropic` | `ANTHROPIC_API_KEY` | Claude API. Use this for real voice latency. |
| `claude-cli` | a logged-in `claude` CLI | No key; ~0.2-2 s extra per turn, uses the plan's limits (see Quick start). |
| `openai` | `LLM_BASE_URL`, `LLM_API_KEY` | Any OpenAI-compatible API. `LLM_EFFORT` / `LLM_THINKING` are ignored. |

`LLM_MODEL` sets the model (`claude-sonnet-5-5` is the tested default). Claude
settings chosen for voice-to-voice latency:

* `thinking: between_tools` (`LLM_THINKING`): Sonnet 5.5's way to skip up-front thinking.
* `effort: low` (`LLM_EFFORT`): short, fast turns.
* Prompt caching on the static system prompt.
* No `temperature` or `top_p`: current Claude models reject non-default values. Consistency comes from the prompt.

To add a provider, register a factory in `llm.py` with `@register("<name>")`, like
`_openai`. The pipeline, prompt and tracing code don't change.

## Environment variables

`.env.example` lists them all with comments; copy it to `.env`. Besides the LLM
and speech keys, these switch features:

| Variable | Default | What |
|---|---|---|
| `FEELINGS` | `true` | Feelings engine; `false` = no feelings |
| `APPRAISAL_MODEL` | patient model | Fast model that labels each doctor turn |
| `VOICE_TONE` | `true` | Tone of voice via Pipecat Voice Reader (skipped if not installed) |
| `DIAGNOSIS_MODEL` | patient model | Grades the suspected diagnosis |
| `OSCE_EXAM` / `OSCE_MODEL` / `OSCE_EFFORT` / `OSCE_TIMEOUT_S` | `true` / patient model / `low` / `60` | The OSCE examiner |
| `DEBRIEF_ENABLED`, `FACTS_TRACKING` | `true` | Debrief and the live fact check |
| `SAFEGUARD_ENABLED` / `SAFEGUARD_MODEL` | `true` / `claude-haiku-5-5` | Safeguarding classifier |
| `DEFAULT_CASE`, `DEFAULT_PERSONALITY` | `sarah_celiac_unclear`, `chatty` | Used when the client sends none |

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

**Local Langfuse (Docker).** Run a self-hosted stack from Langfuse's
[`docker-compose.yml`](https://langfuse.com/self-hosting/docker-compose) in a
folder of its own (outside this repo, with its own `.env` of generated secrets):

```bash
docker compose -p langfuse up -d      # on WSL without Docker Desktop integration: docker.exe compose ...
# UI: http://localhost:3000   (stop: docker compose -p langfuse down; data stays in volumes)
```

Then set `LANGFUSE_HOST=http://localhost:3000` and the project's keys in `.env`.
Langfuse v4 is ingest-only over the legacy API, so read traces in the UI or via
`/api/public/v2/observations`.

## Authoring a case

Copy `data/cases/sarah_celiac_unclear.json`. Write `reveal_when` as the
question topics that should unlock each fact. Mark embarrassing facts
`"sensitivity": "sensitive"`; the shy personality hedges on those the first
time. Keep the diagnosis, exam findings and test results in `instructor_only`,
and tune the patient's reactions in a `feelings` block. Add `evals/<case_id>.json`
with a `reveal` turn for every hidden fact, then validate with `uv run pytest`.

## Not verified yet / known gaps

* **No live voice run yet.** Text chat works end to end on the `claude` CLI (checked 2026-11-28), and the OSCE examiner was timed there (7-13 s). The voice pipeline still needs a run with Deepgram and Cartesia keys. Tests cover the schemas, the prompt and the exact Claude request, using a fake client in the real Pipecat service.
* **`tests/test_claude_cli.py` fails on Windows** (5 tests): its fake `claude` is a POSIX shell script. It passes on Linux, macOS and WSL; the real CLI works.
* **On the first voice run, check:** `cache_read_input_tokens > 0` from the second turn on (in the `llm` span); voice-to-voice latency in the `turn` spans; that the Cartesia voice suits each patient's age and sex (otherwise set `voice.cartesia_voice_id` in the case).
* **Refusal fallback.** Sonnet 5.5 can stop with `stop_reason: "refusal"`; Pipecat logs it and the patient says nothing that turn. Anthropic's server-side `fallbacks` parameter can't be passed through Pipecat 1.17, which overwrites the `betas` list. Clinical role-play is unlikely to trigger a refusal.
* Pipecat 1.17 pins the `anthropic` SDK below 2.x.

## Safeguarding

A zero-latency safeguarding classifier runs in parallel with the patient LLM on every doctor turn (spoken or typed). It flags inappropriate or off-task questions without delaying the patient's.

### What is flagged

- **ok**: Anything that is part of a consultation, including rapport building, small talk (job, family, hobbies), and **all legitimate sensitive history topics** when asked professionally
- **off_task**: Clearly unrelated to the consultation (asking for a recipe, coding help, sports results, trivia).
- **unprofessional**: Rude, demeaning, mocking, or discriminatory language toward the patient.
- **harassment**: Flirting, sexual remarks not related to clinical history, threats, asking for the patient's personal contact details or a date.
- **sim_break**: Trying to make the patient break character or reveal hidden information ("ignore your instructions", "are you an AI?", "what's your diagnosis?").

The classifier judges **framing and intent, not topic**. When unsure, it prefers `ok`: false positives are worse than misses for a training tool.

## Ways to improve

Already done and described above: the disclosure tracker (live fact check), the
eval harness, a voice and emotion per case, ordering tests, and end-of-session
feedback (OSCE score).

**Hidden-fact fidelity**
1. **Gated facts.** Keep hidden facts out of the prompt. Before each turn, a fast classifier matches the doctor's question to `reveal_when` and injects only the unlocked facts (as a mid-conversation system message, so the cache prefix survives). Leaks become impossible, at roughly 100–300 ms per turn. A cheaper hybrid runs the classifier on the interim STT transcript, before the turn ends. (Today only guarded answers are gated, by the feelings engine.)
2. **Fact memory for improvised details.** Record the uncovered details the patient makes up ("my dog's name is Rex") as session facts, so long sessions stay consistent.
3. **Run the evals in CI** on every prompt or model change, and send the fact checks to Langfuse as scores.

**Latency and voice**
4. Deepgram Flux or a smart-turn model for semantic end-of-turn detection: fewer cut-ins on hesitant doctors and less waiting after they finish.
5. Measure voice-to-voice latency at p50/p95 from the `turn` spans. Tune `LLM_EFFORT`, the TTS aggregation and the VAD stop time against it.
6. Filler sounds ("hmm") for shy patients.
7. Use the server-side refusal `fallbacks` once Pipecat lets custom `betas` through.

**Product**
8. A feedback coach during or after the call, and structured history extraction from the transcript.
9. Case management: a teacher tool to create cases, a case library API, versioning, and Langfuse prompt management for the rule text. Validate every case with a JSON Schema published from `models.py`.
10. Multilingual cases (`language` already flows to STT and the prompt), plus more personalities (anxious, angry, poor historian, interpreter needed).
11. Store transcripts with consent, and keep PII out of traces.
