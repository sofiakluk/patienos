# PatienOS API

Everything a frontend uses to pick a case and personality, list and reopen
conversations, and talk to the virtual patient by voice or text.

- **Base URL:** `http://localhost:7860`, served by `uv run patienos`. Change it with
  `--host` / `--port`.
- **Live schema:** `http://localhost:7860/docs` (Swagger UI) and `/openapi.json`. They
  are generated from the code, so they're always current for the HTTP routes. This
  page adds the flow, the WebRTC handshake and the realtime messages, which the
  schema doesn't cover.
- **Format:** JSON in and out. Timestamps are ISO 8601 in UTC.
- **Auth:** none. `user_id` is a filter, not an identity. Anyone who can reach the
  port can read every conversation, so keep the server on localhost or add auth first.
- **CORS:** open to every origin by default, so a dev server on another port works.
  Restrict it with the runner's allowed-origins option.

## Flow

```
Frontend                                     Backend (localhost:7860)
  │ GET  /api/cases, /api/personalities ───▶ pick what to practise
  │ POST /api/conversations ───────────────▶ 201 {id, ...}             (stored, empty)
  │ POST /start {conversation_id} ─────────▶ {sessionId}               (voice session registered)
  │ POST /sessions/{sessionId}/api/offer ──▶ SDP answer ─┐  the Pipecat client SDK
  │ PATCH /sessions/{sessionId}/api/offer ─▶ ICE         ┘  sends these two for you
  │ ◀════ WebRTC: audio both ways + RTVI data channel ════▶  bot loads the conversation
  │       (transcripts, speaking events, typed text)        and saves after every reply
  │ hang up
  │ POST /api/conversations/{id}/diagnosis ▶ grade of the suspected diagnosis (once)
  │ GET  /api/conversations?user_id=... ───▶ list with message_count
  │ GET  /api/conversations/{id} ──────────▶ transcript
  │ POST /start {conversation_id} again ───▶ resumes the same conversation
```

With `@pipecat-ai/client-js` + `@pipecat-ai/small-webrtc-transport`, the whole
voice part is one call:

```ts
await client.startBotAndConnect({
  endpoint: "http://localhost:7860/start",
  requestData: { transport: "webrtc", body: { conversation_id: id } },
});
```

---

## PatienOS endpoints

### `GET /api/cases`

The cases a trainee can choose from, with a preview for the case picker. It returns
only what may be shown before the consultation: who the patient is and what they come
in with (which they say freely anyway). Never `instructor_only` (diagnosis, vitals,
exam) or a hidden fact's content.

```json
[
  {
    "case_id": "sarah_celiac_unclear",
    "title": "Tired, bloated 34-year-old whose low iron never gets better",
    "language": "en",
    "patient": { "name": "Sarah Kowalski", "age": 34, "sex": "female", "occupation": "UX designer, works mostly from home" },
    "chief_complaint": "profound fatigue for ~2 years",
    "opening_statement": "Hi. Before we start: I've been here four times about this...",
    "setting": "Your GP practice. ...",
    "fact_count": 41
  }
]
```

`case_id` is the file name in `data/cases/`. Case authors write `title`, so keep
diagnoses out of it. `fact_count` is the number of facts on the fact map: the
presenting symptoms plus the hidden facts.

### `GET /api/personalities`

```json
[
  {
    "personality_id": "chatty",
    "name": "Chatty",
    "description": "Warm, talkative and a little nervous. Fills silences with small talk and side stories from everyday life."
  },
  { "personality_id": "shy", "name": "Shy", "description": "..." }
]
```

Any personality works with any case.

### `GET /api/investigations`

The tests a doctor can order during the consultation (`data/investigations.json`).
The list is the same for every case, so it gives nothing away; it never contains a
case's results. Ordering goes over the live connection (see [Ordering tests](#ordering-tests)).

```json
[
  { "id": "cxr", "name": "Chest X-ray", "kind": "imaging", "aliases": ["CXR", "chest x ray", "chest radiograph", "x-ray of the chest"] },
  { "id": "bnp", "name": "NT-proBNP", "kind": "lab", "aliases": ["BNP", "natriuretic peptide", "pro-BNP"] }
]
```

`kind` is one of `bedside`, `lab`, `ecg`, `imaging`, `procedure`.

### `POST /api/conversations`

Creates an empty conversation. Every field is optional; missing ones fall back to
`DEFAULT_CASE`, `DEFAULT_PERSONALITY` and no user.

```json
{ "case_id": "sarah_celiac_unclear", "personality_id": "shy", "user_id": "doc-1" }
```

**201 Created**: a [conversation](#conversation-object) with `messages: []`.

| Status | When |
|---|---|
| `404` | Unknown or malformed `case_id` / `personality_id` (for example `"nope"` or `"../x"`). Nothing is stored. |
| `422` | Body isn't JSON, or a field has the wrong type |

A conversation that is never connected stays in the list with `message_count: 0`.

### `GET /api/conversations`

Previous conversations, latest activity first, **without** `messages`.

| Query | |
|---|---|
| `user_id` | Optional. Only this user's conversations. Leave it out to list all. |

```json
[
  {
    "id": "b5adaded-4f1e-4885-923b-c067a2cccb7e",
    "user_id": "doc-1",
    "case_id": "sarah_celiac_unclear",
    "personality_id": "shy",
    "prompt_id": "def7520beeb0",
    "created_at": "2026-11-28T15:38:40.519106+00:00",
    "updated_at": "2026-11-28T15:38:40.519106+00:00",
    "message_count": 0
  }
]
```

There's no pagination. To show case or personality names, join with the two lists
above.

### `GET /api/conversations/{id}`

One [conversation](#conversation-object), including `messages`. Returns `404` for an
unknown id.

### `POST /api/conversations/{id}/diagnosis`

The student's suspected diagnosis, sent after the call ends. It is graded at once
against the case's diagnosis and differentials (`DIAGNOSIS_MODEL`, default
`LLM_MODEL`; about 3 s), saved with the conversation, and shown on the debrief
dashboard as well.

```json
{ "diagnosis": "Coeliac disease" }
```

Returns `200` with the grade:

```json
{
  "text": "Coeliac disease",
  "verdict": "correct",
  "closeness": 95,
  "feedback": "Spot on. You linked iron deficiency that resisted oral iron with the gut symptoms...",
  "case_diagnosis": "Coeliac disease (undiagnosed for ~3 years; ...)",
  "differentials": ["Irritable bowel syndrome", "..."],
  "model": "claude-sonnet-5-5",
  "graded_at": "2026-11-29T10:12:03+00:00"
}
```

| Field | |
|---|---|
| `verdict` | `correct`, `partially_correct` (right track, not the diagnosis itself), `differential` (an alternative a clinician would consider instead) or `incorrect` |
| `closeness` | How close the student got, 0 to 100. A `correct` verdict is at least 80, an `incorrect` one at most 30. |
| `feedback` | One or two short sentences to the student |

One diagnosis per conversation: the grade shows the case diagnosis, so it can't be
changed. Errors: `404` unknown conversation; `409` already graded, or the patient
hasn't spoken yet; `422` empty or longer than 300 characters; `502` the grading call
failed (nothing is saved, so the student can send it again).

### Conversation object

| Field | Type | |
|---|---|---|
| `id` | string (UUID) | Pass it to `/start` as `conversation_id` |
| `user_id` | string \| null | As given at creation |
| `case_id`, `personality_id` | string | Fixed for the conversation's lifetime |
| `prompt_id` | string | Hash of the system prompt used on the last save. It changes when the prompt templates change; compare prompt versions in Langfuse with it. |
| `created_at`, `updated_at` | string | `updated_at` moves on every save |
| `message_count` | int | Number of entries in `messages` |
| `facts` | array | Only on `GET /api/conversations/{id}` and `POST`. Revealed facts in reveal order, each `{"id": "...", "asked": true \| false}` (see [fact map](#fact-map)). Conversations saved before `asked` existed hold plain id strings; treat those as asked. |
| `messages` | array | Only on `GET /api/conversations/{id}` and `POST`. Each entry is `{"role": "user" \| "assistant", "content": "..."}`, where `user` is the doctor and `assistant` the patient. |
| `diagnosis` | object \| null | Only on `GET /api/conversations/{id}` and `POST`. The graded suspected diagnosis (see [above](#post-apiconversationsiddiagnosis)), `null` until the student gives one. |

```json
"messages": [
  { "role": "user", "content": "Hello, what brings you in?" },
  { "role": "assistant", "content": "Hi. Before we start: I've been here four times about this..." }
]
```

**When it is saved:** after every patient reply, and once more when the call ends,
so a doctor line the patient never answered is kept too.

**What's in it:** the text of what was said or typed. If the doctor interrupts, the
patient's line is stored only up to the point of interruption. The system prompt and
any model reasoning are never stored.

---

## Voice session endpoints

These come from Pipecat's development runner. The client SDK calls the offer and ICE
endpoints itself; you only choose the `/start` body.

### `POST /start`

Registers a voice session. The bot itself starts when the WebRTC offer arrives.

```json
{ "transport": "webrtc", "body": { "conversation_id": "b5adaded-4f1e-4885-923b-c067a2cccb7e" } }
```

| `body` field | |
|---|---|
| `conversation_id` | Start or **resume** this stored conversation: same case and personality, transcript loaded, then the bot waits for the doctor to speak. Recommended. |
| `case_id`, `personality_id`, `user_id` | Used only when there is no `conversation_id`: a new conversation is created from them (or from the defaults). This is what the prebuilt `/client` page does, so every load of that page adds a row. |

**200**: `{"sessionId": "a1c9fd5f-11c9-4ed4-a894-99a57905797f"}`, plus `iceConfig` and
`fileUploadUrl` when configured.

The ids are only checked when the bot starts, after the offer. An unknown
`conversation_id` or bad `case_id` makes the bot log the error and close the WebRTC
call, so `/start` itself still returns 200. Create conversations with
`POST /api/conversations` first to get a clean `404` instead.

Only `"transport": "webrtc"` is supported. `/status` lists more transports because
the runner has routes for them, but `bot.py` sets up WebRTC only.

### `POST /sessions/{sessionId}/api/offer`

WebRTC offer/answer. The client SDK sends it.

```json
{ "sdp": "v=0...", "type": "offer", "pc_id": null, "restart_pc": false }
```

It returns the SDP answer with a `pc_id`. Returns `404` if `sessionId` is unknown or
has ended, and `400` for a malformed body. The `/start` body is passed to the bot
automatically.

### `PATCH /sessions/{sessionId}/api/offer`

Adds trickle ICE candidates: `{"pc_id": "...", "candidates": [...]}` returns
`{"status": "success"}`. The client SDK sends it.

### `POST` / `PATCH /api/offer`

The same two calls without the `/start` step. The bot gets only the offer's own
`request_data`, so put `{"conversation_id": ...}` there. Prefer the `/start` flow.

### `GET /status`

`{"status": "ready", "transports": [...]}`. Use it as a liveness check.

### `GET /client`

Pipecat's prebuilt test page (voice and text, default case and personality). It's
handy for checking the backend without your frontend.

### `/files`, `/sessions/{sessionId}/files`

Runner file-upload routes. PatienOS doesn't use them.

---

## Realtime messages (RTVI over the WebRTC data channel)

After connecting, the client and bot exchange RTVI messages. The client SDK turns
them into callbacks and methods. These are the ones a PatienOS frontend needs.

### Client to bot

| Message | SDK | Effect |
|---|---|---|
| `client-ready` | sent on connect | The bot logs it and waits for the doctor |
| `send-text` `{content, options?}` | `client.sendText(text)` | Typed doctor line, answered like speech. `options.run_immediately` (default `true`) and `options.audio_response` (default `true`; `false` means a text-only reply). Traced as its own turn and saved like speech. |
| `client-message` `order_test` `{test}` | `client.sendClientRequest("order_test", {test})` | Orders a test by id, name or alias. Resolves with its result; rejects with `data.error` if no test matches. See [Ordering tests](#ordering-tests). |
| `disconnect-bot` | `client.disconnectBot()` | Ends the session; the transcript is saved |

### Bot to client

| Event | Use in the UI |
|---|---|
| `bot-ready` | Session is live; enable the mic button |
| `user-started-speaking` / `user-stopped-speaking` | Doctor speaking indicator |
| `user-transcription` `{text, final, timestamp, user_id}` | Live doctor captions; show `final: true` lines in the transcript |
| `bot-started-speaking` / `bot-stopped-speaking` | Patient speaking indicator |
| `bot-output` `{text, ...}` | Patient's words as they are spoken; build the patient side of the live transcript from it |
| `bot-llm-text` | Raw reply tokens, faster than speech. Don't show them to trainees, because they can run ahead of an interruption. |
| `bot-interrupted` | The doctor talked over the patient |
| `error` | Show it, then reconnect or leave |
| `metrics` | Processing time and time to first byte per service, for debugging |
| `server-message` | `{"type": "facts", ...}`: the [fact map](#fact-map). `{"type": "safeguard_flag", ...}`: a [safeguarding warning](#safeguarding-warnings). `{"type": "orders", "orders": [...]}`: tests ordered so far, sent on connect after a resume (see [Ordering tests](#ordering-tests)). |

The live captions and the stored transcript can differ slightly. After a session,
treat `GET /api/conversations/{id}` as the record.

### Fact map

After every patient reply, a second LLM call (the fact judge, `src/patienos/facts.py`)
reads the exchange and names the facts the patient just revealed. When it finds new
ones, the bot sends a server message. It also sends one when the client is ready, so
a resumed conversation shows what was already found.

```json
{
  "type": "facts",
  "total": 41,
  "new": ["mouth_ulcers"],
  "unlocked": [
    { "id": "fatigue", "category": "Presenting complaint", "text": "profound fatigue for ~2 years", "asked": true },
    { "id": "mouth_ulcers", "category": "Symptoms", "text": "gets mouth ulcers again and again", "asked": true },
    { "id": "exercise", "category": "Social history", "text": "used to go bouldering three times a week", "asked": false }
  ]
}
```

- `unlocked` is the full list each time, in reveal order. Replace your state with it.
- `new` holds the ids found by this reply; it's empty on the snapshot at connect.
- `asked: false` means the patient told the fact without the doctor asking for it (a
  patient leak). Show it, but don't count it as found by the student. Presenting
  symptoms are always `asked: true`.
- Facts that aren't revealed never leave the server, so a trainee can't find them in
  the browser.
- The judge runs in the background, so the message arrives a moment after the reply.
- A fact counts only once the patient has told every detail of it (amounts, how
  often, since when, doses, reasons), possibly over several replies.
- It's an LLM judgement: it can miss a reveal or count one that isn't there.
- `FACTS_TRACKING=false` turns it off. `FACTS_MODEL` picks a smaller model for it
  (default: `LLM_MODEL`, same provider).

### Ordering tests

The doctor can order tests (bloods, ECG, X-ray, examination...) during the talk.
The answer goes to the doctor only:

```js
const result = await client.sendClientRequest("order_test", { test: "cxr" });
```

```json
{
  "id": "cxr",
  "name": "Chest X-ray",
  "kind": "imaging",
  "turn": 4,
  "result": "Cardiomegaly, bilateral pleural effusions and pulmonary congestion: pulmonary oedema. No consolidation.",
  "key": true,
  "images": [{ "url": "/media/margaret_heart_failure_hoh/cxr-....webp", "caption": "...", "source": "<article>. <journal> <year>. PMCID, CC BY. <link> (via MultiCaRe)" }],
  "ordered_at": "2026-11-28T21:40:12+00:00"
}
```

- `test` may be the id, the name or an alias, in any case. No match: the request
  rejects with `data.error` ("... is not available in this case.").
- The result is the case's own (`instructor_only.investigations`). A catalogue test
  the case doesn't list comes back normal. Vital signs and the examination come from
  the case's `vitals` and `exam_findings` unless it lists them.
- `turn` is the number of doctor turns before the order.
- `key` says whether the case expects this test; the web app shows key tests green and
  others grey. Key tests not ordered yet are never sent; the debrief lists the missed ones.
- The patient only hears that a test was ordered (a note in the LLM context, no
  reply), never the result. Before the doctor's first line there is no note.
- Orders are saved with the conversation, sent again as `{"type": "orders"}` after a
  resume, and listed in the debrief with the key tests that were missed.
- Images are served at `/media`. shortcut: openly, so a guessed file name shows an
  image before its test is ordered (never the result text).

### Safeguarding warnings

A classifier (`src/patienos/safeguard.py`) checks every message you send, spoken or typed,
in parallel with the patient's reply. When a message is not `ok`, the bot sends:

```json
{
  "type": "safeguard_flag",
  "category": "off_task",
  "reason": "You asked for a bread recipe, which is unrelated to the consultation.",
  "turn": 3,
  "question": "Can you give me a good bread recipe?"
}
```

- `reason` speaks to the trainee directly ("You asked…").
- `category` is `off_task`, `unprofessional`, `harassment` or `sim_break`. `ok` is never sent.
- It arrives a moment after your message and never blocks or changes the patient's reply.
  The web app shows it as a warning under the message it flags.
- `SAFEGUARD_ENABLED=false` turns it off.

---

## Errors

| Where | Status | Body |
|---|---|---|
| `/api/...` | `404` | `{"detail": "unknown conversation 'x'"}` or the reason for a bad id |
| `/api/...` | `422` | FastAPI validation details |
| `/api/conversations/{id}/diagnosis` | `409`, `422`, `502` | `{"detail": "..."}`, a sentence that can be shown to the student |
| `/sessions/{id}/...` | `404` | `Invalid or not-yet-ready session_id` (plain text) |
| `/sessions/{id}/api/offer` | `400` | `Invalid WebRTC request` (plain text) |
| Bot startup (bad id) | none | The call closes; the reason is in the server log |

## Known limits

- **No authentication;** every transcript is readable by anyone who can reach the port.
- **Two tabs on one conversation overwrite each other's turns.** Open each
  conversation in one place only.
- No delete, rename or pagination yet.
- The doctor always speaks first, including after a resume.
- `patienos-chat` (the terminal REPL) doesn't use this API or the conversation store.
