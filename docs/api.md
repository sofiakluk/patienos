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
    "case_id": "acs_chest_pain_template",
    "title": "Chest pressure on exertion, now at rest (template case)",
    "language": "en",
    "patient": { "name": "Michael Turner", "age": 58, "sex": "male", "occupation": "Warehouse shift supervisor" },
    "chief_complaint": "Pressure in the chest",
    "opening_statement": "I've been getting this pressure in my chest...",
    "setting": "Emergency department. ...",
    "fact_count": 14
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

### `GET /api/persona`

The persona axes a conversation can set, each with its levels and default. Levels follow
PatientSim. Every combination works with every case and personality.

```json
[
  {
    "axis_id": "language",
    "name": "Language proficiency",
    "description": "How well the patient speaks the consultation language. ...",
    "default": "advanced",
    "levels": [
      { "id": "basic", "name": "Basic (CEFR A)", "description": "Simple words and short phrases; ..." },
      { "id": "intermediate", "name": "Intermediate (CEFR B)", "description": "..." },
      { "id": "advanced", "name": "Advanced (CEFR C)", "description": "..." }
    ]
  },
  {
    "axis_id": "recall",
    "name": "Medical history recall",
    "default": "high",
    "levels": [{ "id": "low", "...": "..." }, { "id": "high", "...": "..." }]
  }
]
```

The rules the patient LLM gets for each level are not returned. They live in
`data/persona/*.json`.

### `POST /api/conversations`

Creates an empty conversation. Every field is optional; missing ones fall back to
`DEFAULT_CASE`, `DEFAULT_PERSONALITY`, each axis's default level and no user.

```json
{
  "case_id": "acs_chest_pain_template",
  "personality_id": "shy",
  "persona": { "language": "basic", "recall": "low" },
  "user_id": "doc-1"
}
```

`persona` maps axis ids to level ids from `GET /api/persona`. Axes you leave out get
their default, and the stored conversation has every axis filled in.

**201 Created**: a [conversation](#conversation-object) with `messages: []`.

| Status | When |
|---|---|
| `404` | Unknown or malformed `case_id` / `personality_id` (for example `"nope"` or `"../x"`), or an unknown persona axis or level. Nothing is stored. |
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
    "case_id": "acs_chest_pain_template",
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

### Conversation object

| Field | Type | |
|---|---|---|
| `id` | string (UUID) | Pass it to `/start` as `conversation_id` |
| `user_id` | string \| null | As given at creation |
| `case_id`, `personality_id` | string | Fixed for the conversation's lifetime |
| `persona` | object | Axis id -> level id, every axis filled in, e.g. `{"language": "basic", "recall": "low"}`. Fixed for the conversation's lifetime. |
| `prompt_id` | string | Hash of the system prompt used on the last save. It changes when the prompt templates change; compare prompt versions in Langfuse with it. |
| `created_at`, `updated_at` | string | `updated_at` moves on every save |
| `message_count` | int | Number of entries in `messages` |
| `facts` | array of string | Only on `GET /api/conversations/{id}` and `POST`. Ids of the facts the patient has revealed, in reveal order (see [fact map](#fact-map)). |
| `messages` | array | Only on `GET /api/conversations/{id}` and `POST`. Each entry is `{"role": "user" \| "assistant", "content": "..."}`, where `user` is the doctor and `assistant` the patient. |

```json
"messages": [
  { "role": "user", "content": "Hello, what brings you in?" },
  { "role": "assistant", "content": "Um, I've been getting this pressure in my chest..." }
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
| `case_id`, `personality_id`, `persona`, `user_id` | Used only when there is no `conversation_id`: a new conversation is created from them (or from the defaults). This is what the prebuilt `/client` page does, so every load of that page adds a row. |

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
| `server-message` | `{"type": "facts", ...}`: the [fact map](#fact-map). Other types are reserved for later features, such as lab results. |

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
  "total": 14,
  "new": ["radiation_left_arm_jaw"],
  "unlocked": [
    { "id": "chest_pressure", "category": "Presenting complaint", "text": "A heavy pressure..." },
    { "id": "radiation_left_arm_jaw", "category": "Symptoms", "text": "The pressure spreads..." }
  ]
}
```

- `unlocked` is the full list each time, in reveal order. Replace your state with it.
- `new` holds the ids found by this reply; it's empty on the snapshot at connect.
- Facts that aren't revealed never leave the server, so a trainee can't find them in
  the browser.
- The judge runs in the background, so the message arrives a moment after the reply.
- It's an LLM judgement: it can miss a reveal or count one that isn't there.
- A fact the case marks `"recall": "detail"` counts only once its specifics are said
  (the medicine's name, what the allergy is to). A patient with low recall who gives
  only the vague version hasn't revealed it yet.
- `FACTS_TRACKING=false` turns it off. `FACTS_MODEL` picks a smaller model for it
  (default: `LLM_MODEL`, same provider).

---

## Errors

| Where | Status | Body |
|---|---|---|
| `/api/...` | `404` | `{"detail": "unknown conversation 'x'"}` or the reason for a bad id |
| `/api/...` | `422` | FastAPI validation details |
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
