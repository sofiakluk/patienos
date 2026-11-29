# Source files: purpose, guarantees, limitations

What every file in `src/` does, what it promises, and where it stops.

A **guarantee** names the test that enforces it. "Checked by hand" means it was verified
in a live run but has no automated test. "By design" means it follows from the code
and nothing checks it.

```
patienos/
├── pyproject.toml, uv.lock        dependencies (Python 3.12–3.13, Pipecat 1.17)
├── .env.example                   every setting, with comments; copy to .env
├── data/
│   ├── cases/*.json               patient cases: WHAT is true about the patient
│   └── personalities/*.json       personalities: HOW the patient talks
├── src/patienos/
│   ├── __init__.py, __main__.py   `patienos`: voice server entry point
│   ├── config.py                  settings from env / .env
│   ├── models.py                  schemas for cases and personalities
│   ├── session.py                 start or resume a conversation -> session
│   ├── store.py                   conversation storage (SQLite)
│   ├── api.py                     HTTP API for a custom frontend
│   ├── facts.py                   fact map: which facts the patient revealed
│   ├── diagnosis.py               suspected diagnosis after the call, and its grade
│   ├── osce.py                    OSCE mark sheet (100 points) for the debrief
│   ├── examiner.py                OSCE examiner: marks the consultation skills
│   ├── prompt.py                  renders the Jinja templates
│   ├── prompts/*.j2               all prompt text
│   ├── llm.py                     LLM provider registry
│   ├── claude_cli.py              dev stopgap: LLM through the local `claude` CLI
│   ├── bot.py                     voice pipeline: STT -> LLM -> TTS
│   ├── tracing.py                 Langfuse tracing (OpenTelemetry)
│   └── chat.py                    `patienos-chat`: text-only REPL
├── tests/                         39 tests, no network (fakes for Claude and the CLI)
├── frontend/                      web app (Vite + React): case picker, live consultation
├── docs/api.md                    HTTP and realtime API reference
└── docs/source-files.md           this file
```

Data flow of one session:

```
frontend ─▶ api.py ─▶ store.py (SQLite: conversations)
/start {conversation_id} ─▶ session.py ─▶ store.py (resume) + models.py (load + validate JSON)
                                     │
                                     ▼
                       prompt.py + prompts/patient_system.j2 ─▶ system prompt + prompt_id
                                     │
                                     ▼
            llm.py (anthropic | openai | claude-cli) ─▶ Pipecat LLMService
                                     │
          bot.py: mic ─▶ Deepgram ─▶ user aggregator ─▶ LLM ─▶ Cartesia ─▶ speaker
          chat.py: keyboard ─▶ LLM.run_inference ─▶ screen
                                     │
                                     ▼
                         tracing.py ─▶ Langfuse (one trace per consultation)
```

---

## `__init__.py` / `__main__.py`: voice server entry point

**Purpose.** `uv run patienos` (or `python -m patienos`) loads `.env`, checks the
configuration, then starts Pipecat's development runner: WebRTC plus the prebuilt
browser client at `http://localhost:7860/client`.

**Guarantees**
- Missing or bad configuration stops startup with `patienos: cannot start: <reason>`
  before the server listens. This covers a missing Deepgram, Cartesia or LLM key, an
  unknown `LLM_PROVIDER`, a missing `claude` CLI, and a missing default case or
  personality file. It works by building the real services once, so no check is
  duplicated. *Checked by hand.*

**Limitations**
- Importing Pipecat's runner reloads `.env` with `override=True`. For the voice server,
  `.env` therefore always wins over shell variables
  (`LLM_PROVIDER=x uv run patienos` has no effect).
- The runner sets logging to DEBUG, so the **system prompt, hidden facts included, is
  printed to the server console**. That console is for developers only.
- The startup check only covers the *default* case and personality. A bad `case_id`
  sent per session fails at connect time (see `bot.py`).
- Keys are checked for presence, not validity. A wrong key fails on the first call.

## `config.py`: settings

**Purpose.** One `Settings` object (pydantic-settings) read from environment variables
and `.env`: LLM provider and model, speech keys, content defaults, Langfuse.

**Guarantees**
- Typed values with documented defaults. Unknown variables are ignored. *By design.*
- `get_settings()` is built once per process (cached). *By design.*

**Limitations**
- `env_file=".env"` is relative to the working directory. The entry points call
  `load_dotenv()`, which searches upward, so `uv run` from the project root works.
- Because of the cache, changes to `.env` need a restart.
- Values like `LLM_EFFORT` and `LLM_THINKING` are not validated. The API rejects bad
  values at call time.
- `LLM_BASE_URL` defaults to Anthropic's OpenAI-compatible endpoint (a marked
  `shortcut:`), not to OpenAI.

## `models.py`: case and personality schemas

**Purpose.** Pydantic models for the two content inputs. A `PatientCase` holds the
identity, presenting complaint, hidden facts (each with `reveal_when` and
`sensitivity`), pertinent negatives, knowledge limits, voice and `instructor_only`
ground truth. A `Personality` holds speech style, answer length, how it treats
sensitive facts, example lines and TTS hints. `resolve()` maps an id to a JSON file.

**Guarantees**
- Typos in JSON fail loudly (`extra="forbid"`), and symptom and fact ids must be
  unique. *test_schema_rejects_typos_and_duplicate_ids*
- Every file in `data/` validates. *test_all_data_files_validate*
- Ids can't escape the data folder (`../`, `/`, `.`), and a missing id lists the
  available ones. *test_resolve_rejects_path_traversal*
- Personalities don't contain case facts, so any personality fits any case.
  *test_personalities_are_case_neutral*

**Limitations**
- `category`, `importance` and `instructor_only` are stored but no code reads them
  yet. They are meant for a future debrief or scoring feature.
- `reveal_when` is free text. Whether a question "matches" is decided by the LLM, not
  by code.
- Only `schema_version: "1.0"`. No migrations, and no published JSON Schema for
  authors.

## `session.py`: start or resume a conversation

**Purpose.** Turns a request into a `PatientSession`: loaded models, rendered system
prompt, `prompt_id` (a 12-character hash), `conversation_id`, and `history` (the
stored transcript). `start_conversation()` checks the ids and stores a new, empty
conversation; the API and `/start` both use it. `session_from_body()` reads the
runner's `/start` body: a `conversation_id` resumes that conversation, otherwise it
starts a new one from `case_id` / `personality_id` / `user_id` or the `.env`
defaults.

**Guarantees**
- A missing or non-dict body starts a new conversation with the defaults.
  *test_session_from_runner_body*
- Resuming restores the stored case, personality, `user_id` and transcript. An
  unknown `conversation_id` raises instead of starting a new one.
  *test_resume_restores_case_personality_and_transcript*
- Bad ids raise before anything is stored. *test_bad_ids_are_404,
  test_resolve_rejects_path_traversal*

**Limitations**
- A resumed conversation uses the *current* prompt templates. If they changed, the
  new `prompt_id` is stored with the next save.
- JSON files are read from disk for every session (no cache). That's fine at the
  expected load of a few sessions.
- `user_id` comes from the client unchecked and goes into traces as-is.

## `store.py`: conversation storage

**Purpose.** `ConversationStore` keeps one SQLite row per conversation: ids, case,
personality, user, the latest `prompt_id`, timestamps, and the transcript as a
JSON list of `{"role": "user" | "assistant", "content": text}`. `transcript()`
pulls that clean text out of a Pipecat `LLMContext`.

**Guarantees**
- Only dialogue text is stored: no system prompt, no provider-specific blocks such
  as Claude's thinking. Any LLM provider can therefore resume any conversation.
  *test_transcript_keeps_only_dialogue_text*
- Listings are newest activity first, can be filtered by `user_id`, and leave out
  the messages. *test_create_list_and_get_conversations*
- The file and folder are created on first use. *By design.*

**Limitations**
- A save replaces the whole transcript (last write wins). **Two browser tabs on the
  same conversation overwrite each other's turns.** Nothing locks a conversation.
- No delete, rename, or per-message timestamps yet.
- SQLite calls run on the event loop (a few ms each; marked `shortcut:`). Fine for
  one machine, not for several servers sharing one database.
- Transcripts are personal training data stored unencrypted in `var/`, which git
  ignores.

## `prompt.py` + `prompts/*.j2`: all prompt text

**Purpose.** All prompt text lives in Jinja templates. `prompt.py` only renders them.
- `patient_system.j2` is the patient's system prompt. Its labeled sections are
  `<presenting_complaint>`, `<hidden_facts>`, `<pertinent_negatives>`,
  `<knowledge_limits>`, `<disclosure_rules>`, `<personality>` and
  `<voice_output_rules>`. The README explains why it is one prompt.
- `claude_cli_transcript.j2` wraps the dialogue for `LLM_PROVIDER=claude-cli`.

**Guarantees**
- `instructor_only` (diagnosis, vitals, exam, objectives) and each fact's `importance`
  never reach the prompt. *test_instructor_only_never_reaches_prompt*
- Each fact appears in its own section only, and hidden-fact text appears nowhere
  else. *test_every_fact_lands_in_the_right_section,
  test_hidden_fact_content_does_not_leak_outside_hidden_section*
- Changing the personality changes only the `<personality>` section.
  *test_personality_only_changes_personality_section*
- The same case and personality always give the same prompt, so it can be cached and
  `prompt_id` is stable. *test_prompt_is_deterministic*
- Case text can't open or close tags: every `{{ value }}` is escaped (`& < >`).
  *test_case_text_cannot_inject_tags*
- A misspelled template variable raises an error instead of rendering as empty
  (`StrictUndefined`). *By design.*

**Limitations**
- **The model sees every hidden fact from turn one.** Hiding them until asked relies
  only on the prompt rules, so the model can still volunteer one. The README lists
  stronger options (gated facts, a disclosure tracker).
- Any template edit, even whitespace, changes `prompt_id`, which is intended. Compare
  prompt versions in Langfuse by `prompt_id`.
- Templates load from the package folder. They can't be swapped at runtime and
  aren't managed in Langfuse.
- Escaping is HTML-style (`&amp;`), so an `&` in case text reaches the model as
  `&amp;`.

## `llm.py`: LLM providers

**Purpose.** `create_llm_service(settings, system_prompt)` returns a stock Pipecat
`LLMService` for `LLM_PROVIDER`. Streaming, interruptions, metrics and `llm` spans
come from Pipecat.

| Provider | Backend | Needs |
|---|---|---|
| `anthropic` | Claude API (`AnthropicLLMService`) | `ANTHROPIC_API_KEY` |
| `openai` | Any OpenAI-compatible Chat Completions API | `LLM_API_KEY`, `LLM_BASE_URL` |
| `claude-cli` | Local `claude` CLI on the claude.ai plan (see `claude_cli.py`) | logged-in `claude` |

It also makes each traced `llm` call show the system prompt before the dialogue.

**Guarantees**
- The Anthropic request is pinned down. It streams, uses `thinking: between_tools`
  and `effort: low`, never sends `temperature`/`top_p`, and puts `cache_control` on
  the system prompt. Tokens leave as separate text frames, so TTS can start early.
  *test_sonnet_request_and_token_streaming*
- Settings flow from config into the service.
  *test_services_construct_with_requested_llm_settings*
- `openai` uses `LLM_BASE_URL`, the model and the system prompt.
  *test_openai_compatible_provider_points_at_base_url*
- An unknown provider raises with the list of available ones.
  *test_unknown_provider_is_rejected*
- Traced input is the system prompt followed by the dialogue so far, with exactly one
  system message for both providers. *test_typed_turns_nest_under_one_conversation*

**Limitations**
- `openai`: no prompt caching, and `LLM_EFFORT`/`LLM_THINKING` are not applied.
- Anthropic's server-side refusal `fallbacks` can't be passed, because Pipecat 1.17
  overwrites `betas`. After a refusal the patient says nothing that turn.
- Pipecat 1.17 pins the `anthropic` SDK below 2.x.
- The system-prompt tracing works by replacing a method on Pipecat's adapter instance
  (`get_messages_for_logging`). If Pipecat renames it, the tracing test fails.

## `claude_cli.py`: dev stopgap through the `claude` CLI

**Purpose.** Lets the app run on a personal claude.ai plan before an API key exists.
`ClaudeCLIClient` stands in for the Anthropic SDK client inside the normal Pipecat
service. Each LLM call runs one headless `claude -p` with no tools, MCP servers,
settings, slash commands or session persistence, in an empty folder. The CLI's raw
stream events go to Pipecat as if they came from the SDK.

**Guarantees**
- Streamed tokens arrive as Pipecat text frames, and the system prompt, model and
  effort reach the CLI. *test_streams_cli_tokens_through_pipecat*
- `ANTHROPIC_API_KEY` is removed from the CLI's environment, so it always uses the
  plan login. *test_streams_cli_tokens_through_pipecat*
- An interrupted or cancelled turn kills the CLI process, so nothing keeps using plan
  quota. *test_interrupted_stream_kills_cli*
- CLI failures (for example "Not logged in") raise `ClaudeCLIError` with the reason.
  *test_cli_error_is_raised*
- A missing CLI is reported at startup. *test_missing_cli_is_reported*
- Earlier turns are sent as a transcript, with the latest doctor line last.
  *test_history_is_rendered_as_transcript*

**Limitations**
- **For local development only.** It uses one person's plan login and limits; don't
  deploy it for other users.
- Each turn starts a process, adding about 0.2–2 s, so it's too slow for real voice
  latency.
- Each call is stateless (a transcript, not `--resume`), so the dialogue is never
  prompt-cached.
- The CLI adds about 600 tokens of its own context (environment and account info)
  that the patient can see.
- `max_tokens` and `thinking` have no CLI equivalent and are ignored.
- One temp folder per session is never deleted.
- It depends on Claude Code CLI flags (`--tools ""`, `--setting-sources ""`,
  `--system-prompt-file`, ...) that may change between versions.

## `facts.py`: fact map

**Purpose.** After every patient reply, a second LLM call (the fact judge, prompt in
`prompts/fact_tracker_*.j2`) names the case facts the patient has now told completely
(every detail, counting earlier replies too), and for each
one whether the doctor asked for it (the question matched the fact's `reveal_when`)
or the patient volunteered it. `bot.py` sends the result to the browser as an RTVI
server message, saves `{"id", "asked"}` with the conversation (so a resume keeps
them), and traces each check as a `fact_check` evaluator under its turn, at WARNING
level when a fact was volunteered.

**Guarantees.**
- Only revealed facts are sent; the facts list and the judge never include
  `instructor_only` (`test_facts.py::test_case_facts_cover_symptoms_and_hidden_facts_but_not_instructor_data`).
- Ids the judge makes up are dropped; facts already revealed aren't asked about again
  (`test_parse_reveals_keeps_only_known_ids_and_reads_asked`, `test_tracker_asks_only_about_locked_facts_and_keeps_reveal_order`).
- Volunteered hidden facts are marked; presenting symptoms always count as asked
  (`test_volunteered_facts_are_marked_but_presenting_symptoms_never_are`). The judge
  sees each hidden fact's `reveal_when` (`test_judge_sees_the_unlock_rule_of_hidden_facts_only`).
- Conversations saved with plain ids still load, as asked (`test_tracker_loads_old_and_new_saved_formats`).
- Each check is traced under its turn; a leak is a WARNING
  (`test_fact_check_is_traced_under_the_turn_and_flags_leaks`).
- New facts are saved and sent once, after the reply, without blocking the next turn
  (`test_track_facts_sends_and_saves_new_facts_after_a_reply`).
- Old databases get the `facts` column on open (`test_store_adds_facts_column_to_an_old_database`).

**Limitations.**
- An LLM judgement: it can miss a reveal or count one that isn't there, and "asked"
  is a judgement too.
- Strict: a fact counts only when the patient has told every detail of it (amounts,
  how often, since when, doses, reasons), possibly over several replies. A long fact
  with many details is therefore hard to find; case authors should keep one claim per
  fact and only the details a student is expected to elicit.
- The judge reads the whole transcript every reply, so its prompt grows with the
  consultation.
- One extra LLM call per reply (set `FACTS_MODEL` to a small model, or
  `FACTS_TRACKING=false` to turn it off).
- Not checked in a live voice session yet.

## `investigations.py`: tests ordered during the talk

**Purpose.** Resolves an order (id, name or alias from `data/investigations.json`)
to the case's result in `instructor_only.investigations`, or the catalogue's normal
result; vital signs and examination fall back to the case's `vitals` and
`exam_findings`. `bot.py` (`take_orders`) answers `order_test` client requests,
saves the orders, and tells the patient model a test was ordered (system note, no
reply). The debrief lists the orders and the key tests that were missed.

**Guarantees.**
- Every test name belongs to one test; every case result is for a catalogue test,
  and its images exist (`test_investigations.py::test_catalogue_names_each_test_once`,
  `test_case_results_are_for_catalogue_tests_and_their_images_exist`).
- No result text is ever in the patient's prompt (`test_patient_prompt_never_contains_a_result`);
  the patient's note names the test, not the result
  (`test_a_live_order_answers_the_doctor_saves_it_and_tells_the_patient`).
- The doctor sees whether an ordered test is key (shown green), never which key tests
  are still missing (`test_the_doctor_sees_whether_an_ordered_test_is_key`).
- No note before the first message, where a system message would become the
  system prompt (`test_an_order_before_anyone_spoke_adds_no_note_and_unknown_tests_fail`).
- Orders survive a resume; old databases get the `orders` column
  (`test_orders_are_stored_and_reloaded_on_resume`, `test_old_databases_get_the_orders_column`).

**Limitations.**
- Results arrive instantly; there is no waiting time for a lab or a scan.
- A test the case doesn't list is normal, so a case must list every abnormal result
  its diagnosis implies.
- By design, tests are ordered from the Tests panel only: never by voice (saying
  "let's get an X-ray" orders nothing) and not from the text chat (`patienos-chat`).
- Images are served openly at `/media` (see `api.md`).
- Images from MultiCaRe (`scripts/multicare_match.py`) belong to other real
  patients and are small (about 350 px); a person picks one whose caption fits.

## `diagnosis.py`: suspected diagnosis after the call

**Purpose.** After "End consultation" the web app asks for the student's suspected
diagnosis (`POST /api/conversations/{id}/diagnosis`). One LLM call (prompt in
`prompts/diagnosis_grader_*.j2`, `DIAGNOSIS_MODEL`, default `LLM_MODEL`) compares it
with the case's `instructor_only.diagnosis` and differentials, and returns a verdict
(`correct`, `partially_correct`, `differential`, `incorrect`), how close it was
(0-100) and one or two sentences of feedback. The grade is saved with the
conversation (`diagnosis` column), shown to the student at once and on the debrief
dashboard, and traced as a `diagnosis_grade` evaluator in the conversation's
Langfuse session.

**Guarantees.**
- The grader sees the case diagnosis and differentials; the student's text is
  escaped, so it can't open or close the prompt's tags
  (`test_diagnosis.py::test_prompt_holds_the_case_answer_and_escapes_the_student_text`).
- The verdict and the number never contradict: `correct` is at least 80, `incorrect`
  at most 30; replies without a usable grade are errors, never a made-up grade
  (`test_parse_grade_reads_json_and_keeps_label_and_number_consistent`,
  `test_unusable_replies_are_grading_errors`).
- One diagnosis per conversation, so it can't be changed after the case diagnosis is
  shown, and none before the patient has spoken
  (`test_the_diagnosis_cannot_be_changed_once_graded`, `test_api_rejects_what_it_cannot_grade`).
- A failed grading call saves nothing and can be retried
  (`test_a_failed_grade_saves_nothing_and_can_be_retried`).
- Old databases get the `diagnosis` column (`test_old_databases_get_the_diagnosis_column`).

**Limitations.**
- An LLM judgement: the verdict and closeness can be off, especially for answers
  between two categories. Checked by hand on the three cases.
- The student can skip it; the debrief then has no diagnosis card.
- The text chat (`patienos-chat`) doesn't ask for a diagnosis.
- The grade (and with it the case diagnosis) comes back to the browser: like the
  debrief, it is for the student who did the consultation.

## `osce.py`: OSCE mark sheet

**Purpose.** Marks the consultation out of 100 like a history-taking OSCE station:
introduction 5, presenting complaint 25, background history 20, the patient's
perspective (ICE) 10, communication 15, closing 5, diagnosis and tests 15, the
patient's rating 5, plus a grade. History items come from the facts the live fact
checker found; consultation-skills items from the OSCE examiner (`examiner.py`), or,
without it, estimated from the appraiser's per-turn events; voice and conduct from
the audio and safeguarding flags; then the diagnosis grade, key tests and trust. It
runs when the dashboard is rendered (milliseconds). The README has the table.

**Guarantees.**
- The sheet adds up to 100, a model consultation scores 100 and an empty one fails
  (`test_osce.py::test_a_model_consultation_scores_100_and_doing_nothing_fails`).
- Every examiner item has a place on the sheet (`test_every_examiner_item_has_a_place_on_the_sheet`).
- Examiner marks give the skills points, with their note and turns
  (`test_examiner_marks_give_the_skills_points_with_their_evidence`).
- Facts are weighted by importance; facts told unprompted earn half
  (`test_facts_are_weighted_and_unprompted_ones_earn_half`).
- While the examiner marks there is no total, but the facts, diagnosis and tests are
  there (`test_while_the_examiner_marks_there_is_no_total_but_the_rest_is_there`).
- Without the examiner, or for an item it skipped, the skills are estimated from the
  turn events (`test_without_the_examiner_the_skills_are_estimated_from_turn_events`,
  `test_an_item_the_examiner_skipped_is_estimated`).
- Voice slips and safeguarding flags cost conduct marks; a very short consultation
  can't earn the "nothing went wrong" marks in full
  (`test_voice_and_safeguarding_cost_conduct_marks`,
  `test_a_short_consultation_cannot_earn_the_nothing_went_wrong_marks_in_full`).
- What couldn't be measured is left out and the total scaled
  (`test_what_was_not_measured_is_left_out_and_the_total_scaled`).
- Scoring and rendering take milliseconds (`test_scoring_and_rendering_take_milliseconds`).

**Limitations.**
- The grade bands are fixed; real OSCEs set each station's pass mark from the
  cohort (borderline regression).
- Without a diagnosis the student loses its 10 points, as in an OSCE.
- The estimate (no examiner) can't judge identity, consent or the close; those
  items are left out then.

## `examiner.py`: OSCE examiner

**Purpose.** Sonnet (`OSCE_MODEL`, default `LLM_MODEL`; prompt in
`prompts/osce_examiner_*.j2`) marks the consultation skills from the transcript like an
OSCE examiner: 12 items 0/1/2 with the turns that show them, a global rating 1-5, up to
three strengths and three things to improve. It also sees the voice measurements and
safeguarding flags, never the case's diagnosis. `run_debrief` starts it at hang-up, after
saving a `pending` report, so it runs while the student types the diagnosis (7-13 s on
the `claude` CLI); the page shows a loading circle where its marks go until the `ready`
report is saved. Traced as an `osce_exam` evaluator.

**Guarantees.**
- It sees the transcript, the measured voice problems and the flags, not the answer;
  every item is explained in its prompt
  (`test_examiner.py::test_the_examiner_sees_the_transcript_and_the_measurements_but_not_the_answer`).
- Only known items, scores 0-2 and turns within the transcript are kept; a reply
  without marks is an error (`test_parse_exam_keeps_only_sensible_marks`).
- The pending report is on disk before the examiner starts; the ready one has its marks
  (`test_debrief_saves_pending_at_once_then_ready_with_the_exam`).
- A failed or slow exam still gives a ready debrief, with the reason
  (`test_a_failed_or_slow_exam_still_gives_a_ready_debrief`).
- The debrief waits for the last reply's fact check while the examiner marks
  (`test_the_debrief_waits_for_the_last_fact_check_while_the_examiner_marks`).
- The page shows a loading circle until the marks are in, also before the first save
  (`test_the_page_shows_a_loading_circle_until_the_examiner_is_done`).
- Tests never call it for real (`OSCE_EXAM=false` in `conftest.py`).

**Limitations.**
- An LLM judgement: marks can differ between runs, though less than with a small model.
- A student who skips the diagnosis waits for it (7-13 s, measured), with the rest of
  the page readable meanwhile.
- The page polls for up to 3 minutes; `OSCE_TIMEOUT_S` (60 s) ends the exam well before.

## `api.py`: HTTP API for a custom frontend

**Purpose.** The `/api/...` routes listed in the README, added to Pipecat's runner
app so they share port 7860 with `/start`: lists of cases and personalities, and
creating, listing and reading conversations.

**Guarantees**
- Case listings return only `case_id`, `title` and `language`: never
  `instructor_only` or the hidden facts. *test_listings_show_no_instructor_or_hidden_data*
- Unknown or malformed ids return 404, and nothing is half-created.
  *test_bad_ids_are_404, test_unknown_conversation_is_404*
- Allows browser requests from other origins (CORS), so a frontend on another port
  works. *Checked by hand.*

**Limitations**
- **No authentication.** `user_id` is only a filter, so anyone who can reach the
  port can read every transcript. Fine on one machine; add auth before exposing
  it.
- The case `title` is author-written, so keep diagnoses out of titles.
- No pagination on the conversation list.

## `bot.py`: voice pipeline

**Purpose.** One Pipecat pipeline per browser session:
`transport in → Deepgram STT → user aggregator (Silero VAD) → LLM → Cartesia TTS →
transport out → assistant aggregator`. Every stage streams, and if the doctor talks
over the patient, the pending reply is cancelled. It also wires tracing (session
attributes on the root span, typed turns).

**Guarantees**
- A session that fails to start, for example with an unknown `case_id`, is logged and
  its WebRTC call closed, so the browser doesn't hang.
  *test_failed_session_closes_the_webrtc_call*
- A resumed session starts with the stored transcript. The full transcript is saved
  after every patient reply, and once more however the session ends, so a doctor
  line the patient never answered is kept too.
  *test_pipeline_saves_each_reply_when_resuming* (the final save is by design)
- The case can choose a TTS voice (`voice.cartesia_voice_id`), and the personality can
  set TTS speed and emotion. *By design.*

**Limitations**
- **No automated end-to-end voice test**, and spoken sessions (STT spans) have not been
  traced live yet. Only typed sessions in the browser client have.
- Deepgram and Cartesia are hard-wired; only the LLM is pluggable.
- Only the `webrtc` transport is configured.
- VAD and turn-end settings are Pipecat defaults and haven't been tuned for latency.
- The doctor must speak first. The patient never opens the conversation.

## `tracing.py`: Langfuse

**Purpose.** Sends Pipecat's OpenTelemetry spans to Langfuse over OTLP/HTTP. One
consultation is one trace, drawn as a graph:

```
conversation (agent)   session id, user id, tags case:/personality:, metadata prompt_id
└── turn (chain)       one per doctor message, spoken or typed
    ├── stt            generation
    ├── llm            generation: input = system prompt + dialogue, output, tokens, TTFB
    └── tts            generation
```

**Guarantees**
- One trace per consultation, with every `llm` call under its own `turn` and turns
  under `conversation`, including for **typed** messages (Pipecat alone only starts
  turns on speech). It fails without `TypedTurnObserver`.
  *test_typed_turns_nest_under_one_conversation*
- The root span uses Langfuse's attribute keys (`langfuse.session.id`, tags,
  metadata). *test_tracing_attributes_use_langfuse_keys*
- `conversation` and `turn` are typed `agent` and `chain`, which turns on Langfuse's
  graph view. *test_typed_turns_nest_under_one_conversation*
- FastAPI's own per-request HTTP spans are dropped, so they don't appear as extra
  traces. *Checked by hand.*
- Without Langfuse keys (and without `TRACING_CONSOLE`), tracing is off and nothing is
  sent. *By design.*

**Limitations**
- **Traces contain the full system prompt, hidden facts included.** Don't give
  trainees access to the Langfuse project.
- Turn boundaries come from Pipecat's turn tracker: a turn ends 2.5 s after the
  patient stops speaking. A second typed message sent before the patient starts
  answering joins the same turn.
- Set up once per process: changing the Langfuse host or keys needs a restart.
- The FastAPI filter applies only to the Langfuse exporter. `TRACING_CONSOLE` still
  prints HTTP spans.
- Langfuse v4 has no legacy read API. Read traces in the UI or through
  `/api/public/v2/observations`.

## `chat.py`: text REPL

**Purpose.** `uv run patienos-chat [--case ...] [--personality ...]` is a text-only
chat with the patient. It uses the same session, prompt and LLM factory as the voice
bot and needs only an LLM backend. Commands: `/prompt`, `/reset`, `/quit`.

**Guarantees**
- Logging is at INFO level, so the hidden facts are not printed at startup.
  *Checked by hand.*
- Traces have the same shape as voice (`conversation → turn → llm`, with the system
  prompt in the input) and are flushed on exit, so the last turn isn't lost.
  *Checked by hand.*
- An LLM error is shown and the doctor's last line is dropped, so the session keeps
  going. *By design.*
- Shell variables override `.env` (unlike the voice server). *Checked by hand.*

**Limitations**
- `/prompt` prints the full prompt, hidden facts included. It's a developer tool;
  don't give the REPL to trainees.
- It uses `run_inference` (no streaming). Its `llm` spans have no token usage or TTFB.
- `/reset` clears the dialogue but stays in the same trace and session.
- Transcripts are not saved anywhere except the trace.

---

## Tests

| File | Covers |
|---|---|
| `test_patient.py` | schemas, data files, prompt rendering and leak checks, sessions, service settings, provider errors, tracing keys, failed-session cleanup |
| `test_llm_stream.py` | the exact Claude request and token streaming (fake SDK client); the `openai` provider |
| `test_claude_cli.py` | the `claude-cli` provider against a fake `claude` script that replays a real captured stream (`fixtures/claude_cli_stream.jsonl`) |
| `test_tracing_graph.py` | trace shape with a real Pipecat worker and an in-memory span exporter |
| `test_conversations.py` | API (listings, create, list, get, 404s), resume, transcript cleaning, saving from a real pipeline |
| `conftest.py` | points every test at a temporary database |

Nothing in the tests calls a real API, the real CLI or Langfuse. Run them with
`uv run pytest`.
