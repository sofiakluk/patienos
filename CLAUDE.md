# CLAUDE.md

Guide for Claude (and humans) working in this repo. Read this first.

## Keep this file current (rule)

Every time a feature, case, personality, provider, script or env var is added,
changed or removed, update this file **in the same change**:

- add or adjust the line in **Feature log** (newest on top, one line: date, what, where),
- update **Repo map** / **Commands** / **Env vars** if they changed,
- tick or add items in **Status vs. challenge**.

Keep it short. If a section grows long, move details to README.md and link it.

## The challenge (Avelios @ HackaTUM, Nov 2026)

**VIP – Virtual Interview Patient.** Medical students must practise
history-taking and breaking bad news, but trained actor patients are expensive
and fully booked. Build a virtual patient students can **talk to by voice**,
on demand.

A patient needs:
1. a **medical background story** (symptoms, past illnesses, medication, life story),
2. a **distinct personality** (anxious, chatty, downplays everything…),
3. a **conversation that flows** (like a person, not a form).

Key behaviour: the patient **reveals facts only when asked** the right
question, in **lay language** ("my chest feels tight", not "angina").
E.g. "Do you smoke?" → "Now and then." while the truth is 20 a day for 30 years.

**Hard parts:** latency · selective disclosure · consistency (no invented or
contradictory facts, even 15 min in) · turn-taking (interruptions, pauses,
topic changes) · **evaluation** (prove correct behaviour beyond one lucky run).

**Must have:** believable story · English in and out · distinct personality
with emotion in the voice · flowing conversation with on-request disclosure ·
a working demo (recording or live).
**Nice to have:** structured history extraction from the talk · feedback for
the student afterwards · teacher tool to create patients · avatar / facial
expressions.
**Not needed:** login/user management, polished UI, every specialty, business plan.

**Judged on:** naturalness (fast, stays in character) · medical consistency ·
personality (same disease, different feel) · a demo that works.

**Practical tips from Avelios:** time every turn end to end from the first
prototype · API keys are capped, test cheaply and cache · loud room: headset
mic, backup video, text fallback · cut scope on day one.
Avelios can give a capped **OpenAI API key** (ask on Discord with team name,
members, contact person). Mentors are on site all weekend.

## Repo map

| Path | What |
|---|---|
| `data/cases/*.json` | Patient cases (WHAT is true). Schema: `PatientCase` in `src/patienos/models.py`. Cases: `acs_chest_pain_template`, `margaret_heart_failure_hoh`, `sarah_celiac_unclear`, `walter_pancreatic_bad_news` |
| `data/personalities/*.json` | Personalities (HOW they talk, case-neutral): `chatty`, `shy`, `overly_positive`, `distrustful` |
| `src/patienos/models.py` | Pydantic schemas, strict (`extra="forbid"`: unknown keys fail) |
| `src/patienos/prompt.py` | Builds the system prompt from case + personality |
| `src/patienos/llm.py` | LLM provider registry: `anthropic`, `claude-cli`, `openai` |
| `src/patienos/claude_cli.py` | Runs the patient on the logged-in `claude` CLI (no API key) |
| `src/patienos/bot.py` | Voice pipeline: Deepgram STT → LLM → Cartesia TTS (Pipecat) |
| `src/patienos/chat.py` | Text REPL with the same prompt and LLM |
| `src/patienos/evaluate.py` | `patienos-eval`: fixed scripted doctors + LLM judge → `evals/results/<time>/report.md` |
| `evals/generic.json`, `evals/<case_id>.json` | Fixed eval scenarios. Every hidden fact must be covered by a `reveal` turn (a test enforces it) |
| `src/patienos/feelings.py` | 0-100 feelings engine (trust, fear, anger, sadness, shame, confusion, hope, energy): flash + mood, loss aversion, scars, gates on guarded facts, answer length, moments |
| `src/patienos/appraisal.py` | LLM that classifies each doctor turn into events that drive the feelings |
| `src/patienos/delivery.py` | How the doctor speaks, per turn: loudness vs. calibration, wpm/pauses (Deepgram word times), talking over the patient, tone (Pipecat Voice Reader). Feeds audio events into the feelings and the OSCE mark sheet (voice and conduct, examiner prompt) |
| `src/patienos/feelings_processor.py` | Pipecat processor: feelings in the voice bot + TTS emotion |
| `src/patienos/debrief.py`, `dashboard.py` | Post-call debrief: OSCE score + mark sheet, examiner feedback, diagnosis, feelings chart, facts, served at `/debrief/<id>`; saved `pending` at hang-up, `ready` once the examiner is done (page polls); `/debrief-test` = sample page without a call |
| `src/patienos/osce.py` | OSCE mark sheet, 100 points: facts (weighted) + examiner marks + measured voice/conduct + diagnosis + key tests + patient's trust; built at render time |
| `src/patienos/examiner.py` | OSCE examiner (Sonnet): marks 12 consultation-skills items 0/1/2, global rating, strengths/improvements; starts at hang-up, runs while the student types the diagnosis |
| `src/patienos/diagnosis.py`, `frontend/src/DiagnosisCard.tsx` | Suspected diagnosis typed after "End consultation", graded against `instructor_only.diagnosis` (`POST /api/conversations/{id}/diagnosis`) |
| `src/patienos/tracing.py` | Langfuse / OpenTelemetry tracing |
| `src/patienos/config.py` | Settings from env / `.env` |
| `tests/` | pytest suite |

Case design: `presenting_complaint` is told freely; `hidden_facts` each have a
`reveal_when`; `instructor_only` (diagnosis, vitals, exam, objectives, sources) is never
sent to the LLM. See README "How hidden facts reach the LLM".

Optional case fields (all rendered into the prompt unless noted):
`say_as` (lay phrasing per symptom/fact), `guarded_answer` (said until the doctor
builds rapport; gated in code by the feelings engine, see `feelings` block per case), `patient.background`
(life story), `character` (case-specific manner, e.g. hard of hearing),
`situational_behaviour` (reactions to jargon, empathy, bad news…), `never_says`,
`suggested_personality` (used when the session picks none),
`student_briefing` (for the student UI, NOT rendered), `voice.speed` (base speed, older = slower) and `voice.expressiveness` (0-2, how far feelings swing speed/volume).
Not ported from the old format: trust/fear numbers, camera and voice-loudness signals.

## Commands

```bash
uv sync                                   # install
uv run patienos-chat --personality shy    # text patient (only needs the LLM)
uv run patienos-chat --case walter_pancreatic_bad_news --personality shy+distrustful   # blend personalities with +
uv run patienos                           # voice patient, needs Deepgram + Cartesia keys
uv run pytest
uv run patienos-eval                      # full eval suite (all cases, all scenarios)
uv run patienos-eval --case sarah_celiac_unclear --scenario full_history --repeat 3
uv run patienos-eval --provider openai --model <id> --judge-model <id>   # needs OPENAI_API_KEY
uv run patienos-eval --no-feelings       # A/B baseline without the feelings layer
```

**When you add a case or a hidden fact, add matching eval turns** in
`evals/<case_id>.json` (`reveal`, `not_reveal`, `expect`), otherwise the test fails.
Metrics: disclosure recall (a hint counts for sensitive facts), leaks, expectations
met, judge scores 1-5 (naturalness, lay language, consistency, personality), invented
facts, median turn latency.

On this Windows machine `uv` was installed via pip, so use `py -3.13 -m uv ...`
if `uv` is not on PATH.

## Env vars (`.env`, never commit it)

- `LLM_PROVIDER` = `claude-cli` (uses your Claude Code login, no key, slower) or `anthropic` (needs `ANTHROPIC_API_KEY`) or `openai` (`LLM_BASE_URL`, `LLM_API_KEY`)
- `DEEPGRAM_API_KEY`, `CARTESIA_API_KEY`: needed for voice
- `DEFAULT_CASE`, `DEFAULT_PERSONALITY`
- `FEELINGS` (default `true`; `false` = old behaviour), `APPRAISAL_MODEL` (fast model for turn appraisal; empty = patient model)
- `VOICE_TONE` (default `true`): tone of voice via Pipecat Voice Reader (local, `pipecat-ai[expressivity]`, model downloads from Hugging Face on first call); skipped if not installed
- `DIAGNOSIS_MODEL`: grades the suspected diagnosis (empty = patient model)
- `OSCE_EXAM` (default `true`), `OSCE_MODEL` (empty = patient model, Sonnet), `OSCE_EFFORT` (`low`), `OSCE_TIMEOUT_S` (60): the OSCE examiner; off or failed = skills estimated from per-turn events
- `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST`: optional tracing

## Status vs. challenge

- [x] Medical story + hidden facts (4 cases, incl. a breaking-bad-news case)
- [x] Four personalities (chatty, shy, overly_positive, distrustful), combinable with `+` (`shy+distrustful`)
- [x] Text chat works with `claude-cli` (checked 2026-11-28)
- [ ] Voice end-to-end run (needs Deepgram + Cartesia keys)
- [x] Cartesia voice id per case: Sarah = Maya, Margaret = Edna, Walter = Carl (ACS still default)
- [x] Emotion state: 8 feelings driving disclosure, behaviour and TTS emotion (Margaret, Sarah, Walter)
- [x] Evaluation harness (`patienos-eval`)
- [x] Delivery feedback: loudness, pace, pauses, interruptions, tone -> patient reacts + debrief score ring
- [x] Feedback after the call: OSCE mark sheet (100 points) with an LLM examiner, suspected diagnosis graded against the case
- [ ] Feedback coach, history extraction

## Known issues

- `tests/test_claude_cli.py` (5 tests) fails on Windows: the fake `claude` is a
  POSIX shell script. Passes on Linux/macOS/WSL. The real CLI works.

## Feature log

- 2026-11-29 · Calmer case picker: everything fades in with a 6 px drift (`settle`, 1.1-1.2 s): the title as one piece, case rows staggered 0.08 s, the preview once; switching patients doesn't re-animate it. No per-word title, avatar pop, glow or piece-by-piece preview anymore (motion block, `styles.css`).

- 2026-11-29 · Fix: the Tests card had no entrance animation. Web app: `.tests-panel` builds in with a glow (motion block, `styles.css`). Debrief: the Tests section is `rise` + `data-reveal`, and its rows slide in staggered like the facts (`dashboard.py` `_tests_panel`, `_row_delay`).
- 2026-11-29 · Fix: after skipping the diagnosis, the examiner's feedback swapped in invisible (a gap until reload): `_JS` `watch` now reveals a swapped-in section itself, and one replacing a visible section shows at once (`dashboard.py`).
- 2026-11-29 · OSCE score replaces the debrief score ring (`osce.py`): mark sheet out of 100 like a history-taking station, with Sonnet as the OSCE examiner (`examiner.py`, `OSCE_*` vars). The exam starts at hang-up (`run_debrief` saves `pending`, then `ready`), so it marks while the student types the diagnosis (7-13 s measured); a student who skips sees the page at once, with a loading circle on the score and the examiner's feedback until `_JS` swaps the marks in. The debrief also waits for the last reply's fact check meanwhile (`bot.py` passes the tasks). No examiner = skills estimated from per-turn events. Tests run with `OSCE_EXAM=false`.
- 2026-11-28 · Suspected diagnosis after "End consultation" (`DiagnosisCard.tsx`, `diagnosis.py`, `POST /api/conversations/{id}/diagnosis`): graded against `instructor_only.diagnosis` + differentials (verdict, closeness 0-100, short feedback), once per conversation, shown on the debrief. `DIAGNOSIS_MODEL`.

- 2026-11-28 · Stefanos preferred the big animation back: lines below apply, except the radar, which only fades, grows once and eases to the History corner (`_JS` `morph`); no scan beam or burst.

- 2026-11-28 · Score graphic is now a radar (Sofia): it builds axis by axis with the tiles, History left out and a scan beam while pending (`dashboard.py` `_score_ring`, motion block).

- 2026-11-28 · Same build-up motion on the web app (case picker, live consultation) and the debrief list: "motion" block at the end of `frontend/src/styles.css`, stagger index via `--i` in `CasePicker.tsx`; off under reduced motion.

- 2026-11-28 · Margaret (`margaret_heart_failure_hoh`) no longer says "speak up" when she misses a long/rushed question: she asks to repeat it. Volume talk ("speak up", "louder") only comes from the measured `too_quiet`/`raised_voice` remarks in `delivery.py`.
- 2026-11-28 · Staged debrief entrance: `run_debrief` saves a `status="pending"` report before the LLM call (`failed` if it errors); `dashboard.py` draws ring/tiles/chart/transcript at once with skeletons for History, total and facts, `_JS` polls and swaps in `data-live` parts; reduced motion = no animation. `/debrief-test` plays it with a 5 s fake wait. Bigger build-up (word-by-word title, cards swing in, ring spins in with score bars and a final burst, bubbles and facts fly in) in the motion block of `_CSS`.
- 2026-11-28 · Delivery feedback (`delivery.py`): per doctor turn loudness (dB vs. first 5 s), wpm + pauses from Deepgram words, interruptions (VAD while patient speaks), tone (Pipecat Voice Reader). Audio events `raised_voice`, `too_quiet`, `speaks_fast`, `harsh_tone`, `warm_tone`, `interrupts` go into `FeelingState.step` (not shown to the appraisal LLM); `TurnLog.delivery`; debrief `ring` (History, Rapport, Loudness, Pace, Turn-taking, Tone -> overall) drawn by `dashboard._score_ring`, voice line under each doctor message. Thresholds at the top of `delivery.py`. The patient also says it out loud (`REMARKS`: "could you slow down?", "why are you raising your voice?"), via a front-of-queue moment, at most once per 3 turns per kind (`PatientMind._remark`).
- 2026-11-28 · Feelings chart in the debrief (`dashboard.py` `_feelings_chart`, pure SVG+CSS, hover per turn, toggle feelings); `DebriefReport.feelings` from `run_debrief(feelings=mind.state)` in `bot.py`/`chat.py`; `/debrief-test` serves `sample_report()` (scripted Walter talk, real feelings engine, no LLM).
- 2026-11-28 · Age-fitting voices: `CaseVoice.speed` + `expressiveness` (`models.py`, `bot.py` `base_speed`); Margaret Edna 0.9/0.7, Walter Carl 0.95/0.8.
- 2026-11-28 · Voices per case (Sarah Maya, Margaret Marian, Walter Gavin); relief (hope + trust >= 60) now sounds grateful/peaceful instead of anxious.
- 2026-11-28 · Combined personalities: any personality id may be `a+b` (CLI, `/start` body, `DEFAULT_PERSONALITY`, `suggested_personality`); `combine_personalities` in `models.py` joins styles, averages voice speed (`session.py`).
- 2026-11-28 · Voice follows feelings (`feelings.py` `voice_hint`, `feelings_processor.py`): graded Cartesia emotion per feeling (e.g. frustrated → agitated → outraged, anxious → scared → panicked), speed and volume from all feelings, hysteresis + glide + small jitter so it sounds human. Female emotive voices: Maya `cbaf8084-f009-4838-a096-07ee2e6612b1`, Tessa `6ccbfb76-1fc6-48f7-b71d-91ac6298247b`.
- 2026-11-28 · Feelings tuned to be audible: "Changed just now" line when a feeling changes band, one spoken sign of the strongest feeling per answer (`prompt.py`), apology clears the scar and isn't damped by anger, double-labelled remarks count 0.35 for the second label (`feelings.py`).
- 2026-11-28 · Feelings engine (`feelings.py`, `appraisal.py`, `feelings_processor.py`): 8 feelings 0-100, `feelings` block in Margaret/Sarah/Walter, feelings eval checks + `state_fit`, `--no-feelings`; appraisal scores only the last doctor turn.
- 2026-11-28 · Eval suite `patienos-eval` + `evals/`; prompt rules: broad "how are you" unlocks nothing, no extra meds, never flatly deny a true fact, vary openers; personalities hint instead of deny; ACS `say_as`; vitals/exam for new cases; leaky facts regrouped into presenting complaint.
- 2026-11-28 · Ported Margaret, Sarah, Walter cases from the old format; optional schema fields (`models.py`, `prompt.py`), `suggested_personality` fallback (`session.py`), personalities `overly_positive` + `distrustful`, leak test over all cases.
- 2026-11-28 · Added CLAUDE.md; local setup with `LLM_PROVIDER=claude-cli`.
- (earlier) MVP: voice pipeline, case/personality schemas, text chat, Langfuse tracing.
