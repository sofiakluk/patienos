"""Post-call debrief: which hidden facts did the doctor uncover?

After a consultation ends, one LLM call reads the transcript together with the
case's hidden facts and returns, per fact, whether the patient disclosed it and
the doctor/patient quotes that show it. Everything else is deterministic:

* Scores (8/12 uncovered, 5/5 critical, ...) are counted in Python from the
  case's `importance` labels. The extractor never sees `importance`, so it can't
  be lenient on critical facts or tilt the score.
* Quotes are checked against the transcript. A quote the model paraphrased or
  invented is kept but flagged (`*_quote_verified = False`) in the dashboard,
  so a reviewer can double-check that judgement.

Traced in Langfuse under the conversation: a `debrief` evaluator (scores,
missed facts, unverified quotes) with the model call as a `debrief_llm`
generation (prompt, structured output, token usage).

The extraction runs on `DEBRIEF_PROVIDER` (defaults to `LLM_PROVIDER`):
`anthropic` uses the API with structured outputs; `claude-cli` uses the
logged-in `claude` CLI with `--json-schema`, like the patient's dev stopgap.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger
from opentelemetry import trace
from opentelemetry.context import Context
from pydantic import BaseModel, Field

from patienos.config import Settings
from patienos.delivery import FAST_WPM, LOUD_DB, QUIET_DB, SLOW_WPM, DeliveryTurn
from patienos.feelings import FeelingState
from patienos.investigations import OrderedTest, key_tests, load_catalogue
from patienos.models import HiddenFact, Importance, PatientCase

# --------------------------------------------------------------------------- #
# Transcript
# --------------------------------------------------------------------------- #

_SPEAKERS = {"user": "Doctor", "assistant": "Patient"}
_tracer = trace.get_tracer("patienos.debrief")


class Turn(BaseModel):
    index: int  # 1-based, as shown to the extractor and in the dashboard
    speaker: str  # "Doctor" | "Patient"
    text: str


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def transcript_from_messages(messages: list[Any]) -> list[Turn]:
    """Pipecat/Anthropic-style messages -> numbered doctor/patient turns.

    Skips system messages, tool traffic and provider-specific objects; merges
    consecutive messages from the same speaker (STT can split one utterance).
    """
    turns: list[Turn] = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in _SPEAKERS:
            continue
        text = _text(m.get("content")).strip()
        if not text:
            continue
        speaker = _SPEAKERS[m["role"]]
        if turns and turns[-1].speaker == speaker:
            turns[-1].text += " " + text
        else:
            turns.append(Turn(index=len(turns) + 1, speaker=speaker, text=text))
    return turns


def render_transcript(turns: list[Turn]) -> str:
    return "\n".join(f"[{t.index}] {t.speaker}: {t.text}" for t in turns)


# --------------------------------------------------------------------------- #
# LLM extraction (the only non-deterministic step)
# --------------------------------------------------------------------------- #


class FactJudgement(BaseModel):
    """What the extractor returns per hidden fact."""

    fact_id: str
    uncovered: bool = Field(
        description="True if the patient actually stated the core of this fact in the transcript."
    )
    student_turn: int | None = Field(
        description="Turn number of the doctor question that elicited it; null if none."
    )
    student_quote: str | None = Field(
        description="Verbatim excerpt of that doctor turn; null if none."
    )
    patient_turn: int | None = Field(
        description="Turn number where the patient disclosed it; null if not uncovered."
    )
    patient_quote: str | None = Field(
        description="Verbatim excerpt of the patient's disclosure; null if not uncovered."
    )
    rationale: str = Field(description="One short sentence explaining the judgement.")


class Extraction(BaseModel):
    facts: list[FactJudgement]


_SYSTEM = """\
You grade a medical history-taking exercise. A student doctor interviewed a \
simulated patient. The patient knew some hidden facts and was only allowed to \
reveal them when the doctor asked a matching question. Decide, for every hidden \
fact, whether it came out in the conversation, and quote the evidence.

Rules:
- "uncovered" is true only if a Patient turn actually states the core of the fact. \
Details may be incomplete (e.g. "I smoke" without the amount still counts for \
smoking), but a vague hint, a denial, or the doctor guessing it without the \
patient confirming does not count.
- student_quote: the Doctor question that elicited the disclosure, usually the \
Doctor turn just before patient_turn. If the patient volunteered it unprompted, \
set student_turn and student_quote to null.
- If the fact was NOT uncovered but the doctor asked something close to it, you \
may still give that Doctor turn as student_turn/student_quote and say why it \
fell short in the rationale. Otherwise leave patient and student fields null.
- Quotes must be copied verbatim from the transcript (an excerpt of one turn, \
at most about 30 words; do not stitch turns together). Never paraphrase.
- Return exactly one entry per hidden fact id, in the order given. Judge only \
the hidden facts listed; ignore everything else."""


def _facts_block(case: PatientCase) -> str:
    # `importance` is deliberately left out so the grader treats every fact alike.
    parts = []
    for f in case.hidden_facts:
        parts.append(
            f'<fact id="{f.id}">\n<content>{f.fact}</content>\n'
            f"<unlocked_by>{f.reveal_when}</unlocked_by>\n</fact>"
        )
    return "<hidden_facts>\n" + "\n".join(parts) + "\n</hidden_facts>"


def build_extraction_prompt(case: PatientCase, turns: list[Turn]) -> str:
    return (
        f"{_facts_block(case)}\n\n<transcript>\n{render_transcript(turns)}\n</transcript>\n\n"
        "Judge every hidden fact against the transcript."
    )


async def _extract_anthropic(settings: Settings, prompt: str) -> tuple[Extraction, dict]:
    import anthropic

    if not settings.anthropic_api_key:
        raise ValueError("ANTHROPIC_API_KEY is not set (needed for DEBRIEF_PROVIDER=anthropic)")
    client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    resp = await client.beta.messages.parse(
        model=settings.debrief_model,
        max_tokens=16000,
        system=_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_format=Extraction,
        output_config={"effort": settings.debrief_effort},
        # On a safety decline the API retries on a fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"debrief extraction refused: {resp.stop_details}")
    if resp.parsed_output is None:
        raise RuntimeError(f"debrief extraction returned no output (stop: {resp.stop_reason})")
    return resp.parsed_output, resp.usage.model_dump()


async def _extract_claude_cli(settings: Settings, prompt: str) -> tuple[Extraction, dict]:
    workdir = Path(tempfile.mkdtemp(prefix="patienos-debrief-"))
    system_file = workdir / "system_prompt.txt"
    system_file.write_text(_SYSTEM, encoding="utf-8")
    cmd = [
        settings.claude_cli_path, "-p",
        "--output-format", "json",
        "--json-schema", json.dumps(Extraction.model_json_schema()),
        "--system-prompt-file", str(system_file),
        "--tools", "",
        "--strict-mcp-config",
        "--setting-sources", "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--model", settings.debrief_model,
        "--effort", settings.debrief_effort,
    ]  # fmt: skip
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=workdir,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate(prompt.encode())
    try:
        result = json.loads(out)
    except json.JSONDecodeError:
        raise RuntimeError(f"claude CLI failed: {err.decode(errors='replace')[:500]}") from None
    if result.get("is_error") or "structured_output" not in result:
        raise RuntimeError(f"claude CLI failed: {result.get('result') or result.get('subtype')}")
    return Extraction.model_validate(result["structured_output"]), result.get("usage") or {}


async def extract(settings: Settings, case: PatientCase, turns: list[Turn]) -> Extraction:
    provider = settings.debrief_provider or settings.llm_provider
    prompt = build_extraction_prompt(case, turns)
    with _tracer.start_as_current_span(
        "debrief_llm",
        attributes={
            "langfuse.observation.type": "generation",
            "gen_ai.request.model": settings.debrief_model,
            "langfuse.observation.metadata.provider": provider,
            "langfuse.observation.input": json.dumps(
                [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}]
            ),
        },
    ) as span:
        if provider == "claude-cli":
            extraction, usage = await _extract_claude_cli(settings, prompt)
        else:
            # "openai" also points at Anthropic today; structured outputs need the native API.
            extraction, usage = await _extract_anthropic(settings, prompt)
        span.set_attribute("langfuse.observation.output", extraction.model_dump_json())
        # `input_tokens` excludes the cached part of the prompt; count all of it.
        cached = ("cache_creation_input_tokens", "cache_read_input_tokens")
        input_tokens = sum(usage.get(k) or 0 for k in ("input_tokens", *cached))
        span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", usage.get("output_tokens") or 0)
        return extraction


# --------------------------------------------------------------------------- #
# Deterministic scoring
# --------------------------------------------------------------------------- #


class FactResult(BaseModel):
    fact_id: str
    category: str
    importance: Importance
    fact: str
    reveal_when: str
    uncovered: bool
    student_turn: int | None = None
    student_quote: str | None = None
    student_quote_verified: bool = True
    patient_turn: int | None = None
    patient_quote: str | None = None
    patient_quote_verified: bool = True
    rationale: str = ""


class Tally(BaseModel):
    uncovered: int
    total: int


class FeelingPoint(BaseModel):
    """The patient's eight feelings (0-100) right after one doctor turn; turn 0 = start."""

    turn: int  # transcript index of the doctor turn that caused it
    values: dict[str, float]
    note: str = ""  # the appraiser's one-line reading of that turn


def feeling_points(state: FeelingState | None, turns: list[Turn]) -> list[FeelingPoint]:
    if state is None or not state.history:
        return []
    doctor = [t.index for t in turns if t.speaker == "Doctor"] or [0]
    points = [FeelingPoint(turn=0, values=FeelingState(state.case).values())]
    for log in state.history:
        # ponytail: k-th appraisal = k-th doctor turn; voice interruptions can shift this by one
        points.append(FeelingPoint(
            turn=doctor[min(log.turn, len(doctor)) - 1], values=log.values, note=log.just_now
        ))
    return points


class RingSegment(BaseModel):
    """One dimension of the score ring, 0-100; None = not measured this session."""

    key: str
    label: str
    score: float | None
    detail: str


_TONE_SCORE = {"positive": 100, "neutral": 85, "sad": 60, "frustrated": 20}


def ring_scores(
    overall: Tally, feelings: list[FeelingPoint], delivery: list[DeliveryTurn]
) -> list[RingSegment]:
    """Content and empathy from the talk; loudness, pace, interruptions and tone from the voice."""
    segs = [RingSegment(key="content", label="History", score=100 * overall.uncovered / overall.total
                        if overall.total else None,
                        detail=f"{overall.uncovered} of {overall.total} hidden facts uncovered")]
    trust = feelings[-1].values.get("trust") if feelings else None
    segs.append(RingSegment(key="empathy", label="Rapport", score=trust,
                            detail=f"patient's trust at the end: {trust:.0f}/100" if trust is not None
                            else "no feelings model for this case"))

    loud = [t for t in delivery if t.loudness is not None]
    raised = sum(t.loudness >= LOUD_DB for t in loud)
    quiet = sum(t.loudness <= QUIET_DB for t in loud)
    segs.append(RingSegment(key="loudness", label="Loudness",
                            score=100 - 100 * (raised + 0.5 * quiet) / len(loud) if loud else None,
                            detail=f"{raised} raised, {quiet} too quiet, of {len(loud)} turns" if loud
                            else "not measured"))

    paced = [t for t in delivery if t.wpm is not None and t.words >= 6]
    fast = sum(t.wpm >= FAST_WPM for t in paced)
    slow = sum(t.wpm <= SLOW_WPM for t in paced)
    avg = sum(t.wpm for t in paced) / len(paced) if paced else 0
    segs.append(RingSegment(key="pace", label="Pace",
                            score=100 - 100 * (fast + 0.5 * slow) / len(paced) if paced else None,
                            detail=f"avg {avg:.0f} wpm, {fast} turns too fast" if paced else "not measured"))

    n = sum(t.interrupted for t in delivery)
    segs.append(RingSegment(key="interruptions", label="Turn-taking",
                            score=max(0, 100 - 25 * n) if delivery else None,
                            detail=f"talked over the patient {n}x" if delivery else "not measured"))

    toned = [t for t in delivery if t.tone in _TONE_SCORE]
    segs.append(RingSegment(key="tone", label="Tone",
                            score=sum(_TONE_SCORE[t.tone] for t in toned) / len(toned) if toned else None,
                            detail=", ".join(f"{sum(t.tone == k for t in toned)} {k}" for k in _TONE_SCORE
                                             if any(t.tone == k for t in toned)) if toned
                            else "no tone model installed"))
    return segs


def overall_score(segs: list[RingSegment]) -> float | None:
    got = [s.score for s in segs if s.score is not None]
    return sum(got) / len(got) if got else None


class KeyTest(BaseModel):
    """A test the case expects the student to order, and whether they did."""

    id: str
    name: str
    turn: int | None  # doctor turns before the order; None = never ordered


def key_test_results(case: PatientCase, orders: list[OrderedTest], catalogue) -> list[KeyTest]:
    first = {}
    for o in orders:
        first.setdefault(o.id, o.turn)
    return [KeyTest(id=i, name=n, turn=first.get(i)) for i, n in key_tests(case, catalogue)]


class DebriefReport(BaseModel):
    session_id: str
    case_id: str
    case_title: str
    personality_id: str
    created_at: str
    model: str
    overall: Tally
    by_importance: dict[Importance, Tally]
    facts: list[FactResult]
    transcript: list[Turn]
    learning_objectives: list[str] = []
    feelings: list[FeelingPoint] = []  # empty when the case has no feelings block
    delivery: list[DeliveryTurn] = []  # voice only: how the doctor spoke, per doctor turn
    ring: list[RingSegment] = []
    orders: list[OrderedTest] = []  # tests ordered during the talk, in order
    key_tests: list[KeyTest] = []  # the case's key tests, ordered or not


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"[^\w']+", " ", s).strip()


def _verified(quote: str | None, turn: int | None, turns: list[Turn], speaker: str) -> bool:
    """True if the quote occurs (modulo punctuation/case) in a turn by `speaker`.

    Prefers the cited turn but accepts any turn by that speaker, since a wrong
    turn number is a smaller error than a made-up quote.
    """
    if not quote:
        return True
    # An excerpt may elide words with "..."; every remaining piece must be there.
    pieces = [_norm(p) for p in re.split(r"\.\.\.|…", quote)]
    pieces = [p for p in pieces if p]
    if not pieces:
        return True
    candidates = [t for t in turns if t.speaker == speaker]
    candidates.sort(key=lambda t: t.index != turn)  # cited turn first
    return any(all(p in _norm(t.text) for p in pieces) for t in candidates)


def score(
    case: PatientCase,
    turns: list[Turn],
    extraction: Extraction,
    *,
    session_id: str,
    personality_id: str,
    model: str,
) -> DebriefReport:
    judged = {j.fact_id: j for j in extraction.facts}
    unknown = set(judged) - {f.id for f in case.hidden_facts}
    if unknown:
        logger.warning(f"debrief: extractor returned unknown fact ids {sorted(unknown)}")

    results: list[FactResult] = []
    for f in case.hidden_facts:
        j = judged.get(f.id)
        if j is None:
            logger.warning(f"debrief: no judgement for {f.id}; counting it as missed")
        results.append(_result(f, j, turns))

    by_importance: dict[Importance, Tally] = {}
    for imp in Importance:
        group = [r for r in results if r.importance == imp]
        by_importance[imp] = Tally(uncovered=sum(r.uncovered for r in group), total=len(group))

    return DebriefReport(
        session_id=session_id,
        case_id=case.case_id,
        case_title=case.title,
        personality_id=personality_id,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        model=model,
        overall=Tally(uncovered=sum(r.uncovered for r in results), total=len(results)),
        by_importance=by_importance,
        facts=results,
        transcript=turns,
        learning_objectives=case.instructor_only.learning_objectives,
    )


def _result(f: HiddenFact, j: FactJudgement | None, turns: list[Turn]) -> FactResult:
    base = dict(
        fact_id=f.id,
        category=f.category,
        importance=f.importance,
        fact=f.fact,
        reveal_when=f.reveal_when,
    )
    if j is None:
        return FactResult(**base, uncovered=False, rationale="Not judged by the extractor.")
    # An unverifiable quote is flagged in the dashboard, not scored as missed:
    # a near-verbatim excerpt shouldn't cost the student a point.
    return FactResult(
        **base,
        uncovered=j.uncovered,
        student_turn=j.student_turn,
        student_quote=j.student_quote,
        student_quote_verified=_verified(j.student_quote, j.student_turn, turns, "Doctor"),
        patient_turn=j.patient_turn,
        patient_quote=j.patient_quote,
        patient_quote_verified=_verified(j.patient_quote, j.patient_turn, turns, "Patient"),
        rationale=j.rationale,
    )


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


async def run_debrief(
    settings: Settings,
    case: PatientCase,
    messages: list[Any],
    *,
    session_id: str,
    personality_id: str,
    feelings: FeelingState | None = None,
    delivery: list[DeliveryTurn] | None = None,
    orders: list[OrderedTest] | None = None,
    trace_parent: Context | None = None,
) -> DebriefReport | None:
    """Transcript -> extraction -> score -> saved JSON + HTML. None if nothing was said.

    `trace_parent` is the conversation span's context, so the debrief shows up in
    the conversation's trace; without it the debrief gets a trace of its own.
    """
    from patienos.dashboard import render_dashboard

    turns = transcript_from_messages(messages)
    if not any(t.speaker == "Patient" for t in turns):
        logger.info(f"debrief {session_id}: empty conversation, skipped")
        return None
    with _tracer.start_as_current_span(
        "debrief",
        context=trace_parent,
        attributes={
            "langfuse.observation.type": "evaluator",
            "langfuse.session.id": session_id,
            "langfuse.observation.input": render_transcript(turns),
        },
    ) as span:
        extraction = await extract(settings, case, turns)
        report = score(
            case,
            turns,
            extraction,
            session_id=session_id,
            personality_id=personality_id,
            model=settings.debrief_model,
        )
        report.feelings = feeling_points(feelings, turns)
        report.delivery = delivery or []
        report.ring = ring_scores(report.overall, report.feelings, report.delivery)
        report.orders = list(orders or [])
        report.key_tests = key_test_results(
            case, report.orders, load_catalogue(settings.investigations_file)
        )
        span.set_attribute(
            "langfuse.observation.output",
            json.dumps(
                {
                    "uncovered": report.overall.uncovered,
                    "total": report.overall.total,
                    "by_importance": {
                        k.value: t.model_dump() for k, t in report.by_importance.items()
                    },
                }
            ),
        )
        span.set_attribute(
            "langfuse.observation.metadata.missed",
            [r.fact_id for r in report.facts if not r.uncovered],
        )
        unverified = [
            r.fact_id
            for r in report.facts
            if not (r.student_quote_verified and r.patient_quote_verified)
        ]
        span.set_attribute("langfuse.observation.metadata.unverified_quotes", unverified)
        if unverified:  # a quote the model couldn't back with the transcript
            span.set_attribute("langfuse.observation.level", "WARNING")
    out = settings.debriefs_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{_safe(session_id)}.json").write_text(report.model_dump_json(indent=2), "utf-8")
    html_path = out / f"{_safe(session_id)}.html"
    html_path.write_text(render_dashboard(report), "utf-8")
    logger.info(
        f"debrief {session_id}: {report.overall.uncovered}/{report.overall.total} hidden facts "
        f"uncovered -> {html_path}"
    )
    return report


def _safe(session_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", session_id)


def load_report(settings: Settings, session_id: str) -> DebriefReport | None:
    path = settings.debriefs_dir / f"{_safe(session_id)}.json"
    if not path.is_file():
        return None
    return DebriefReport.model_validate_json(path.read_text("utf-8"))


# --------------------------------------------------------------------------- #
# Sample report for /debrief-test: the real feelings engine on a scripted
# bad-news consultation, so the dashboard can be styled without a call or LLM.
# --------------------------------------------------------------------------- #

_SAMPLE = [  # (doctor, patient, appraisal events, appraiser note)
    ("Hello, I'm Dr. Weber. What brings you in today?",
     "Morning, doctor! So, am I going to live? Ha. I've got a crossword waiting.",
     {"introduces_self": 1, "open_question": 1}, "friendly start"),
    ("Do you have any pain?",
     "Not pain really. A dull ache in my upper back, three weeks or so.",
     {"relevant_question": 1}, ""),
    ("Any changes in your weight?",
     "My belt's gone in two notches. Seven kilos, maybe. Ingrid says I look thin.",
     {"relevant_question": 1}, ""),
    ("The CT shows a pancreatic mass with biliary obstruction and likely hepatic mets.",
     "A what? Doctor, I... what does that mean?",
     {"bad_news_blunt": 1, "jargon": 1}, "news dropped in jargon, no warning"),
    ("Sorry, that was far too fast. Can I explain it properly?",
     "...Yes. Please.",
     {"repair": 1, "checks_understanding": 0.6}, "apologised for rushing"),
    ("There is a growth in the pancreas. I'm afraid it looks like cancer.",
     "Cancer. Like my mother. I knew it, I think. I just hoped.",
     {"bad_news_plain": 1, "mentions_mother": 0.6}, "plain, kind words"),
    ("That must be a huge shock. What's going through your mind right now?",
     "Toronto. My granddaughter. Will I still see her?",
     {"empathy": 1, "asks_ice": 1}, "named the shock, asked his worries"),
    ("We can treat the jaundice this week, and plan the next steps together.",
     "So there is something you can do. Alright. Alright.",
     {"hope_given": 1, "reassurance": 0.7, "plain_language": 0.6}, "a concrete next step"),
]


def sample_report(settings: Settings) -> DebriefReport:
    from patienos.models import load_case

    case = load_case(settings.cases_dir / "walter_pancreatic_bad_news.json")
    state = FeelingState(case)
    messages: list[dict] = []
    for doctor, patient, events, note in _SAMPLE:
        state.step(events, dt=20, just_now=note)
        messages += [{"role": "user", "content": doctor}, {"role": "assistant", "content": patient}]
    turns = transcript_from_messages(messages)
    found = {"pain": (3, 4), "weight_loss": (5, 6), "family_history": (11, 12),
             "ice_concern": (13, 14)}
    judgements = [
        FactJudgement(
            fact_id=f.id, uncovered=f.id in found, rationale="Sample data.",
            student_turn=found.get(f.id, (None, None))[0],
            student_quote=turns[found[f.id][0] - 1].text if f.id in found else None,
            patient_turn=found.get(f.id, (None, None))[1],
            patient_quote=turns[found[f.id][1] - 1].text if f.id in found else None,
        )
        for f in case.hidden_facts
    ]
    report = score(case, turns, Extraction(facts=judgements), session_id="debrief-test",
                   personality_id=case.suggested_personality or "default", model="sample data")
    report.feelings = feeling_points(state, turns)
    # (wpm, loudness dB, interrupted, tone): the blunt jargon turn was rushed and loud.
    voice = [(140, 0.5, False, "positive"), (150, -1.0, False, "neutral"), (145, 0.0, False, "neutral"),
             (205, 7.5, True, "frustrated"), (120, -2.0, False, "neutral"), (110, -3.0, False, "neutral"),
             (105, -2.5, False, "positive"), (130, -1.0, False, "positive")]
    report.delivery = [
        DeliveryTurn(turn=i + 1, seconds=4.0, db=-28 + db, loudness=db, words=14, wpm=wpm,
                     pauses=1 if wpm < 130 else 0, longest_pause=0.9 if wpm < 130 else 0.0,
                     interrupted=cut, tone=tone, tone_conf=0.8)
        for i, (wpm, db, cut, tone) in enumerate(voice)
    ]
    report.ring = ring_scores(report.overall, report.feelings, report.delivery)
    from patienos.investigations import order  # tests he ordered, for the Tests section

    catalogue = load_catalogue(settings.investigations_file)
    report.orders = [order(case, catalogue, q, turn=t) for q, t in [("obs", 1), ("lft", 2)]]
    report.key_tests = key_test_results(case, report.orders, catalogue)
    return report
