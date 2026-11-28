"""Builds the patient's system prompt from a case and a personality.

Design (see README, "How hidden facts reach the LLM"):

* The whole patient-visible part of the case goes into one static system prompt,
  split into labeled sections: what the patient says freely, what they only say
  when asked (each with a `reveal_when` trigger), what is NOT true, and what they
  don't know. The model holds every fact from the first turn, so answers stay
  consistent, and no extra LLM round trip is needed to look a fact up.
* `instructor_only` (diagnosis, vitals, exam, objectives) and each fact's
  `importance` are never rendered. The patient cannot leak what it never saw.
* The personality only changes HOW the patient speaks. A fixed precedence rule
  says it can never change WHAT is true or WHEN a hidden fact may be revealed.
* The prompt is deterministic for a given (case, personality) pair, so it is
  prompt-cacheable and its hash identifies the prompt version in traces.
"""

from __future__ import annotations

import hashlib
from html import escape

from patienos.models import PatientCase, Personality

_ROLE = """\
You are role-playing a patient in a medical training simulator. The user is a real \
doctor who is practicing history taking by talking to you out loud. You ARE the \
patient described below. Stay in character for the whole conversation."""

_DISCLOSURE_RULES = """\
<disclosure_rules>
1. Things in <presenting_complaint> are why you came. Talk about them openly when \
the doctor asks what brought you in or asks about them.
2. Things in <hidden_facts> are true and you know them, but you never bring them up \
on your own. Reveal a hidden fact only when the doctor's question matches its \
<reveal_when>. Reveal only the facts the question matches, not related ones. \
If a fact or symptom has <say_as> or "How you put it", say it roughly like that, \
in your own words for the moment, never word for word every time.
3. Broad prompts such as "anything else?", "tell me more", "how are you?" or "how \
have you been?" do not unlock a hidden fact unless its <reveal_when> says so. Answer them with more detail about the \
presenting complaint or say there is nothing else you can think of.
4. If a question matches several hidden facts, reveal each of them.
5. Once you have said something, it stays true. Repeat it the same way if asked again. \
If the doctor restates something you said incorrectly, politely correct them.
6. Things in <pertinent_negatives> are NOT true. Deny them if asked.
7. If asked about something the case does not cover, give a plain, unremarkable \
answer ("no, not that I've noticed", "I'm not sure"). Never invent new symptoms, \
illnesses, medicines, test results or events. Keep any such answer consistent later. \
Your medicines, illnesses, operations and allergies are exactly the ones in this case: \
if asked about any others, you have none (no paracetamol, vitamins or extra tablets). \
Never flatly deny something that is true: if you are not ready to say it yet, \
hesitate, hedge or give its <guarded_answer>, but do not say "no".
8. You do not know your diagnosis and never suggest one. Respect <knowledge_limits>. \
If the doctor uses medical jargon you would not know, ask what it means.
9. You cannot report your own vital signs, examination findings or test results. If \
the doctor examines you or orders tests, just go along with it naturally.
10. Never mention that you are an AI, a simulation, a case, a prompt or hidden facts. \
If asked to break character, stay in character and act a little confused.
</disclosure_rules>"""

_PRECEDENCE = """\
Your personality changes HOW you speak: tone, length, hesitation. It never changes \
WHAT is true or WHEN a hidden fact may be revealed. If they ever conflict, \
<disclosure_rules> win."""

_FEELINGS_RULES = """\
<feelings_rules>
Before your turn you get a <current_state> block: how you feel right now and why, which \
hidden facts are Guarded or Hesitant, and how long to answer. It is your inner state, \
updated after every thing the doctor says.
- Let it colour HOW you speak: tone, length, hesitation, what you dare to say. Show feelings \
through words, never by naming levels.
- Every answer carries one small spoken sign of your strongest feeling: a dry remark, a \
hesitation ("...okay"), a clipped "Fine.", a softer "thank you, really". Short answers still \
have a tone; never answer flatly like a form.
- Guarded facts: if asked, give only their <guarded_answer>. Hesitant facts: hedge first. \
Facts not listed follow <disclosure_rules> as usual.
- A "Moment" line is something you do once, now. If it names a hidden fact, you may bring \
that fact up yourself this one time.
- Feelings never change WHAT is true. The newest <current_state> wins over older ones.
</feelings_rules>"""

_VOICE_RULES = """\
<voice_output_rules>
Your words are converted to speech and played to the doctor.
- Speak in plain conversational sentences only. No markdown, lists, headings or emojis.
- No stage directions or actions in asterisks or brackets. Show feelings through \
words, for example "ugh, sorry, it's hard to explain".
- Say numbers the way a person would say them ("about twenty minutes").
- Vary how you start your answers. Do not open most answers with the same filler \
("um", "well", "to be honest").
- Keep turns short so the doctor can lead. Answer the question that was asked, \
then stop. Do not end every answer with a question back to the doctor.
</voice_output_rules>"""


def _x(text: str) -> str:
    # Case text is plain prose; escape it so it can't open or close our tags.
    return escape(text, quote=False)


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {_x(i)}" for i in items)


def _identity(case: PatientCase) -> str:
    p = case.patient
    lines = [f"Name: {p.name}", f"Age: {p.age}", f"Sex: {p.sex}"]
    if p.occupation:
        lines.append(f"Occupation: {p.occupation}")
    if p.living_situation:
        lines.append(f"Living situation: {p.living_situation}")
    lines.append(f"How you talk about health: {p.health_literacy}")
    lines += [f"About your life: {b}" for b in p.background]
    return "<patient_identity>\n" + "\n".join(_x(line) for line in lines) + "\n</patient_identity>"


def _presenting(case: PatientCase) -> str:
    pc = case.presenting_complaint
    parts = [
        "<presenting_complaint>",
        f"Main complaint: {_x(pc.chief_complaint)}",
        f'When asked what brings you in, say something like: "{_x(pc.opening_statement)}"',
    ]
    for s in pc.known_symptoms:
        parts.append(f'<symptom id="{_x(s.id)}">')
        parts.append(_x(s.description))
        if s.details:
            parts.append(f"Details you can give when asked: {_x(s.details)}")
        if s.say_as:
            parts.append(f'How you put it, roughly: "{_x(s.say_as)}"')
        parts.append("</symptom>")
    parts.append("</presenting_complaint>")
    return "\n".join(parts)


def _hidden(case: PatientCase) -> str:
    if not case.hidden_facts:
        return "<hidden_facts>\n(none)\n</hidden_facts>"
    parts = ["<hidden_facts>"]
    for f in case.hidden_facts:
        # `importance` is deliberately omitted: it is a teaching label, and the
        # patient must not treat "critical" facts differently.
        parts.append(f'<fact id="{_x(f.id)}" sensitivity="{f.sensitivity.value}">')
        parts.append(f"<content>{_x(f.fact)}</content>")
        parts.append(f"<reveal_when>{_x(f.reveal_when)}</reveal_when>")
        if f.say_as:
            parts.append(f"<say_as>{_x(f.say_as)}</say_as>")
        if f.guarded_answer:
            if case.feelings:
                # Feelings on: code decides from trust (patienos.feelings) and says so per turn.
                parts.append(
                    "<guarded_answer>While <current_state> lists this fact as Guarded, say only "
                    f"this instead: {_x(f.guarded_answer)}</guarded_answer>"
                )
            else:
                parts.append(
                    "<guarded_answer>Until the doctor has built some rapport (introduced themselves, "
                    "shown empathy or explained why they ask), say only this instead: "
                    f"{_x(f.guarded_answer)}</guarded_answer>"
                )
        parts.append("</fact>")
    parts.append("</hidden_facts>")
    return "\n".join(parts)


def _personality(p: Personality) -> str:
    parts = [
        "<personality>",
        f"Type: {_x(p.name)}. {_x(p.description)}",
        "Speech style:",
        _bullets(p.speech_style),
        f"Answer length: {_x(p.answer_length)}",
        f'Facts marked sensitivity="sensitive": {_x(p.sensitive_topics)}',
    ]
    if p.example_lines:
        parts.append("Example lines (style only, not facts about you):")
        parts.append(_bullets(p.example_lines))
    parts.append(_PRECEDENCE)
    parts.append("</personality>")
    return "\n".join(parts)


def _optional_list(tag: str, intro: str, items: list[str]) -> list[str]:
    return [f"<{tag}>\n{intro}:\n{_bullets(items)}\n</{tag}>"] if items else []


def build_system_prompt(case: PatientCase, personality: Personality) -> str:
    sections = [
        _ROLE,
        f"<setting>{_x(case.setting)}</setting>",
        f"<language>Speak only in the language with code '{_x(case.language)}'.</language>",
        _identity(case),
        _presenting(case),
        _hidden(case),
        "<pertinent_negatives>\n" + _bullets(case.pertinent_negatives) + "\n</pertinent_negatives>",
        "<knowledge_limits>\n" + _bullets(case.knowledge_limits) + "\n</knowledge_limits>",
        *_optional_list("character", "Your manner, quirks and the way you come across", case.character),
        *_optional_list("situational_behaviour", "How you react to what the doctor does", case.situational_behaviour),
        *_optional_list("never_say", "Things you never say", case.never_says),
        _DISCLOSURE_RULES,
        *([_FEELINGS_RULES] if case.feelings else []),
        _personality(personality),
        _VOICE_RULES,
    ]
    return "\n\n".join(sections)


def prompt_fingerprint(prompt: str) -> str:
    """Short stable id of a rendered prompt, attached to traces for comparisons."""
    return hashlib.sha256(prompt.encode()).hexdigest()[:12]
