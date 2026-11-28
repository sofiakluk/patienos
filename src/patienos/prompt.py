"""Renders the prompts in `prompts/` (Jinja templates) for the LLM.

Design of the patient prompt (see README, "How hidden facts reach the LLM"):

* The whole patient-visible part of the case goes into one static system prompt,
  split into labeled sections: what the patient says freely, what they only say
  when asked (each with a `reveal_when` trigger), what is NOT true, and what they
  don't know. The model holds every fact from the first turn, so answers stay
  consistent, and no extra LLM round trip is needed to look a fact up.
* `instructor_only` (diagnosis, vitals, exam, objectives) and each fact's
  `importance` are never rendered. The patient cannot leak what it never saw.
* The personality only changes HOW the patient speaks. A fixed precedence rule
  says it can never change WHAT is true or WHEN a hidden fact may be revealed.
* Persona axes (language proficiency, history recall; `data/persona/`) add a
  `<persona>` section. With low recall, facts tagged `recall: detail` are given in
  their vague version, with the full detail only for when the doctor helps.
* The prompt is deterministic for a given (case, personality, persona), so it is
  prompt-cacheable and its hash identifies the prompt version in traces.
"""

from __future__ import annotations

import hashlib
from html import escape
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from patienos.models import PatientCase, PersonaLevel, Personality

_env = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "prompts"),
    # Every {{ value }} is escaped (& < > only, quotes stay readable), so text
    # from cases, personalities or the dialogue can't open or close our tags.
    finalize=lambda value: escape(str(value), quote=False),
    trim_blocks=True,
    lstrip_blocks=True,
    undefined=StrictUndefined,  # a typo in a template fails instead of rendering ""
    autoescape=False,
)


def render(template: str, **values) -> str:
    return _env.get_template(template).render(**values)


def build_system_prompt(
    case: PatientCase, personality: Personality, persona: dict[str, PersonaLevel] | None = None
) -> str:
    """`persona` maps axis id -> chosen level (see `models.resolve_persona`); empty = no axes."""
    return render("patient_system.j2", case=case, personality=personality, persona=persona or {})


def prompt_fingerprint(prompt: str) -> str:
    """Short stable id of a rendered prompt, attached to traces for comparisons."""
    return hashlib.sha256(prompt.encode()).hexdigest()[:12]
