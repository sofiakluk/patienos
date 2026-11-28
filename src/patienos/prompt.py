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
* The prompt is deterministic for a given (case, personality) pair, so it is
  prompt-cacheable and its hash identifies the prompt version in traces.
"""

from __future__ import annotations

import hashlib
from html import escape
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from patienos.models import PatientCase, Personality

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

# Compiled once, at import: a running server keeps the templates that match its
# code even if the files are edited later (Jinja would otherwise reload them, and
# a template expecting new variables breaks the old code). A broken template
# also fails at startup, not mid-consultation. Restart to pick up edits.
_TEMPLATES = {name: _env.get_template(name) for name in _env.list_templates()}


def render(template: str, **values) -> str:
    return _TEMPLATES[template].render(**values)


def build_system_prompt(case: PatientCase, personality: Personality) -> str:
    return render("patient_system.j2", case=case, personality=personality)


def prompt_fingerprint(prompt: str) -> str:
    """Short stable id of a rendered prompt, attached to traces for comparisons."""
    return hashlib.sha256(prompt.encode()).hexdigest()[:12]
