"""Persona axes: language proficiency and medical history recall (no network)."""

import itertools
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from patienos.api import router
from patienos.config import Settings, get_settings
from patienos.facts import case_facts
from patienos.models import (
    HiddenFact,
    Recall,
    load_case,
    load_persona_axes,
    load_personality,
    resolve,
    resolve_persona,
)
from patienos.prompt import build_system_prompt, render
from patienos.session import persona_ids, session_from_body
from patienos.store import ConversationStore
from patienos.tracing import session_attributes


@pytest.fixture
def settings():
    return Settings(_env_file=None, anthropic_api_key="test")


@pytest.fixture
def api(settings):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def _axes():
    return load_persona_axes(get_settings().persona_dir)


def _case():
    return load_case(get_settings().cases_dir / "acs_chest_pain_template.json")


def _prompt(**choice):
    s = get_settings()
    personality = load_personality(resolve(s.personalities_dir, "chatty"))
    return build_system_prompt(_case(), personality, resolve_persona(_axes(), choice))


def test_axes_have_the_patientsim_levels():
    axes = {a.axis_id: a for a in _axes()}
    assert [lv.id for lv in axes["language"].levels] == ["basic", "intermediate", "advanced"]
    assert [lv.id for lv in axes["recall"].levels] == ["low", "high"]
    assert (axes["language"].default, axes["recall"].default) == ("advanced", "high")
    assert [lv.id for lv in axes["recall"].levels if lv.forgets_details] == ["low"]


def test_resolve_persona_fills_defaults_and_rejects_unknown_ids():
    axes = _axes()
    assert {k: v.id for k, v in resolve_persona(axes, None).items()} == {
        "language": "advanced",
        "recall": "high",
    }
    assert resolve_persona(axes, {"recall": "low"})["recall"].id == "low"
    with pytest.raises(ValueError, match="unknown persona axes"):
        resolve_persona(axes, {"confusion": "high"})
    with pytest.raises(ValueError, match="unknown language level"):
        resolve_persona(axes, {"language": "fluent"})


def test_vague_version_only_on_detail_facts():
    base = {"id": "x", "category": "allergy", "fact": "f", "reveal_when": "r"}
    assert HiddenFact.model_validate({**base, "recall": "detail", "vague": "v"}).vague == "v"
    with pytest.raises(ValidationError, match="vague"):
        HiddenFact.model_validate({**base, "vague": "v"})


def test_case_tags_hard_to_remember_facts():
    details = {f.id for f in _case().hidden_facts if f.recall is Recall.detail}
    assert details == {
        "hypertension_stopped_ramipril",
        "sildenafil_last_night",
        "father_heart_attack",
        "penicillin_allergy",
    }
    assert all(f.vague for f in _case().hidden_facts if f.recall is Recall.detail)


def test_low_recall_gives_detail_facts_their_vague_version():
    case = _case()
    low, high = _prompt(recall="low"), _prompt(recall="high")
    detail = [f for f in case.hidden_facts if f.recall is Recall.detail]
    assert low.count('recall="hazy">') == len(detail)  # one per tagged fact
    assert 'recall="hazy"' not in high and "<what_you_remember>" not in high
    for f in detail:
        assert f"<what_you_remember>{f.vague}</what_you_remember>" in low
    assert "Low recall" in low and "High recall" in high


def test_language_level_rules_are_rendered():
    basic, advanced = _prompt(language="basic"), _prompt(language="advanced")
    assert '<language_level name="Basic (CEFR A)">' in basic
    assert "Talk in fragments" in basic and "Talk in fragments" not in advanced
    assert '<language_level name="Advanced (CEFR C)">' in advanced
    # The level is announced up front and the fluent opening line is not a script.
    assert "Your proficiency in it: Basic (CEFR A)" in basic
    assert "in your own words and at your language level" in basic
    assert "NEVER repeat that wording" in basic
    # Precedence: persona never overrides the disclosure rules.
    assert "If they conflict with <disclosure_rules>, <disclosure_rules> win." in basic


def test_every_combination_renders_a_distinct_prompt_without_instructor_data():
    case = _case()
    prompts = {
        _prompt(language=lang, recall=rec)
        for lang, rec in itertools.product(["basic", "intermediate", "advanced"], ["low", "high"])
    }
    assert len(prompts) == 6
    for p in prompts:
        assert case.instructor_only.diagnosis not in p
        assert "importance" not in p


def test_judge_needs_the_specifics_of_detail_facts():
    facts = case_facts(_case())
    assert {f.id for f in facts if f.detail} == {
        f.id for f in _case().hidden_facts if f.recall is Recall.detail
    }
    turn = render("fact_tracker_turn.j2", facts=facts, doctor="d", patient="p")
    assert '<fact id="penicillin_allergy" detail="true">' in turn
    assert '<fact id="smoking">' in turn
    assert 'detail="true"' in render("fact_tracker_system.j2")


def test_api_lists_axes_and_stores_the_chosen_persona(api):
    axes = api.get("/api/persona").json()
    assert [a["axis_id"] for a in axes] == ["language", "recall"]
    assert set(axes[0]["levels"][0]) == {"id", "name", "description"}  # no prompt rules

    conv = api.post("/api/conversations", json={"persona": {"recall": "low"}}).json()
    assert conv["persona"] == {"language": "advanced", "recall": "low"}  # defaults filled in
    assert api.get("/api/conversations").json()[0]["persona"] == conv["persona"]
    assert api.post("/api/conversations", json={"persona": {"recall": "none"}}).status_code == 404
    assert api.post("/api/conversations", json={"persona": {"mood": "x"}}).status_code == 404


def test_start_body_persona_and_resume_keep_the_levels(settings):
    new = session_from_body(settings, {"persona": {"language": "basic", "recall": "low"}})
    assert persona_ids(new) == {"language": "basic", "recall": "low"}
    resumed = session_from_body(settings, {"conversation_id": new.conversation_id})
    assert persona_ids(resumed) == persona_ids(new)
    assert resumed.prompt_id == new.prompt_id


def test_store_adds_persona_column_to_an_old_database(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE conversations (id TEXT PRIMARY KEY, user_id TEXT, case_id TEXT NOT NULL,"
            " personality_id TEXT NOT NULL, prompt_id TEXT NOT NULL,"
            " messages TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,"
            " updated_at TEXT NOT NULL)"
        )
        db.execute("INSERT INTO conversations VALUES ('x', NULL, 'c', 'p', 'h', '[]', 't', 't')")
    conv = ConversationStore(path).get("x")
    assert conv["persona"] == {} and conv["facts"] == []


def test_trace_tags_include_the_persona():
    attrs = session_attributes(
        session_id="s",
        case_id="c",
        personality_id="p",
        prompt_id="h",
        user_id=None,
        persona={"language": "basic", "recall": "low"},
    )
    assert "language:basic" in attrs["langfuse.trace.tags"]
    assert attrs["langfuse.trace.metadata.persona_recall"] == "low"
