"""Ordering tests during a consultation: catalogue, results, storage, live orders, debrief."""

import asyncio
import sqlite3
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pipecat.frames.frames import LLMMessagesAppendFrame
from pipecat.processors.aggregators.llm_context import LLMContext

from patienos.api import router
from patienos.bot import take_orders
from patienos.config import Settings, get_settings
from patienos.dashboard import render_dashboard
from patienos.debrief import key_test_results, sample_report
from patienos.investigations import find_test, load_catalogue, order, patient_note
from patienos.models import load_case, load_personality, resolve
from patienos.prompt import build_system_prompt
from patienos.session import build_session, start_conversation
from patienos.store import ConversationStore

SETTINGS = Settings(_env_file=None)
CATALOGUE = load_catalogue(SETTINGS.investigations_file)
CASES = sorted(SETTINGS.cases_dir.glob("*.json"))


def _case(stem: str):
    return load_case(SETTINGS.cases_dir / f"{stem}.json")


# --------------------------------------------------------------------------- #
# Catalogue and case data
# --------------------------------------------------------------------------- #


def test_catalogue_names_each_test_once():
    ids = [t.id for t in CATALOGUE]
    assert len(ids) == len(set(ids))
    owner: dict[str, str] = {}
    for t in CATALOGUE:
        for name in {t.id, t.name, *t.aliases}:
            key = name.lower()
            assert owner.setdefault(key, t.id) == t.id, f"{name!r} names {owner[key]} and {t.id}"


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_case_results_are_for_catalogue_tests_and_their_images_exist(path):
    known = {t.id for t in CATALOGUE}
    for inv in load_case(path).instructor_only.investigations:
        assert inv.id in known, inv.id
        for img in inv.images:
            assert (SETTINGS.media_dir / img.file).is_file(), img.file


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_patient_prompt_never_contains_a_result(path):
    case = load_case(path)
    pid = case.suggested_personality or SETTINGS.default_personality
    prompt = build_system_prompt(case, load_personality(resolve(SETTINGS.personalities_dir, pid)))
    for inv in case.instructor_only.investigations:
        if inv.result:
            assert inv.result not in prompt, inv.id


# --------------------------------------------------------------------------- #
# Resolving an order
# --------------------------------------------------------------------------- #


def test_find_test_by_id_name_or_alias_in_any_case():
    assert find_test(CATALOGUE, "cxr").id == "cxr"
    assert find_test(CATALOGUE, "Chest X-ray").id == "cxr"
    assert find_test(CATALOGUE, "  ekg ").id == "ecg"
    assert find_test(CATALOGUE, "tTG").id == "coeliac_serology"
    assert find_test(CATALOGUE, "a haircut") is None
    assert find_test(CATALOGUE, "") is None


def test_order_uses_the_case_result_else_the_normal_one():
    margaret = _case("margaret_heart_failure_hoh")
    cxr = order(margaret, CATALOGUE, "chest x-ray", turn=4)
    assert "pulmonary oedema" in cxr.result and cxr.turn == 4
    crp = order(margaret, CATALOGUE, "CRP", turn=4)  # not in the case: normal
    assert crp.result == find_test(CATALOGUE, "crp").normal
    assert order(margaret, CATALOGUE, "unicorn scan", turn=4) is None


def test_vitals_and_exam_come_from_the_case_when_it_gives_no_result():
    margaret = _case("margaret_heart_failure_hoh")
    obs = order(margaret, CATALOGUE, "obs", turn=1)
    assert "93% on room air" in obs.result  # instructor_only.vitals
    exam = order(margaret, CATALOGUE, "examination", turn=1)
    assert "Fine bibasal crackles" in exam.result  # instructor_only.exam_findings
    sarah = _case("sarah_celiac_unclear")  # no vitals in the case
    assert order(sarah, CATALOGUE, "obs", turn=1).result == find_test(CATALOGUE, "obs").normal


def test_the_doctor_sees_whether_an_ordered_test_is_key():
    margaret = _case("margaret_heart_failure_hoh")
    assert order(margaret, CATALOGUE, "bnp", turn=2).for_doctor()["key"] is True
    assert order(margaret, CATALOGUE, "crp", turn=2).for_doctor()["key"] is False


def test_patient_note_names_the_test_but_no_result():
    note = patient_note("Chest X-ray")
    assert "Chest X-ray" in note and "do not know the result" in note


# --------------------------------------------------------------------------- #
# Storage, API and the live order
# --------------------------------------------------------------------------- #


def test_orders_are_stored_and_reloaded_on_resume(tmp_path):
    settings = Settings(_env_file=None, anthropic_api_key="test")
    store = ConversationStore(settings.conversations_db)
    conv = start_conversation(settings, store, "margaret_heart_failure_hoh")
    assert store.get(conv["id"])["orders"] == []
    shown = order(_case("margaret_heart_failure_hoh"), CATALOGUE, "ecg", turn=3)
    store.save_orders(conv["id"], [shown.model_dump()])
    assert store.get(conv["id"])["orders"][0]["id"] == "ecg"


def test_old_databases_get_the_orders_column(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:  # a database from before ordered tests
        db.execute(
            "CREATE TABLE conversations (id TEXT PRIMARY KEY, user_id TEXT, case_id TEXT NOT NULL,"
            " personality_id TEXT NOT NULL, prompt_id TEXT NOT NULL, messages TEXT NOT NULL"
            " DEFAULT '[]', facts TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,"
            " updated_at TEXT NOT NULL)"
        )
        db.execute("INSERT INTO conversations VALUES ('c1', NULL, 'x', 'y', 'p', '[]', '[]', 't', 't')")
    assert ConversationStore(path).get("c1")["orders"] == []


def test_api_lists_the_catalogue_without_results():
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_settings] = lambda: SETTINGS
    tests = TestClient(app).get("/api/investigations").json()
    assert {"id", "name", "kind", "aliases"} == set(tests[0])
    assert len(tests) == len(CATALOGUE)


class _FakeRTVI:
    def __init__(self):
        self.handlers, self.responses, self.errors = {}, [], []

    def event_handler(self, name):
        def register(fn):
            self.handlers[name] = fn
            return fn

        return register

    async def send_server_response(self, msg, data):
        self.responses.append(data)

    async def send_error_response(self, msg, error):
        self.errors.append(error)


class _FakeWorker:
    def __init__(self):
        self.rtvi, self.queued = _FakeRTVI(), []

    async def queue_frame(self, frame):
        self.queued.append(frame)


def _live(messages):
    settings = Settings(_env_file=None, anthropic_api_key="test")
    store = ConversationStore(settings.conversations_db)
    conv = start_conversation(settings, store, "margaret_heart_failure_hoh")
    session = build_session(settings, "margaret_heart_failure_hoh")
    session = SimpleNamespace(case=session.case, conversation_id=conv["id"], orders=[])
    worker = _FakeWorker()
    orders = take_orders(worker, LLMContext(messages=messages), session, store, settings)
    send = worker.rtvi.handlers["on_client_message"]
    return worker, orders, store, conv, send


def test_a_live_order_answers_the_doctor_saves_it_and_tells_the_patient():
    worker, orders, store, conv, send = _live(
        [{"role": "user", "content": "Hello, I'm Dr Lee."}, {"role": "assistant", "content": "Hello, dear."}]
    )
    msg = SimpleNamespace(type="order_test", data={"test": "chest x-ray"})
    asyncio.run(send(worker.rtvi, msg))
    assert worker.rtvi.responses[0]["id"] == "cxr" and worker.rtvi.responses[0]["turn"] == 1
    assert [o.id for o in orders] == ["cxr"]
    assert store.get(conv["id"])["orders"][0]["id"] == "cxr"
    (frame,) = worker.queued
    assert isinstance(frame, LLMMessagesAppendFrame) and frame.run_llm is False
    assert frame.messages[0]["role"] == "system"
    assert "pulmonary oedema" not in frame.messages[0]["content"]  # never the result


def test_an_order_before_anyone_spoke_adds_no_note_and_unknown_tests_fail():
    worker, orders, _, _, send = _live([])
    asyncio.run(send(worker.rtvi, SimpleNamespace(type="order_test", data={"test": "ecg"})))
    assert worker.queued == [] and worker.rtvi.responses[0]["turn"] == 0
    asyncio.run(send(worker.rtvi, SimpleNamespace(type="order_test", data={"test": "unicorn"})))
    assert worker.rtvi.errors and len(orders) == 1
    asyncio.run(send(worker.rtvi, SimpleNamespace(type="something_else", data={})))
    assert len(worker.rtvi.responses) == 1


# --------------------------------------------------------------------------- #
# Debrief
# --------------------------------------------------------------------------- #


def test_debrief_shows_ordered_tests_and_missed_key_tests():
    margaret = _case("margaret_heart_failure_hoh")
    orders = [order(margaret, CATALOGUE, q, turn=t) for q, t in [("cxr", 3), ("bnp", 5), ("cxr", 6)]]
    keys = key_test_results(margaret, orders, CATALOGUE)
    by_id = {k.id: k.turn for k in keys}
    assert by_id["cxr"] == 3 and by_id["bnp"] == 5 and by_id["ecg"] is None

    report = sample_report(SETTINGS)
    report.orders, report.key_tests = orders, keys
    html = render_dashboard(report)
    assert "Tests</h2>" in html and "Chest X-ray" in html and "pulmonary oedema" in html
    assert "Key test not ordered" in html and "12-lead ECG" in html
    assert f"{sum(k.turn is not None for k in keys)} of {len(keys)} key tests ordered" in html


def test_debrief_shows_key_tests_green_other_tests_grey_and_missed_key_tests_red():
    margaret = _case("margaret_heart_failure_hoh")
    orders = [order(margaret, CATALOGUE, q, turn=2) for q in ("cxr", "crp")]  # key, not key
    report = sample_report(SETTINGS)
    report.orders, report.key_tests = orders, key_test_results(margaret, orders, CATALOGUE)
    html = render_dashboard(report)
    key_row = html[html.index('class="test is-key '):]
    assert key_row.index("Chest X-ray") < key_row.index("</li>")  # the key test is green
    other_row = html[html.index('class="test is-other '):]
    assert other_row.index("CRP") < other_row.index("</li>")  # the non-key test is grey
    assert 'class="test is-missed ' in html  # key tests not ordered (e.g. ECG) stay red


def test_debrief_without_tests_has_no_tests_section():
    report = sample_report(SETTINGS)
    report.orders, report.key_tests = [], []
    assert "Tests</h2>" not in render_dashboard(report)


def test_image_citations_are_numbered_on_the_card_and_listed_at_the_bottom():
    margaret = _case("margaret_heart_failure_hoh")
    orders = [order(margaret, CATALOGUE, q, turn=2) for q in ("cxr", "ecg")]
    report = sample_report(SETTINGS)
    report.orders, report.key_tests = orders, key_test_results(margaret, orders, CATALOGUE)
    html = render_dashboard(report)
    footer = html[html.index('class="image-sources'):]
    cards = html[: html.index('class="image-sources')]
    for n, o in enumerate(orders, 1):
        source = o.images[0].source.split(" https://")[0]
        assert source not in cards  # the card shows only [n]
        assert f'href="#source-{n}">[{n}]</a>' in cards
        assert f'id="source-{n}"' in footer and source in footer
    assert "MultiCaRe" in footer and 'href="https://pubmed' in footer  # links work
    assert footer.index("image-sources") < footer.index("</body>")


def test_debrief_tests_section_and_each_test_fold_like_the_facts():
    margaret = _case("margaret_heart_failure_hoh")
    orders = [order(margaret, CATALOGUE, q, turn=2) for q in ("cxr", "crp")]
    report = sample_report(SETTINGS)
    report.orders, report.key_tests = orders, key_test_results(margaret, orders, CATALOGUE)
    html = render_dashboard(report)
    section = html[html.index('aria-labelledby="h-tests"'):]
    section = section[: section.index("</section>")]
    assert section.startswith('aria-labelledby="h-tests"><details class="fx" open>')  # open at first
    assert section.count('<li class="test is-') == 2 + sum(k.turn is None for k in report.key_tests)
    assert section.count('<details class="fx"><summary class="test-top">') == 2  # cards start closed
    cxr = section[section.index("Chest X-ray"):]
    assert cxr.index("</summary>") < cxr.index("pulmonary oedema")  # result only when opened
    missed = section[section.index('class="test is-missed '):]
    assert "<details" not in missed[: missed.index("</li>")]  # nothing to open
