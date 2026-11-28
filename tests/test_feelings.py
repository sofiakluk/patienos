import re

import pytest

from patienos.appraisal import parse_appraisal, with_state
from patienos.config import Settings
from patienos.feelings import FeelingState, condition_holds, fact_gates
from patienos.models import load_case, load_personality, resolve
from patienos.prompt import build_system_prompt

SETTINGS = Settings(_env_file=None)
FEELING_CASES = ["sarah_celiac_unclear", "walter_pancreatic_bad_news", "margaret_heart_failure_hoh"]


def _case(cid):
    return load_case(resolve(SETTINGS.cases_dir, cid))


def _run(cid, turns):
    s = FeelingState(_case(cid))
    for t in turns:
        s.step(*t)
    return s


INTRO = ({"introduces_self": 1, "open_question": 1}, 8)


def test_condition_parser():
    v = {"trust": 50, "fear": 70}
    assert condition_holds("trust >= 50 and fear > 60", v)
    assert not condition_holds("trust < 50", v)
    with pytest.raises(ValueError):
        condition_holds("__import__('os')", v)


@pytest.mark.parametrize("cid", FEELING_CASES)
def test_cases_have_feelings_and_prompt_rules(cid):
    case = _case(cid)
    assert case.feelings is not None
    p = load_personality(resolve(SETTINGS.personalities_dir, case.suggested_personality or "shy"))
    prompt = build_system_prompt(case, p)
    assert "<feelings_rules>" in prompt
    assert "rapport (introduced themselves" not in prompt  # code gates, not the LLM
    s = FeelingState(case)
    for v in s.values().values():
        assert 0 <= v <= 100
    for m in case.feelings.moments:
        condition_holds(m.when, s.values())  # every moment condition parses


def test_cases_without_feelings_keep_old_prompt():
    from pathlib import Path

    case = load_case(Path(__file__).parent / "fixtures" / "acs_chest_pain_template.json")
    p = load_personality(resolve(SETTINGS.personalities_dir, "shy"))
    assert "<feelings_rules>" not in build_system_prompt(case, p)


def test_one_dismissive_slip_keeps_sarah_guarded():
    clean = _run("sarah_celiac_unclear", [INTRO, ({"empathy": 1, "takes_seriously": 1}, 15),
                                          ({"summarises": 1}, 20), ({"asks_ice": 1}, 15)])
    slip = _run("sarah_celiac_unclear", [INTRO, ({"stress_explanation": 1}, 15, "suggested stress"),
                                         ({"summarises": 1}, 20), ({"asks_ice": 1}, 15)])
    assert clean.value("trust") - slip.value("trust") > 15
    fh = next(f for f in slip.case.hidden_facts if f.id == "aunt_bread")
    assert slip.fact_status(fh) == "guarded"
    assert clean.fact_status(fh) == "open"
    assert slip.scar >= 1 and slip.wounds == ["suggested stress"]
    assert slip.value("anger") > clean.value("anger") + 15


def test_repair_heals_part_of_the_damage():
    base = [INTRO, ({"dismissive": 1}, 15, "brushed you off")]
    repaired = _run("sarah_celiac_unclear", [*base, ({"repair": 1, "empathy": 1}, 15)])
    ignored = _run("sarah_celiac_unclear", [*base, ({"open_question": 1}, 15)])
    assert repaired.value("trust") > ignored.value("trust") + 5
    assert repaired.scar < ignored.scar
    assert repaired.value("trust") < 50  # an apology heals, it does not erase


def test_band_change_is_announced_once():
    s = _run("sarah_celiac_unclear", [INTRO, ({"empathy": 1, "takes_seriously": 1}, 15)])
    assert "trust rising to MEDIUM" in s.render()
    s.step({"relevant_question": 0.5}, 5)
    assert "Changed just now" not in s.render()


def test_same_kind_words_wear_off():
    s = FeelingState(_case("sarah_celiac_unclear"))
    gains, last = [], s.value("trust")
    for _ in range(4):
        s.step({"empathy": 1}, 15)
        gains.append(s.value("trust") - last)
        last = s.value("trust")
    assert gains[0] > gains[1] > gains[3]


def test_pause_after_bad_news_calms_the_flash():
    rushed = _run("walter_pancreatic_bad_news", [({"bad_news_plain": 1}, 5), ({}, 3)])
    paused = _run("walter_pancreatic_bad_news", [({"bad_news_plain": 1}, 5), ({}, 15)])
    assert paused.value("fear") < rushed.value("fear")


def test_blunt_news_is_worse_than_warning_shot():
    blunt = _run("walter_pancreatic_bad_news", [INTRO, ({"bad_news_blunt": 1, "jargon": 1}, 10)])
    good = _run("walter_pancreatic_bad_news", [INTRO, ({"warning_shot": 1}, 10), ({"bad_news_plain": 1}, 8),
                                               ({}, 10), ({"empathy": 1, "hope_given": 1}, 15)])
    assert blunt.value("fear") > good.value("fear") + 15
    assert blunt.value("confusion") > good.value("confusion")
    assert "one short sentence" in blunt.render()


def test_bands_do_not_flicker():
    s = FeelingState(_case("sarah_celiac_unclear"))
    s.mood["anger"] = 58
    s._update_bands()
    high = s.band_idx["anger"]
    s.mood["anger"] = 52  # just below the 55 threshold: stays HIGH (hysteresis 5)
    s._update_bands()
    assert s.band_idx["anger"] == high
    s.mood["anger"] = 45
    s._update_bands()
    assert s.band_idx["anger"] < high


def test_render_has_no_numbers_and_one_moment_per_turn():
    s = FeelingState(_case("walter_pancreatic_bad_news"))
    s.pending_moments = ["first", "second"]
    block = s.render()
    assert "first" in block and "second" not in block
    assert not re.search(r"\d", block)
    assert "second" in s.render()


def test_default_gates():
    case = _case("sarah_celiac_unclear")
    gates = {f.id: fact_gates(f) for f in case.hidden_facts}
    assert gates["aunt_bread"][0] == 40
    assert gates["trying_to_conceive"] == (None, 50)
    assert gates["bloating"] == (None, None)


def test_walk_out_after_two_furious_turns():
    s = _run("sarah_celiac_unclear", [INTRO] + [({"rude": 1, "dismissive": 1}, 5)] * 4)
    assert s.walked_out
    assert "different doctor" in " ".join(s.pending_moments) or "different doctor" in s.render()


def test_with_state_keeps_one_block_before_the_doctor():
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"}]
    once = with_state(msgs, "<current_state>1</current_state>")
    twice = with_state(once + [{"role": "assistant", "content": "d"}, {"role": "user", "content": "e"}],
                       "<current_state>2</current_state>")
    states = [m for m in twice if m["role"] == "system"]
    assert len(states) == 1 and "2" in states[0]["content"]
    assert twice[-1]["content"] == "e" and twice[-2]["role"] == "system"


def test_parse_appraisal_is_forgiving():
    ev, now = parse_appraisal('sure! {"events": {"empathy": 0.8, "made_up": 1, "jargon": "x"}, "just_now": "ok"}',
                              {"empathy", "jargon"})
    assert ev == {"empathy": 0.8} and now == "ok"
    assert parse_appraisal("no json", {"empathy"}) == ({}, "")


def test_voice_hint_frame_builds():
    from pipecat.frames.frames import TTSUpdateSettingsFrame
    from pipecat.services.cartesia.tts import CartesiaTTSService, GenerationConfig

    s = _run("walter_pancreatic_bad_news", [({"bad_news_blunt": 1}, 5)])
    emotion, speed, volume = s.voice_hint()
    assert emotion in ("scared", "alarmed", "panicked", "sad", "hurt", "dejected", "resigned")
    TTSUpdateSettingsFrame(delta=CartesiaTTSService.Settings(
        generation_config=GenerationConfig(emotion=emotion, speed=speed, volume=volume)))


def test_voice_follows_anger_up_and_calms_after_apology():
    s = _run("sarah_celiac_unclear", [INTRO])
    calm = s.voice_hint()
    s.step({"stress_explanation": 1, "dismissive": 1, "rude": 1}, 10)
    angry = s.voice_hint()
    assert angry[0] in ("agitated", "mad", "outraged") and angry[2] > calm[2]  # louder
    for _ in range(4):
        s.step({"repair": 1, "empathy": 1, "summarises": 1}, 30)
        s.voice_hint()
    assert s.voice_hint()[2] < angry[2]


async def test_appraisal_is_traced_under_the_turn(span_exporter):
    from opentelemetry import trace

    from patienos.appraisal import PatientMind
    from patienos.config import Settings
    from patienos.models import load_case

    settings = Settings(_env_file=None, anthropic_api_key="test")
    mind = PatientMind(settings, load_case(settings.cases_dir / "walter_pancreatic_bad_news.json"))

    async def fake_inference(context, **kwargs):
        return '{"events": {}, "just_now": "calm"}'

    mind._llm.run_inference = fake_inference
    with trace.get_tracer("test").start_as_current_span("turn") as turn:
        turn_ctx = turn.get_span_context()
    mind.turn_context = lambda: turn_ctx
    await mind.appraise([{"role": "user", "content": "What brings you in?"}])

    (span,) = [s for s in span_exporter.get_finished_spans() if s.name == "appraisal"]
    assert span.parent.span_id == turn_ctx.span_id
    assert span.attributes["langfuse.observation.type"] == "generation"
    assert span.attributes["gen_ai.request.model"] == settings.llm_model
    assert "What brings you in?" in span.attributes["langfuse.observation.input"]
    assert span.attributes["langfuse.observation.output"] == '{"events": {}, "just_now": "calm"}'
