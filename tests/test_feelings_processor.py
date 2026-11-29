"""FeelingsProcessor: every doctor turn is appraised exactly once, speculative or not."""

import asyncio

from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext

from patienos.feelings import FeelingState
from patienos.feelings_processor import FeelingsProcessor
from patienos.config import Settings
from patienos.models import load_case, resolve


class FakeMind:
    """PatientMind without the LLM: 'sorry' is a repair, anything else empathy."""

    def __init__(self):
        self.case = load_case(resolve(Settings(_env_file=None).cases_dir, "sarah_celiac_unclear"))
        self.state = FeelingState(self.case)
        self.seen: list[str] = []

    async def on_doctor_turn(self, messages, dt=None, delivery=None):
        self.seen.append(messages[-1]["content"])
        self.state.step({"repair" if "sorry" in messages[-1]["content"] else "empathy": 1.0}, dt or 10)
        return self.state.render()


def _frame(turns: list[str], speculation=False) -> LLMContextFrame:
    msgs = []
    for i, t in enumerate(turns):
        msgs += [{"role": "user", "content": t}] + ([{"role": "assistant", "content": "ok"}] if i < len(turns) - 1 else [])
    return LLMContextFrame(context=LLMContext(messages=msgs), speculation=speculation)


async def _feed(frames):
    mind = FakeMind()
    p = FeelingsProcessor(mind, budget_s=1)
    p._update_voice = lambda: asyncio.sleep(0)  # no pipeline to push voice hints into
    for f in frames:
        await p._apply(f)
    await asyncio.gather(*p.tasks)
    return mind


def test_confirmed_speculation_is_appraised():
    # A confirmed speculation sends no second frame: it must still count.
    mind = asyncio.run(_feed([_frame(["a"]), _frame(["a", "b"], speculation=True), _frame(["a", "b", "c"])]))
    assert mind.seen == ["a", "b", "c"] and len(mind.state.history) == 3


def test_same_turn_twice_is_appraised_once():
    mind = asyncio.run(_feed([_frame(["a"], speculation=True), _frame(["a"]), _frame(["a"])]))
    assert mind.seen == ["a"] and len(mind.state.history) == 1


def test_revised_speculation_is_undone():
    mind = asyncio.run(_feed([_frame(["hi"]), _frame(["hi", "sorry"], speculation=True), _frame(["hi", "so"])]))
    assert mind.seen == ["hi", "sorry", "so"]
    assert [list(h.events) for h in mind.state.history] == [["empathy"], ["empathy"]]  # the repair is gone
    assert mind.state.turn == 2


def test_replay_fills_turns_the_live_appraisal_missed():
    from patienos.appraisal import PatientMind

    mind = PatientMind.__new__(PatientMind)  # no LLM: appraise is faked below
    mind.case = FakeMind().case
    mind.state = FeelingState(mind.case)
    mind.state.step({"empathy": 1.0}, 10)  # only the first of three turns made it live

    async def appraise(recent, delivery=""):
        return ({"repair": 1.0} if "sorry" in recent[-1]["content"] else {"empathy": 1.0}), "note"

    mind.appraise = appraise
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "sorry"}, {"role": "user", "content": "go on"},  # merged: one turn
            {"role": "assistant", "content": "ok"}, {"role": "user", "content": "foods?"}]
    assert asyncio.run(mind.replay(msgs)) is True
    assert [list(h.events) for h in mind.state.history] == [["empathy"], ["repair"], ["empathy"]]
    assert asyncio.run(mind.replay(msgs)) is False  # complete now: kept
