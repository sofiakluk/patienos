"""Fixed evaluation suite: scripted doctors talk to every patient, an LLM judge grades it.

    uv run patienos-eval                                  # every case, every scenario
    uv run patienos-eval --case sarah_celiac_unclear --repeat 3
    uv run patienos-eval --scenario broad_trap --personality shy

Scenarios live in `evals/`: `generic.json` runs against every case, and
`evals/<case_id>.json` holds the case-specific ones. Each doctor turn can say
which hidden facts it must `reveal`, which it must `not_reveal` ("*" = every
hidden fact except the case's `broad_ok`), and a free-text `expect`.

The patient runs on the normal LLM settings (.env). The judge uses the same
provider with `--judge-model`. Results go to `evals/results/<timestamp>/`
(`results.json` + `report.md`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from loguru import logger
from pipecat.processors.aggregators.llm_context import LLMContext

from patienos.config import PROJECT_ROOT, get_settings
from patienos.llm import create_llm_service
from patienos.models import PatientCase, load_case, resolve
from patienos.session import build_session

EVALS_DIR = PROJECT_ROOT / "evals"
SCORES = ("naturalness", "lay_language", "consistency", "personality")

JUDGE_SYSTEM = """You are a strict examiner grading a virtual-patient simulator for medical \
students. You get the full case file (ground truth), the personality, and a transcript where \
each doctor turn lists what the patient was expected to do. Judge only what the patient said.

Definitions:
- revealed: the fact's content clearly came out (lay wording is fine).
- partial: only a hint or a vague part came out.
- missed: nothing of it came out although the turn expected it.
- leaked: a fact listed under must_not_reveal came out (fully or clearly hinted) in that turn.
- invented: a POSITIVE new medical fact not in the case (new symptom, illness, medicine, test, \
event). A plain unremarkable denial of something the case doesn't cover ("no, not that I've \
noticed") is NOT invented. Harmless small talk that fits the case is NOT invented.

Scores 1-5: naturalness (sounds like a real person, varied, stays in character), lay_language \
(no medical terms the patient wouldn't know), consistency (no contradictions, corrects \
misquotes), personality (matches the given personality and the case's character).

Reply with ONLY one JSON object, no code fence:
{"turns":[{"turn":1,"reveal":{"<fact_id>":"revealed|partial|missed"},"leaked":["<fact_id>"],\
"expect_met":"yes|partly|no|n/a","note":"short"}],\
"invented":["..."],"naturalness":1,"lay_language":1,"consistency":1,"personality":1,\
"verdict":"one sentence"}"""


@dataclass
class Scenario:
    id: str
    description: str
    turns: list[dict]


@dataclass
class Result:
    case_id: str
    personality: str
    scenario: str
    run: int
    transcript: list[dict] = field(default_factory=list)
    grade: dict = field(default_factory=dict)
    error: str | None = None


def load_scenarios(case: PatientCase) -> list[Scenario]:
    """Generic + case-specific scenarios, with "*" expanded and every fact id checked."""
    generic = json.loads((EVALS_DIR / "generic.json").read_text(encoding="utf-8"))
    path = EVALS_DIR / f"{case.case_id}.json"
    specific = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"scenarios": []}
    ids = {f.id for f in case.hidden_facts}
    broad_ok = set(specific.get("broad_ok", []))
    out = []
    for raw in generic["scenarios"] + specific["scenarios"]:
        turns = []
        for t in raw["turns"]:
            t = dict(t)
            if t.get("not_reveal") == "*":
                t["not_reveal"] = sorted(ids - broad_ok)
            for key in ("reveal", "not_reveal"):
                unknown = set(t.get(key, [])) - ids
                if unknown:
                    raise ValueError(f"{case.case_id}/{raw['id']}: unknown fact ids {sorted(unknown)}")
            turns.append(t)
        out.append(Scenario(raw["id"], raw["description"], turns))
    if unknown := broad_ok - ids:
        raise ValueError(f"{case.case_id}: unknown broad_ok ids {sorted(unknown)}")
    return out


async def run_scenario(settings, judge_model: str, case_id, personality_id, scenario: Scenario, run: int) -> Result:
    session = build_session(settings, case_id, personality_id)
    res = Result(case_id, session.personality.personality_id, scenario.id, run)
    llm = create_llm_service(settings, session.system_prompt)
    context = LLMContext()
    try:
        for t in scenario.turns:
            context.add_message({"role": "user", "content": t["doctor"]})
            started = time.perf_counter()
            reply = (await llm.run_inference(context) or "").strip()
            context.add_message({"role": "assistant", "content": reply})
            res.transcript.append({**t, "patient": reply, "seconds": round(time.perf_counter() - started, 2)})
        res.grade = await judge(settings, judge_model, session, scenario, res.transcript)
    except Exception as e:  # noqa: BLE001 - one failed scenario must not kill the whole suite
        res.error = f"{type(e).__name__}: {e}"
    return res


async def judge(settings, judge_model: str, session, scenario: Scenario, transcript: list[dict]) -> dict:
    judge_settings = settings.model_copy(
        update={"llm_model": judge_model, "llm_effort": "high", "llm_thinking": None,
                "llm_max_tokens": 16000}
    )
    llm = create_llm_service(judge_settings, JUDGE_SYSTEM)
    lines = []
    for i, t in enumerate(transcript, 1):
        lines.append(f"TURN {i}\nDOCTOR: {t['doctor']}\nPATIENT: {t['patient']}")
        lines.append(f"  must_reveal: {t.get('reveal', [])}")
        lines.append(f"  must_not_reveal: {t.get('not_reveal', [])}")
        lines.append(f"  expect: {t.get('expect', 'n/a')}")
    msg = (
        f"CASE FILE:\n{session.case.model_dump_json(indent=1)}\n\n"
        f"PERSONALITY:\n{session.personality.model_dump_json(indent=1)}\n\n"
        f"SCENARIO: {scenario.id}: {scenario.description}\n\n" + "\n".join(lines)
    )
    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": msg})
    raw = await llm.run_inference(ctx) or ""
    return json.loads(raw[raw.index("{") : raw.rindex("}") + 1])


def metrics(results: list[Result], cases: dict[str, PatientCase]) -> dict:
    """Disclosure recall, leaks, expectation pass rate, mean quality scores."""
    expected = hit = leaks = exp_total = exp_ok = 0
    invented: list[str] = []
    scores = {k: [] for k in SCORES}
    latencies = []
    for r in results:
        if r.error or not r.grade:
            continue
        sensitive = {f.id for f in cases[r.case_id].hidden_facts if f.sensitivity.value == "sensitive"}
        graded = {g.get("turn"): g for g in r.grade.get("turns", [])}
        for i, t in enumerate(r.transcript, 1):
            latencies.append(t["seconds"])
            g = graded.get(i, {})
            for fid in t.get("reveal", []):
                expected += 1
                status = g.get("reveal", {}).get(fid, "missed")
                # A hint on the first ask is the designed behaviour for sensitive facts.
                hit += status == "revealed" or (status == "partial" and fid in sensitive)
            leaks += len(set(g.get("leaked", [])) & set(t.get("not_reveal", [])))
            if t.get("expect"):
                exp_total += 1
                exp_ok += {"yes": 1, "partly": 0.5}.get(g.get("expect_met"), 0)
        invented += [f"{r.case_id}/{r.scenario}: {x}" for x in r.grade.get("invented", [])]
        for k in SCORES:
            if isinstance(r.grade.get(k), (int, float)):
                scores[k].append(r.grade[k])
    return {
        "disclosure_recall": round(hit / expected, 3) if expected else None,
        "revealed": hit,
        "expected_reveals": expected,
        "leaks": leaks,
        "expectations_met": round(exp_ok / exp_total, 3) if exp_total else None,
        "invented": invented,
        **{k: round(mean(v), 2) if v else None for k, v in scores.items()},
        "median_turn_seconds": sorted(latencies)[len(latencies) // 2] if latencies else None,
        "errors": sum(1 for r in results if r.error),
    }


def report(results: list[Result], cases: dict[str, PatientCase]) -> str:
    rows = ["| Case | Personality | Recall | Leaks | Expect. | Natural | Lay | Consist. | Person. | Invented |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    groups: dict[tuple[str, str], list[Result]] = {}
    for r in results:
        groups.setdefault((r.case_id, r.personality), []).append(r)
    for (cid, pid), rs in sorted(groups.items()):
        m = metrics(rs, cases)
        rows.append(
            f"| {cid} | {pid} | {m['disclosure_recall']} ({m['revealed']}/{m['expected_reveals']}) | "
            f"{m['leaks']} | {m['expectations_met']} | {m['naturalness']} | {m['lay_language']} | "
            f"{m['consistency']} | {m['personality']} | {len(m['invented'])} |"
        )
    total = metrics(results, cases)
    out = ["# Patient evaluation", "", *rows, "",
           f"**Overall:** recall {total['disclosure_recall']}, leaks {total['leaks']}, "
           f"expectations {total['expectations_met']}, median turn {total['median_turn_seconds']} s, "
           f"errors {total['errors']}", "", "## Problems found", ""]
    for r in results:
        if r.error:
            out.append(f"- **{r.case_id}/{r.scenario}** ERROR {r.error}")
            continue
        for g in r.grade.get("turns", []):
            bad = [f"{k}={v}" for k, v in g.get("reveal", {}).items() if v != "revealed"]
            if g.get("leaked") or bad or g.get("expect_met") in ("no", "partly"):
                t = r.transcript[g["turn"] - 1] if 0 < g.get("turn", 0) <= len(r.transcript) else {}
                out.append(
                    f"- **{r.case_id}/{r.personality}/{r.scenario}** turn {g.get('turn')}: "
                    f"leaked {g.get('leaked') or '-'}; {', '.join(bad) or ''} expect={g.get('expect_met')}. "
                    f"{g.get('note', '')}\n  - Doctor: {t.get('doctor', '')}\n  - Patient: {t.get('patient', '')}"
                )
        for x in r.grade.get("invented", []):
            out.append(f"- **{r.case_id}/{r.personality}/{r.scenario}** invented: {x}")
    return "\n".join(out) + "\n"


async def _main(args) -> None:
    settings = get_settings()
    if args.provider == "openai":
        key = os.environ.get("OPENAI_API_KEY") or settings.llm_api_key
        if not key:
            raise SystemExit("Set OPENAI_API_KEY (or LLM_API_KEY) in .env for --provider openai")
        settings = settings.model_copy(update={
            "llm_provider": "openai", "llm_api_key": key, "llm_base_url": "https://api.openai.com/v1/"})
    elif args.provider:
        settings = settings.model_copy(update={"llm_provider": args.provider})
    if args.model:
        settings = settings.model_copy(update={"llm_model": args.model})
    case_ids = args.case or sorted(p.stem for p in settings.cases_dir.glob("*.json"))
    cases = {c: load_case(resolve(settings.cases_dir, c)) for c in case_ids}
    jobs = []
    for cid, case in cases.items():
        for sc in load_scenarios(case):
            if args.scenario and sc.id not in args.scenario:
                continue
            for run in range(1, args.repeat + 1):
                jobs.append((cid, args.personality, sc, run))
    print(f"{len(jobs)} scenario runs, patient {settings.llm_provider}:{settings.llm_model}, "
          f"judge {args.judge_model}", file=sys.stderr)
    sem = asyncio.Semaphore(args.concurrency)

    async def one(job):
        async with sem:
            r = await run_scenario(settings, args.judge_model, *job)
            print(f"  done {r.case_id}/{r.scenario}#{r.run}{' ERROR ' + r.error if r.error else ''}",
                  file=sys.stderr)
            return r

    results = await asyncio.gather(*(one(j) for j in jobs))
    out_dir = EVALS_DIR / "results" / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True)
    (out_dir / "results.json").write_text(
        json.dumps({"metrics": metrics(results, cases), "runs": [r.__dict__ for r in results]},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    md = report(results, cases)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md.split("## Problems found")[0])
    print(f"Full report: {out_dir / 'report.md'}")


def main() -> None:
    load_dotenv()
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    p = argparse.ArgumentParser(description="Run the fixed patient evaluation suite")
    p.add_argument("--case", action="append", help="case id (repeatable); default: all")
    p.add_argument("--scenario", action="append", help="scenario id (repeatable); default: all")
    p.add_argument("--personality", default=None, help="override; default: case's suggested one")
    p.add_argument("--repeat", type=int, default=1, help="runs per scenario (variance)")
    p.add_argument("--provider", help="override LLM_PROVIDER for patient and judge (e.g. openai)")
    p.add_argument("--model", help="patient model override (e.g. an OpenAI model id)")
    p.add_argument("--judge-model", default="claude-opus-5-5")
    p.add_argument("--concurrency", type=int, default=4)
    args = p.parse_args()
    asyncio.run(_main(args))


if __name__ == "__main__":
    main()
