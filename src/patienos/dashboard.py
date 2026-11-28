"""Renders a DebriefReport as one self-contained HTML page (no JS, no assets).

The same HTML is written next to the JSON in `debriefs/` and served by the
voice server at `/debrief/{session_id}`.
"""

from __future__ import annotations

from html import escape

from patienos.debrief import DebriefReport, FactResult, Tally
from patienos.models import Importance

_LABELS = {
    Importance.critical: "Critical",
    Importance.relevant: "Relevant",
    Importance.background: "Background",
}

_CSS = """
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--muted:#6b6b66;--line:#e4e3de;
--good:#1f7a4d;--good-bg:#e3f3ea;--bad:#b3261e;--bad-bg:#fbe7e5;--warn:#8a5a00;
--track:#ecebe6;--accent:#2d5bd7;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1e1e1c;--ink:#ecebe6;
--muted:#9c9b94;--line:#33322f;--good:#5cc28d;--good-bg:#173527;--bad:#f08b83;
--bad-bg:#3d1c19;--warn:#e0b55a;--track:#2c2b28;--accent:#8aa8ff;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:920px;margin:0 auto;padding:32px 16px 64px}
header p{margin:2px 0;color:var(--muted);font-size:13px}
h1{font-size:20px;margin:0 0 4px}
h2{font-size:15px;margin:32px 0 12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px}
.hero{display:flex;flex-wrap:wrap;gap:24px;align-items:center;margin-top:24px}
.hero .big{font-size:56px;font-weight:700;line-height:1;font-variant-numeric:tabular-nums}
.hero .big span{color:var(--muted);font-weight:500}
.hero .lbl{font-size:14px;color:var(--muted);margin-bottom:6px}
.hero .grow{flex:1 1 260px}
.bar{height:10px;background:var(--track);border-radius:99px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--accent);border-radius:99px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-top:12px}
.tile .n{font-size:28px;font-weight:700;font-variant-numeric:tabular-nums}
.tile .n span{color:var(--muted);font-weight:500;font-size:20px}
.tile .t{font-size:13px;color:var(--muted);margin-bottom:4px}
.tile .bar{margin-top:8px;height:6px}
.fact{margin-bottom:10px}
.fact .top{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}
.pill{font-size:12px;font-weight:600;padding:2px 8px;border-radius:99px;white-space:nowrap}
.pill.ok{background:var(--good-bg);color:var(--good)}
.pill.miss{background:var(--bad-bg);color:var(--bad)}
.fact .id{font-size:12px;color:var(--muted)}
.fact .txt{margin:6px 0 0}
.q{margin:10px 0 0;padding:8px 12px;border-left:3px solid var(--line);font-size:14px}
.q b{display:block;font-size:12px;color:var(--muted);font-weight:600}
.q a{color:inherit}
.q.pat{border-color:var(--good)}
.hint{margin:10px 0 0;font-size:14px;color:var(--muted)}
.why{margin:8px 0 0;font-size:13px;color:var(--muted)}
.flag{color:var(--warn);font-size:12px;font-weight:600}
details summary{cursor:pointer;font-weight:600}
.turn{padding:8px 0;border-top:1px solid var(--line);display:grid;grid-template-columns:90px 1fr;gap:8px}
.turn:target{background:var(--good-bg)}
.turn .who{font-size:13px;color:var(--muted)}
.turn.doc .who{color:var(--accent)}
ul.obj{margin:0;padding-left:20px}
@media (max-width:520px){.turn{grid-template-columns:1fr}.hero .big{font-size:44px}}
"""


def _pct(t: Tally) -> float:
    return 100 * t.uncovered / t.total if t.total else 0


def _bar(t: Tally) -> str:
    return f'<div class="bar"><i style="width:{_pct(t):.0f}%"></i></div>'


def _quote(kind: str, label: str, turn: int | None, text: str | None, verified: bool) -> str:
    if not text:
        return ""
    where = f' · <a href="#t{turn}">turn {turn}</a>' if turn else ""
    flag = "" if verified else ' <span class="flag">⚠ not found verbatim in transcript</span>'
    return (
        f'<blockquote class="q {kind}"><b>{label}{where}{flag}</b>'
        f"“{escape(text)}”</blockquote>"
    )


def _fact(r: FactResult) -> str:
    pill = (
        '<span class="pill ok">✓ Uncovered</span>'
        if r.uncovered
        else '<span class="pill miss">✗ Missed</span>'
    )
    parts = [
        '<div class="card fact">',
        f'<div class="top">{pill}<span class="id">{escape(r.category)} · {escape(r.fact_id)}</span></div>',
        f'<p class="txt">{escape(r.fact)}</p>',
    ]
    if r.uncovered:
        if r.student_quote:
            parts.append(
                _quote("doc", "You asked", r.student_turn, r.student_quote, r.student_quote_verified)
            )
        else:
            parts.append('<p class="hint">The patient volunteered this without being asked.</p>')
        parts.append(
            _quote("pat", "Patient said", r.patient_turn, r.patient_quote, r.patient_quote_verified)
        )
    else:
        parts.append(
            _quote("doc", "Closest question", r.student_turn, r.student_quote, r.student_quote_verified)
        )
        parts.append(f'<p class="hint"><b>How to uncover it:</b> {escape(r.reveal_when)}</p>')
    if r.rationale:
        parts.append(f'<p class="why">{escape(r.rationale)}</p>')
    parts.append("</div>")
    return "\n".join(parts)


def render_dashboard(report: DebriefReport) -> str:
    o = report.overall
    tiles = "\n".join(
        f'<div class="card tile"><div class="t">{_LABELS[imp]}</div>'
        f'<div class="n">{t.uncovered}<span>/{t.total}</span></div>{_bar(t)}</div>'
        for imp, t in report.by_importance.items()
        if t.total
    )
    sections = []
    for imp in Importance:
        group = [r for r in report.facts if r.importance == imp]
        if not group:
            continue
        # Missed first: that's what the student needs to learn from.
        group.sort(key=lambda r: r.uncovered)
        t = report.by_importance[imp]
        sections.append(f"<h2>{_LABELS[imp]} facts · {t.uncovered}/{t.total}</h2>")
        sections.extend(_fact(r) for r in group)

    transcript = "\n".join(
        f'<div class="turn {"doc" if t.speaker == "Doctor" else "pat"}" id="t{t.index}">'
        f'<div class="who">[{t.index}] {escape(t.speaker)}</div><div>{escape(t.text)}</div></div>'
        for t in report.transcript
    )
    objectives = ""
    if report.learning_objectives:
        items = "".join(f"<li>{escape(x)}</li>" for x in report.learning_objectives)
        objectives = f'<h2>Learning objectives</h2><div class="card"><ul class="obj">{items}</ul></div>'

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Session debrief</title><style>{_CSS}</style></head>
<body><main>
<header>
<h1>Session debrief</h1>
<p>{escape(report.case_title)}</p>
<p>Personality: {escape(report.personality_id)} · {len(report.transcript)} turns ·
{escape(report.created_at)} · session {escape(report.session_id)}</p>
</header>

<section class="card hero">
<div><div class="lbl">Hidden patient facts uncovered</div>
<div class="big">{o.uncovered}<span>/{o.total}</span></div></div>
<div class="grow">{_bar(o)}<p class="why">{o.total - o.uncovered} missed</p></div>
</section>
<div class="tiles">{tiles}</div>

{"".join(sections)}

{objectives}

<h2>Transcript</h2>
<details class="card" open><summary>Full transcript</summary>{transcript}</details>
<p class="why">Judged by {escape(report.model)}. Counts are computed from the case's
importance labels; quotes marked ⚠ could not be matched to the transcript.</p>
</main></body></html>
"""
