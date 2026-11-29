"""Renders debrief pages as self-contained HTML (no JS, no build step).

The look matches the web app in `frontend/` ("Clinical Light": cool grey ground,
white cards, one blue accent, Space Grotesk headings), so moving from a
consultation to its debrief feels like one product. The layout mirrors the live
session screen: what was found on the left, the conversation on the right.

The report page is written next to the JSON in `debriefs/` and served by the
voice server at `/debrief/{session_id}`; the index and "still preparing" pages
are served at `/debrief` and while the extraction runs.
"""

from __future__ import annotations

import math
import re
from html import escape

from patienos.debrief import (
    DebriefReport,
    KeyTest,
    FactResult,
    FeelingPoint,
    RingSegment,
    Turn,
    overall_score,
    ring_scores,
)
from patienos.delivery import FAST_WPM, LOUD_DB, QUIET_DB, DeliveryTurn
from patienos.diagnosis import DiagnosisGrade, Verdict
from patienos.facts import CATEGORY_LABELS
from patienos.investigations import OrderedTest
from patienos.models import FEELINGS, Importance

_LABELS = {
    Importance.critical: "Critical",
    Importance.relevant: "Relevant",
    Importance.background: "Background",
}

APP_URL = "/app/"  # the web app's case picker (see _serve_frontend)

# Design tokens are copied from frontend/src/styles.css; keep the two in step.
_CSS = """
:root{--bg:#f4f5f7;--surface:#fff;--ink:#14171c;--ink-2:#353a42;--muted:#586070;
--line:#dde1e6;--fill:#eef1f5;--blue:#2b50d6;--blue-ink:#1e3a9e;--blue-tint:#e8edfc;
--blue-soft:#9ab0f0;--red:#b42318;--red-ink:#8f1d14;--red-tint:#fdecea;--amber-ink:#7a4b00;
--amber-tint:#fdf3e1;--green:#13803f;--green-ink:#0d5c2d;--green-tint:#e4f4ea;--green-soft:#9fd3b2;--font:Inter,system-ui,sans-serif;
--font-display:"Space Grotesk",Inter,system-ui,sans-serif;--gutter:clamp(16px,3vw,32px);
color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--font);
-webkit-font-smoothing:antialiased}
a{color:var(--blue-ink)}
:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
.page{min-height:100vh;display:flex;flex-direction:column}
.card{background:var(--surface);border:1px solid var(--line);border-radius:16px}
.muted{color:var(--muted)}
.small{font-size:13px}
.eyebrow{margin:0;font-size:12px;font-weight:600;letter-spacing:.4px;text-transform:uppercase;
color:var(--muted)}
.title-sm{margin:0;font-family:var(--font-display);font-size:20px;font-weight:700}
.display{margin:0;font-family:var(--font-display);font-weight:700;
font-size:clamp(26px,3vw,34px);line-height:1.15;letter-spacing:-.4px}

.topbar{background:var(--surface);border-bottom:1px solid var(--line)}
.topbar-inner{max-width:1280px;margin:0 auto;padding:14px clamp(16px,4vw,40px);display:flex;
align-items:center;justify-content:space-between;gap:12px}
.brand{display:inline-flex;align-items:center;gap:10px;color:inherit;text-decoration:none}
.brand-name{font-family:var(--font-display);font-size:20px;font-weight:700}
.btn-dark,.btn-primary{display:inline-flex;align-items:center;gap:10px;border-radius:999px;
font-weight:600;text-decoration:none;color:#fff}
.btn-dark{min-height:44px;padding:0 18px;background:var(--ink);font-size:15px}
.btn-primary{min-height:48px;padding:0 22px;background:var(--blue);font-size:15px}
.btn-primary:hover{background:var(--blue-ink)}

.chip{display:inline-flex;align-items:center;gap:8px;padding:6px 10px;border-radius:999px;
font-size:13px;font-weight:600;background:var(--fill);color:var(--muted);white-space:nowrap}
.chip .dot{width:8px;height:8px;border-radius:50%;background:currentColor}
.chip-blue{background:var(--blue-tint);color:var(--blue-ink)}
.chip-red{background:var(--red-tint);color:var(--red-ink)}
.chip-green{background:var(--green-tint);color:var(--green-ink)}
.chip-amber{background:var(--amber-tint);color:var(--amber-ink)}
.badge{font-size:11px;font-weight:700;padding:2px 7px;border-radius:999px;flex-shrink:0;
background:var(--bg);color:var(--muted)}

.wrap{flex-grow:1;width:100%;max-width:1280px;margin:0 auto;
padding:32px clamp(16px,4vw,40px) 56px;display:flex;flex-direction:column;gap:20px}
.intro{display:flex;flex-direction:column;gap:8px}
.meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:4px}

.ring{padding:clamp(18px,2.5vw,24px);display:flex;flex-wrap:wrap;gap:16px 32px;align-items:center}
.ring svg{flex:0 0 auto;width:min(270px,100%);height:auto;overflow:visible}
.seg-content{--seg:#2b50d6}.seg-empathy{--seg:#0f9d76}.seg-loudness{--seg:#e07b12}
.seg-pace{--seg:#8b46c9}.seg-interruptions{--seg:#d6336c}.seg-tone{--seg:#0e93b5}
.radar-bg{fill:#26221c;stroke:#fff;stroke-width:1.5;stroke-linejoin:round}
.radar-bg{fill:var(--bg);stroke:var(--line);stroke-width:1.5;stroke-linejoin:round}
.radar-grid{fill:none;stroke:var(--line);stroke-width:1}
.radar-shape{fill:var(--blue);fill-opacity:.16;stroke:var(--blue);stroke-width:2;stroke-linejoin:round}
.radar-dot{fill:var(--surface);stroke:var(--blue);stroke-width:2}
.radar-badge circle{fill:color-mix(in srgb,var(--seg,var(--muted)) 12%,#fff)}
.radar-badge svg{color:var(--seg,var(--muted));overflow:visible}
.radar-badge.na svg{opacity:.5}
.ring-head{display:flex;align-items:baseline;justify-content:space-between;gap:12px}
.ring-total{color:var(--muted);font-size:13px;font-weight:500}
.ring-total b{font:700 34px var(--font-display);color:var(--ink);margin-right:4px}
@keyframes radar-grow{from{transform:scale(0);opacity:0}to{transform:scale(1);opacity:1}}
@keyframes radar-pop{from{transform:scale(0)}60%{transform:scale(1.15)}to{transform:scale(1)}}
@keyframes radar-fade{from{opacity:0}to{opacity:1}}
.radar-bg,.radar-lines{animation:radar-fade .4s ease-out both}
.radar-shape{transform-origin:0 0;animation:radar-grow .7s cubic-bezier(.2,.8,.2,1.1) .2s both}
.radar-dot,.radar-badge>g{transform-box:fill-box;transform-origin:center;
animation:radar-pop .35s ease-out both}
@media (prefers-reduced-motion:reduce){.radar *{animation:none!important}}
.ring-list{list-style:none;margin:0;padding:0;display:grid;
grid-template-columns:repeat(3,minmax(0,1fr));grid-auto-rows:1fr;gap:10px}
@media (max-width:960px){.ring-list{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:600px){.ring{justify-content:center}}
@media (max-width:420px){.ring-list{grid-template-columns:1fr}}
.ring-list li{padding:10px 14px;border-radius:12px;background:var(--bg);display:grid;grid-template-columns:1fr auto;align-items:baseline;align-content:start;gap:2px 8px}
.ring-list li .small{grid-column:1/-1;font-size:13px}
.ring-list b{font-family:var(--font-display);font-size:22px;font-variant-numeric:tabular-nums}
.ring-list .na b{color:var(--muted)}
.ring-list .eyebrow{display:inline-flex;align-items:center}
.ring-list i{display:inline-grid;place-items:center;margin-right:6px;color:var(--seg,var(--muted))}
.ring-list .na i{color:var(--muted)}
.voice{display:block;margin-top:2px;font-size:12px;color:var(--muted);text-align:right}

.dx{padding:clamp(18px,2.5vw,24px);display:flex;flex-direction:column;gap:14px}
.dx-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px 12px}
.dx-score{display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px}
.dx-score b{font:700 34px var(--font-display);font-variant-numeric:tabular-nums}
.dx-score .of{color:var(--muted);font-size:13px;font-weight:500}
.dx-bar{flex:0 1 320px;height:10px;border-radius:999px;background:var(--fill);overflow:hidden}
.dx-bar i{display:block;height:100%;border-radius:999px;background:var(--blue)}
.dx-feedback{margin:0;font-size:16px;line-height:1.5;max-width:780px}
.dx-grid{display:flex;flex-wrap:wrap;align-items:flex-start;gap:12px}
.dx-box{flex:1 1 280px;min-width:0;padding:12px 14px;border-radius:12px;background:var(--bg);
display:flex;flex-direction:column;gap:4px}
.dx-box p{margin:0;font-size:15px;line-height:1.45}
.dx-said{font-weight:600}
.voice .flag{color:var(--red-ink);font-weight:600}

.layout{display:flex;flex-wrap:wrap;align-items:flex-start;gap:20px}
.facts{flex:1 1 420px;min-width:0;display:flex;flex-direction:column;gap:20px}
.panel{padding:20px;display:flex;flex-direction:column;gap:14px}
.panel-head{display:flex;align-items:baseline;justify-content:space-between;gap:8px}
/* Fact groups and facts open and close (<details>): critical open, the rest closed. */
details.fx>summary{list-style:none;cursor:pointer}
details.fx>summary::-webkit-details-marker{display:none}
.fx-chev{display:inline-flex;flex-shrink:0;transition:transform .15s}
details.fx[open]>summary .fx-chev{transform:rotate(90deg)}
@media (prefers-reduced-motion:reduce){.fx-chev{transition:none}}
.panel.fold{padding:0;display:block}
.fold>details>summary{display:flex;align-items:center;gap:10px;padding:20px}
.fold>details>summary .title-sm{flex-grow:1}
.fold .fx-chev{color:var(--ink)}
.fold .fact-list{padding:0 20px 20px}
.fact-list{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:8px}
.fact{border-radius:10px;background:var(--surface);border:1.5px solid var(--line)}
.fact>details>summary{padding:12px 14px}
.fact .fx-chev{color:var(--muted);margin-top:1px}
.fact-more{display:flex;flex-direction:column;gap:8px;padding:0 14px 12px}
.fact.is-found{background:var(--blue-tint);border-color:var(--blue-tint)}
.fact.is-volunteered{background:var(--bg);border:1.5px dashed var(--line)}
.fact.is-missed{border-color:#f4c3bd}
.fact-top{display:flex;align-items:flex-start;gap:10px}
.fact-icon{display:inline-flex;flex-shrink:0;margin-top:1px}
.is-found .fact-icon{color:var(--blue)}
.is-volunteered .fact-icon{color:var(--muted)}
.is-missed .fact-icon{color:var(--red)}
.fact-body{flex-grow:1;min-width:0;display:flex;flex-direction:column;gap:3px}
.fact-text{margin:0;font-size:15px;line-height:1.4}
.is-found .fact-text{color:var(--blue-ink)}
.fact-cat{font-size:12px;color:var(--muted)}
.q{margin:0 0 0 28px;padding:8px 12px;border-radius:8px;background:var(--surface);
border:1px solid var(--line);font-size:14px;line-height:1.45}
.q b{display:block;font-size:12px;font-weight:600;color:var(--muted);margin-bottom:2px}
.q a{color:inherit}
.hint{margin:0 0 0 28px;font-size:14px;line-height:1.45;color:var(--ink-2)}
.hint b{color:var(--red-ink)}
.why{margin:0 0 0 28px;font-size:13px;line-height:1.45;color:var(--muted)}
.flag{display:inline-block;margin-left:6px;padding:1px 6px;border-radius:999px;
background:var(--amber-tint);color:var(--amber-ink);font-size:11px;font-weight:700}
ul.obj{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:6px;font-size:15px;
line-height:1.45}

.conversation{flex:1 1 420px;min-width:0;position:sticky;top:20px;display:flex;
flex-direction:column;max-height:calc(100vh - 40px)}
.conversation-head{display:flex;align-items:center;justify-content:space-between;gap:12px;
padding:18px 24px;border-bottom:1px solid var(--line)}
.transcript{list-style:none;margin:0;padding:20px 24px;display:flex;flex-direction:column;
gap:14px;overflow-y:auto}
.msg{display:flex;flex-direction:column;gap:4px;scroll-margin:20px}
.msg-doctor{align-items:flex-end}
.msg-patient{align-items:flex-start}
.msg .who{font-size:12px;color:var(--muted)}
.bubble{max-width:85%;font-size:15px;line-height:1.45;padding:10px 14px;white-space:pre-wrap}
.msg-doctor .bubble{background:var(--blue);color:#fff;border-radius:16px 16px 4px 16px}
.msg-patient .bubble{background:var(--fill);color:var(--ink);border-radius:16px 16px 16px 4px}
.msg:target .bubble{box-shadow:0 0 0 3px var(--blue-soft)}

.empty{padding:40px;text-align:center;display:flex;flex-direction:column;gap:14px;
align-items:center}
.session-list{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:10px}
.session-row{display:flex;align-items:center;gap:14px;padding:16px;border-radius:12px;
background:var(--surface);border:1.5px solid var(--line);color:inherit;text-decoration:none}
.session-row:hover{border-color:var(--blue-soft)}
.session-row-text{flex-grow:1;min-width:0;display:flex;flex-direction:column;gap:3px}
.session-row-name{font-size:16px;font-weight:600}
.footnote{margin:0;font-size:13px;color:var(--muted)}
.tests{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:8px}
.test>details>summary{padding:12px 14px}
.test-more{display:flex;flex-direction:column;gap:6px;padding:0 14px 12px}
.test .fx-chev{color:var(--muted);margin-top:1px}
.tests-none{margin:0;padding:0 20px 20px}
.test.is-missed{padding:12px 14px}
.test{border-radius:10px;border:1.5px solid var(--line);display:flex;
flex-direction:column;gap:6px}
.test.is-missed{border-color:#f4c3bd}
/* Key tests green, other tests grey; a key test never ordered stays red. */
.test.is-key{background:var(--green-tint);border-color:var(--green-soft)}
.test.is-key .test-name{color:var(--green-ink)}
.test.is-other{background:var(--bg);border-color:var(--line)}
.test.is-other .test-name{color:var(--ink-2)}
.badge-key{background:var(--green);color:#fff}
.test-top{display:flex;align-items:flex-start;gap:10px}
.test.is-key .fact-icon{color:var(--green)}
.test.is-other .fact-icon{color:var(--muted)}
.test.is-missed .fact-icon{color:var(--red)}
.test-name{flex-grow:1;font-weight:600;font-size:15px}
.test-result{margin:0 0 0 28px;font-size:14px;line-height:1.45;color:var(--ink-2)}
.test-imgs{display:flex;flex-wrap:wrap;gap:10px;margin-left:28px}
.test-imgs figure{margin:0;max-width:220px;font-size:12px;color:var(--muted)}
.test-imgs img{display:block;width:100%;border-radius:8px;border:1px solid var(--line)}
/* Below <main>, which grows, so it sits at the bottom of the page however short the content. */
.page-foot{width:100%;max-width:1280px;margin:0 auto;padding:16px clamp(16px,4vw,40px);line-height:1.45}
.image-sources{padding-top:0;font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:6px}
.image-sources p{margin:0}
.image-sources ol{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:4px}
.image-sources a,.source-ref{color:inherit;overflow-wrap:anywhere}
.image-sources li:target{color:var(--ink)}
.feel-head{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:12px}
.feel-head p{margin:4px 0 0}
.feel-legend{display:flex;flex-wrap:wrap;gap:6px}
.fchip{display:inline-flex;align-items:center;gap:7px;padding:5px 10px 5px 8px;border-radius:999px;
font-size:13px;font-weight:600;background:var(--fill);color:var(--ink-2);cursor:pointer;
user-select:none;transition:opacity .15s,background .15s}
.fchip input{position:absolute;opacity:0;pointer-events:none}
.fchip i{width:14px;height:3px;border-radius:2px}
.fchip:has(input:not(:checked)){opacity:.45;background:transparent;box-shadow:inset 0 0 0 1px var(--line)}
.fchip:has(input:focus-visible){outline:2px solid var(--blue);outline-offset:2px}
.fchart{position:relative}
.fchart svg{display:block;width:100%;height:auto;overflow:visible}
.fgrid{stroke:var(--line);stroke-width:1}
.fgrid.mid{stroke-dasharray:3 5}
.faxis{font:500 12px var(--font);fill:var(--muted)}
.faxis-link:hover .faxis{fill:var(--blue-ink)}
.fline{fill:none;stroke-width:2.6;stroke-linecap:round;stroke-linejoin:round;
stroke-dasharray:1;stroke-dashoffset:1;animation:fdraw 1.1s cubic-bezier(.3,.7,.2,1) .1s forwards}
.fend{font:600 12.5px var(--font);fill:var(--ink-2)}
@keyframes fdraw{to{stroke-dashoffset:0}}
@media (prefers-reduced-motion:reduce){.fline{animation:none;stroke-dashoffset:0}}
.fcol{position:absolute;top:0;bottom:0}
.fcol::before{content:"";position:absolute;left:50%;top:4%;bottom:11%;border-left:1px dashed var(--muted);
opacity:0;transition:opacity .12s}
.fdot{position:absolute;left:50%;width:10px;height:10px;border-radius:50%;
transform:translate(-50%,-50%) scale(.4);border:2px solid #fff;box-shadow:0 1px 3px rgba(20,23,28,.25);
opacity:0;transition:opacity .12s,transform .12s}
.ftip{position:absolute;top:2%;left:calc(50% + 14px);z-index:2;width:250px;padding:12px 14px;
border-radius:12px;background:var(--surface);border:1px solid var(--line);
box-shadow:0 10px 30px rgba(20,23,28,.12);font-size:13px;line-height:1.4;
opacity:0;visibility:hidden;transform:translateY(4px);transition:opacity .12s,transform .12s;
pointer-events:none}
.fcol.flip .ftip{left:auto;right:calc(50% + 14px)}
.fcol:hover::before,.fcol:hover .fdot{opacity:1}
.fcol:hover .fdot{transform:translate(-50%,-50%) scale(1)}
.fcol:hover .ftip{opacity:1;visibility:visible;transform:none}
.ftip b{display:block;font-size:12px;color:var(--muted);font-weight:600}
.ftip q{display:block;margin:2px 0 6px;color:var(--ink)}
.ftip em{display:block;margin-bottom:8px;color:var(--ink-2)}
.ftip ul{list-style:none;margin:0;padding:8px 0 0;border-top:1px solid var(--line);
display:flex;flex-direction:column;gap:3px}
.ftip li{display:flex;align-items:center;gap:8px}
.ftip li i{width:8px;height:8px;border-radius:50%;flex-shrink:0}
.ftip li span{flex-grow:1}
.ftip li strong{font-variant-numeric:tabular-nums}
.ftip li small{width:34px;text-align:right;color:var(--muted);font-variant-numeric:tabular-nums}
.feel-table summary{cursor:pointer;font-size:13px;color:var(--muted)}
.feel-table table{margin-top:10px;border-collapse:collapse;font-size:13px;
font-variant-numeric:tabular-nums}
.feel-table th,.feel-table td{padding:4px 10px;text-align:right;border-bottom:1px solid var(--line)}
.feel-table th:first-child{text-align:left}
@media (max-width:640px){.ftip{width:200px}.fend{display:none}}
@media (max-width:900px){.conversation{position:static;max-height:none}}
"""

_FONTS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;'
    '700&family=Space+Grotesk:wght@500;600;700&display=swap">'
)

# Same marks as frontend/src/icons.tsx.
_LOGO = (
    '<svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">'
    '<rect width="28" height="28" rx="8" fill="#2B50D6"/><path d="M7 15h4l2-5 3 9 2-4h3" '
    'fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)
_CHECK = (
    '<svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10" fill="currentColor"/><path d="M7.5 12.5l3 3 6-6.5" '
    'fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)
_CROSS = (
    '<svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10" fill="currentColor"/><path d="M8.5 8.5l7 7M15.5 8.5l-7 7" '
    'fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/></svg>'
)
_CHEVRON = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#9aa1ac" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M9 6l6 6-6 6"/></svg>'
)


def _chev(size: int) -> str:
    """The open/close arrow of a <details> summary; turns down when open (see .fx-chev)."""
    return (
        f'<span class="fx-chev"><svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" '
        'aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg></span>'
    )


def _page(title: str, body: str, head_extra: str = "") -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} · PatienOS</title>{head_extra}{_FONTS}<style>{_CSS}</style></head>
<body><div class="page">
<header class="topbar"><div class="topbar-inner">
<a class="brand" href="{APP_URL}">{_LOGO}<span class="brand-name">PATIENOS</span></a>
<a class="btn-dark" href="{APP_URL}">Back to cases</a>
</div></header>
{body}
</div></body></html>
"""


def _quote(label: str, turn: int | None, text: str | None, verified: bool) -> str:
    if not text:
        return ""
    where = f' · <a href="#t{turn}">turn {turn}</a>' if turn else ""
    flag = "" if verified else '<span class="flag">⚠ not found verbatim in transcript</span>'
    return f'<blockquote class="q"><b>{label}{where}{flag}</b>“{escape(text)}”</blockquote>'


# Fixed colour per feeling (entity, never rank), from the dataviz categorical palette.
# Order checked with its validator: neighbours stay apart, also for colour-blind eyes.
_FEELING_COLORS = {
    "trust": "#257de0", "fear": "#f47230", "sadness": "#6a4ce2", "anger": "#ec4647",
    "energy": "#00b894", "confusion": "#f2a600", "hope": "#008a17", "shame": "#ee7fac",
}
_W, _H, _PL, _PR, _PT, _PB = 1000, 300, 34, 92, 12, 34  # viewBox and plot padding


def _feelings_chart(points: list[FeelingPoint], transcript: list[Turn]) -> str:
    """Line chart of the feelings per doctor turn: inline SVG, hover and toggles in pure CSS."""
    if len(points) < 2:
        return ""
    names = [f for f in _FEELING_COLORS if f in FEELINGS]
    n = len(points)
    step = (_W - _PL - _PR) / (n - 1)
    xs = [_PL + i * step for i in range(n)]

    def y(v: float) -> float:
        return _PT + (1 - max(0.0, min(100.0, v)) / 100) * (_H - _PT - _PB)

    def val(p: FeelingPoint, f: str) -> float:
        return p.values.get(f, 0.0)

    # Show the four that moved most; the rest are one tap away in the legend.
    spread = {f: max(val(p, f) for p in points) - min(val(p, f) for p in points) for f in names}
    shown = set(sorted(names, key=lambda f: -spread[f])[:4])

    grid = "".join(
        f'<line class="fgrid{" mid" if v in (25, 75) else ""}" x1="{_PL}" x2="{_W - _PR}" '
        f'y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
        + (f'<text class="faxis" x="{_PL - 10}" y="{y(v) + 4:.1f}" text-anchor="end">{v}</text>'
           if v in (0, 50, 100) else "")
        for v in (0, 25, 50, 75, 100)
    )
    every = max(1, -(-n // 14))  # at most ~14 x labels
    ticks = "".join(
        f'<a class="faxis-link" href="#t{p.turn}"><text class="faxis" x="{xs[i]:.1f}" '
        f'y="{_H - 10}" text-anchor="middle">{"Start" if p.turn == 0 else p.turn}</text></a>'
        for i, p in enumerate(points) if p.turn and (i % every == 0 or i == n - 1)
    ) + f'<text class="faxis" x="{xs[0]:.1f}" y="{_H - 10}" text-anchor="middle">Start</text>'

    lines, ends = [], []
    for f in names:
        pts = [(xs[i], y(val(p, f))) for i, p in enumerate(points)]
        d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            m = (x0 + x1) / 2  # flat tangents at each point: smooth, never overshoots 0-100
            d += f" C{m:.1f},{y0:.1f} {m:.1f},{y1:.1f} {x1:.1f},{y1:.1f}"
        lines.append(
            f'<path class="fline s-{f}" pathLength="1" stroke="{_FEELING_COLORS[f]}" d="{d}"/>'
        )
        ends.append([pts[-1][1], f])
    ends.sort()
    for i in range(1, len(ends)):  # nudge end labels apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 14)
    labels = "".join(
        f'<text class="fend s-{f}" x="{xs[-1] + 10:.1f}" y="{ly + 4:.1f}">{f.capitalize()}</text>'
        for ly, f in ends
    )

    said = {t.index: t.text for t in transcript}
    cols = []
    for i, p in enumerate(points):
        rows = []
        for f in names:
            delta = "" if i == 0 else f"{val(p, f) - val(points[i - 1], f):+.0f}"
            rows.append(
                f'<li class="s-{f}"><i style="background:{_FEELING_COLORS[f]}"></i>'
                f"<span>{f.capitalize()}</span><strong>{val(p, f):.0f}</strong>"
                f"<small>{'' if delta in ('+0', '-0') else delta}</small></li>"
            )
        text = said.get(p.turn, "")
        if len(text) > 110:
            text = text[:110] + "…"
        head = (
            "<b>Start of the consultation</b>" if p.turn == 0
            else f"<b>Turn {p.turn} · you said</b><q>{escape(text)}</q>"
        )
        note = f"<em>{escape(p.note)}</em>" if p.note else ""
        dots = "".join(
            f'<i class="fdot s-{f}" style="top:{y(val(p, f)) / _H * 100:.2f}%;'
            f'background:{_FEELING_COLORS[f]}"></i>'
            for f in names
        )
        left = (xs[i] - step / 2) / _W * 100
        cols.append(
            f'<div class="fcol{" flip" if i > n / 2 else ""}" '
            f'style="left:{left:.2f}%;width:{step / _W * 100:.2f}%">{dots}'
            f'<div class="ftip" role="tooltip">{head}{note}<ul>{"".join(rows)}</ul></div></div>'
        )

    chips = "".join(
        f'<label class="fchip"><input type="checkbox" id="fx-{f}"'
        f'{" checked" if f in shown else ""}><i style="background:{_FEELING_COLORS[f]}"></i>'
        f"{f.capitalize()}</label>"
        for f in names
    )
    toggles = "".join(f".feel:has(#fx-{f}:not(:checked)) .s-{f}{{display:none}}" for f in names)
    head_row = "".join(f"<th>{'Start' if p.turn == 0 else p.turn}</th>" for p in points)
    body_rows = "".join(
        f"<tr><th>{f.capitalize()}</th>"
        + "".join(f"<td>{val(p, f):.0f}</td>" for p in points)
        + "</tr>"
        for f in names
    )
    return f"""<section class="card panel feel" aria-labelledby="h-feel"><style>{toggles}</style>
<div class="feel-head"><div><h2 id="h-feel" class="title-sm">How the patient felt</h2>
<p class="muted small">Each feeling from 0 to 100 after each of your turns. Hover a turn to see why.</p>
</div><div class="feel-legend" role="group" aria-label="Feelings shown">{chips}</div></div>
<div class="fchart"><svg viewBox="0 0 {_W} {_H}" role="img"
aria-label="The patient's feelings over the consultation">{grid}{ticks}{"".join(lines)}{labels}</svg>
{"".join(cols)}</div>
<details class="feel-table"><summary>Show as a table</summary><div style="overflow-x:auto"><table>
<thead><tr><th>Turn</th>{head_row}</tr></thead><tbody>{body_rows}</tbody></table></div></details>
</section>"""


def _fact(r: FactResult) -> str:
    volunteered = r.uncovered and not r.student_quote
    if not r.uncovered:
        state, icon, badge = "is-missed", _CROSS, '<span class="chip chip-red">Missed</span>'
    elif volunteered:
        state, icon, badge = "is-volunteered", _CHECK, '<span class="badge">Unprompted</span>'
    else:
        state, icon, badge = "is-found", _CHECK, ""
    category = CATEGORY_LABELS.get(r.category, r.category)
    # Closed, a fact is one line (icon, text, category, badge); open, it shows the evidence.
    parts = [
        f'<li class="fact {state}"><details class="fx">'
        f'<summary class="fact-top"><span class="fact-icon">{icon}</span>',
        f'<span class="fact-body"><span class="fact-text">{escape(r.fact)}</span>',
        f'<span class="fact-cat">{escape(category)}</span></span>{badge}{_chev(18)}</summary>',
        '<div class="fact-more">',
    ]
    if r.uncovered:
        if volunteered:
            parts.append(
                '<p class="why">The patient said this without being asked, so it shows '
                "here but isn't something you uncovered.</p>"
            )
        else:
            parts.append(
                _quote("You asked", r.student_turn, r.student_quote, r.student_quote_verified)
            )
        parts.append(
            _quote("Patient said", r.patient_turn, r.patient_quote, r.patient_quote_verified)
        )
    else:
        parts.append(
            _quote("Closest question", r.student_turn, r.student_quote, r.student_quote_verified)
        )
        parts.append(f'<p class="hint"><b>How to uncover it:</b> {escape(r.reveal_when)}</p>')
    if r.rationale:
        parts.append(f'<p class="why">{escape(r.rationale)}</p>')
    parts.append("</div></details></li>")
    return "\n".join(parts)


def _image_sources(orders: list[OrderedTest]) -> list[str]:
    """Citations of the test images, unique, in the order they first appear."""
    return list(dict.fromkeys(i.source for o in orders for i in o.images))


def _linkify(text: str) -> str:
    """Escaped text with its https:// addresses as links."""
    return re.sub(
        r"(https?://\S+)",
        lambda m: f'<a href="{m.group(1)}" target="_blank" rel="noreferrer">{m.group(1)}</a>',
        escape(text),
    )


def _sources_footer(sources: list[str]) -> str:
    """'Image sources' at the bottom of the page: the citations and the dataset credit."""
    if not sources:
        return ""
    items = "".join(f'<li id="source-{n}">{_linkify(s)}</li>' for n, s in enumerate(sources, 1))
    return (
        '<footer class="image-sources page-foot"><p class="eyebrow">Image sources</p>'
        f"<ol>{items}</ol><p>Images from the MultiCaRe dataset (de-identified PubMed Central "
        'case reports), <a href="https://doi.org/10.5281/zenodo.10079369" target="_blank" '
        'rel="noreferrer">doi:10.5281/zenodo.10079369</a>. They show other patients, chosen to '
        "match this case.</p></footer>"
    )


def _tests_panel(orders: list[OrderedTest], keys: list[KeyTest]) -> str:
    """Tests ordered during the talk (with their results), then key tests never ordered."""
    sources = _image_sources(orders)
    if not orders and not keys:
        return ""
    key_ids = {k.id for k in keys}
    rows = []
    for o in orders:
        key = o.id in key_ids
        badge = '<span class="badge badge-key">Key test</span>' if key else ""
        imgs = "".join(
            f'<figure><img src="{escape(i.url)}" alt="{escape(i.caption or o.name)}" loading="lazy">'
            f"<figcaption>{escape(i.caption or '')} "
            f'<a class="source-ref" href="#source-{sources.index(i.source) + 1}">'
            f"[{sources.index(i.source) + 1}]</a></figcaption></figure>"
            for i in o.images
        )
        rows.append(
            f'<li class="test {"is-key" if key else "is-other"}"><details class="fx">'
            f'<summary class="test-top"><span class="fact-icon">{_CHECK}</span>'
            f'<span class="test-name">{escape(o.name)}</span>{badge}'
            f'<span class="muted small">turn {o.turn}</span>{_chev(18)}</summary>'
            f'<div class="test-more"><p class="test-result">{escape(o.result)}</p>'
            + (f'<div class="test-imgs">{imgs}</div>' if imgs else "")
            + "</div></details></li>"
        )
    for k in keys:
        if k.turn is None:
            rows.append(
                f'<li class="test is-missed"><div class="test-top"><span class="fact-icon">{_CROSS}</span>'
                f'<span class="test-name">{escape(k.name)}</span>'
                '<span class="chip chip-red">Key test not ordered</span></div></li>'
            )
    done = sum(k.turn is not None for k in keys)
    count = (
        f'<span class="muted small">{done} of {len(keys)} key tests ordered</span>' if keys else ""
    )
    body = (
        f'<ul class="fact-list tests">{"".join(rows)}</ul>'
        if rows
        else '<p class="muted small tests-none">No tests ordered.</p>'
    )
    return (
        '<section class="card panel fold" aria-labelledby="h-tests"><details class="fx" open>'
        f'<summary>{_chev(20)}<h2 id="h-tests" class="title-sm">Tests</h2>{count}</summary>'
        f"{body}</details></section>"
    )


# 24x24 stroke glyphs, one per score dimension (see RingSegment.key).
_SEG_ICONS = {
    "content": '<path d="M6 7h12M6 12h12M6 17h7"/>',
    "empathy": '<path d="M12 19s-7-4.2-7-9.5A3.8 3.8 0 0 1 12 7.3a3.8 3.8 0 0 1 7 2.2C19 14.8 12 19 12 19z"/>',
    "loudness": '<path d="M5 10v4h3l4 3.5v-11L8 10z"/><path d="M16 9.5a3.5 3.5 0 0 1 0 5"/>',
    "pace": '<path d="M5 16a7 7 0 1 1 14 0"/><path d="M12 16l3-4"/>',
    "interruptions": '<path d="M5 9h14M5 15h14"/><path d="M16 6l3 3M8 18l-3-3"/>',
    "tone": '<path d="M3 12c2-5 4-5 6 0s4 5 6 0 4-5 6 0"/>',
}


def _seg_icon(key: str, size: int = 18) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{_SEG_ICONS.get(key, "<circle cx=\"12\" cy=\"12\" r=\"4\"/>")}</svg>')


def _score_ring(segs: list[RingSegment]) -> str:
    """Radar polygon, one axis per dimension; the filled shape reaches each axis's score."""
    if not segs:
        return ""
    n, R = len(segs), 80

    def pt(i: int, r: float) -> tuple[float, float]:
        a = 2 * math.pi * i / n - math.pi / 2  # first axis points up
        return r * math.cos(a), r * math.sin(a)

    def poly(rs: list[float]) -> str:
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, r) for i, r in enumerate(rs)))

    grid = "".join(f'<polygon class="radar-grid" points="{poly([R * k / 5] * n)}"/>' for k in range(1, 5))
    spokes = "".join(f'<line class="radar-grid" x2="{x:.1f}" y2="{y:.1f}"/>' for x, y in (pt(i, R) for i in range(n)))
    vals = [R * (s.score or 0) / 100 for s in segs]
    dots, badges = [], []
    for i, s in enumerate(segs):
        x, y = pt(i, vals[i])
        bx, by = pt(i, R + 30)
        delay = f'style="animation-delay:{0.45 + 0.07 * i:.2f}s"'
        tip = f"<title>{escape(s.label)}: {'not measured' if s.score is None else f'{s.score:.0f}'}</title>"
        if s.score is not None:
            dots.append(f'<circle class="radar-dot" cx="{x:.1f}" cy="{y:.1f}" r="4" {delay}>{tip}</circle>')
        cls = f"seg-{s.key}" if s.score is not None else "na"
        badges.append(
            f'<g class="radar-badge {cls}" transform="translate({bx:.1f} {by:.1f})">{tip}'
            f'<g {delay}><circle r="18"/><g transform="translate(-11 -11)">{_seg_icon(s.key, 22)}</g>'
            f'</g></g>'
        )
    total = overall_score(segs)
    items = "".join(
        f'<li class="{f"seg-{s.key}" if s.score is not None else "na"}"><span class="eyebrow">'
        f'<i>{_seg_icon(s.key, 18)}</i>{escape(s.label)}</span>'
        f'<b>{"–" if s.score is None else f"{s.score:.0f}"}</b>'
        f'<span class="muted small">{escape(s.detail)}</span></li>'
        for s in segs
    )
    return f"""<section class="card ring" aria-labelledby="h-ring">
<svg class="radar" viewBox="-135 -135 270 270" role="img" aria-label="Overall {total or 0:.0f} of 100">
<polygon class="radar-bg" points="{poly([R] * n)}"/>
<g class="radar-lines">{grid}{spokes}</g>
<polygon class="radar-shape" points="{poly(vals)}"/>
{"".join(dots)}{"".join(badges)}</svg>
<div style="flex:1 1 300px;display:flex;flex-direction:column;gap:12px">
<div class="ring-head"><h2 id="h-ring" class="title-sm" title="Overall = mean of the measured scores. Voice scores need a voice call.">How it went</h2>
<span class="ring-total"><b>{"–" if total is None else f"{total:.0f}"}</b>/100 overall</span></div>
<ul class="ring-list">{items}</ul>
</div></section>"""


def _voice_line(d: DeliveryTurn | None) -> str:
    if d is None:
        return ""
    bits = []
    if d.wpm is not None and d.words >= 6:
        bits.append(f'<span class="{"flag" if d.wpm >= FAST_WPM else ""}">{d.wpm:.0f} wpm</span>')
    if d.loudness is not None:
        flag = d.loudness >= LOUD_DB or d.loudness <= QUIET_DB
        bits.append(f'<span class="{"flag" if flag else ""}">{d.loudness:+.0f} dB</span>')
    if d.pauses:
        bits.append(f"{d.pauses} pause{'s' if d.pauses > 1 else ''}")
    if d.tone:
        bits.append(f'<span class="{"flag" if d.tone == "frustrated" else ""}">{escape(d.tone)}</span>')
    if d.interrupted:
        bits.append('<span class="flag">talked over patient</span>')
    return f'<span class="voice">{" · ".join(bits)}</span>' if bits else ""


_VERDICTS = {
    Verdict.correct: ("Correct", "chip-green"),
    Verdict.partially_correct: ("Partly correct", "chip-amber"),
    Verdict.differential: ("A differential", "chip-amber"),
    Verdict.incorrect: ("Incorrect", "chip-red"),
}


def _diagnosis_card(d: DiagnosisGrade | None) -> str:
    """The suspected diagnosis the student typed after the call, and its grade."""
    if d is None:
        return ""
    label, tone = _VERDICTS[d.verdict]
    diffs = (
        f'<p class="muted small">Differentials: {escape(", ".join(d.differentials))}</p>'
        if d.differentials
        else ""
    )
    return f"""<section class="card dx" aria-labelledby="h-dx">
<div class="dx-head"><h2 id="h-dx" class="title-sm">Your diagnosis</h2>
<span class="chip {tone}">{label}</span></div>
<div class="dx-score"><span><b>{d.closeness}</b><span class="of">/100</span></span>
<div class="dx-bar" role="img" aria-label="{d.closeness} of 100"><i style="width:{d.closeness}%"></i></div>
</div>
<p class="dx-feedback">{escape(d.feedback)}</p>
<div class="dx-grid">
<div class="dx-box"><span class="eyebrow">You said</span><p class="dx-said">{escape(d.text)}</p></div>
<div class="dx-box"><span class="eyebrow">Case diagnosis</span><p>{escape(d.case_diagnosis)}</p>{diffs}</div>
</div>
</section>"""


def render_dashboard(report: DebriefReport, diagnosis: DiagnosisGrade | None = None) -> str:
    panels = []
    for imp in Importance:
        group = [r for r in report.facts if r.importance == imp]
        if not group:
            continue
        # Missed first: that's what the student needs to learn from.
        group.sort(key=lambda r: r.uncovered)
        t = report.by_importance[imp]
        items = "\n".join(_fact(r) for r in group)
        # Critical facts start open; the other groups start closed, their count still visible.
        is_open = " open" if imp == Importance.critical else ""
        panels.append(
            f'<section class="card panel fold" aria-labelledby="h-{imp.value}">'
            f'<details class="fx"{is_open}><summary>{_chev(20)}'
            f'<h2 id="h-{imp.value}" class="title-sm">{_LABELS[imp]} facts</h2>'
            f'<span class="muted small">{t.uncovered} of {t.total} uncovered</span></summary>'
            f'<ul class="fact-list">{items}</ul></details></section>'
        )
    if tests := _tests_panel(report.orders, report.key_tests):
        panels.append(tests)
    if report.learning_objectives:
        items = "".join(f"<li>{escape(x)}</li>" for x in report.learning_objectives)
        panels.append(
            '<section class="card panel"><h2 class="title-sm">Learning objectives</h2>'
            f'<ul class="obj">{items}</ul></section>'
        )

    # ponytail: k-th measured doctor turn = k-th doctor message; an unmeasured turn shifts it
    doctor_turns = [t.index for t in report.transcript if t.speaker == "Doctor"]
    voice = dict(zip(doctor_turns, report.delivery))
    transcript = "\n".join(
        f'<li class="msg {"msg-doctor" if t.speaker == "Doctor" else "msg-patient"}" id="t{t.index}">'
        f'<span class="who">{"You" if t.speaker == "Doctor" else "Patient"} · turn {t.index}</span>'
        f'<span class="bubble">{escape(t.text)}</span>{_voice_line(voice.get(t.index))}</li>'
        for t in report.transcript
    )
    date = report.created_at[:16].replace("T", " ")

    body = f"""<main class="wrap">
<div class="intro">
<p class="eyebrow">Session debrief</p>
<h1 class="display">{escape(report.case_title)}</h1>
<div class="meta">
<span class="chip">Personality: {escape(report.personality_id)}</span>
<span class="chip">{len(report.transcript)} turns</span>
<span class="chip">{escape(date)}</span>
</div>
</div>

{_score_ring(report.ring or ring_scores(report.overall, report.feelings, report.delivery))}

{_diagnosis_card(diagnosis)}

{_feelings_chart(report.feelings, report.transcript)}

<div class="layout">
<div class="facts">
{"".join(panels)}
</div>
<section class="card conversation" aria-labelledby="conversation-title">
<div class="conversation-head">
<h2 id="conversation-title" class="title-sm">Conversation</h2>
<span class="chip">{len(report.transcript)} turns</span>
</div>
<ol class="transcript">{transcript}</ol>
</section>
</div>
</main>
<p class="footnote page-foot">Judged by {escape(report.model)}. Counts come from the case's importance
labels; quotes marked ⚠ could not be matched to the transcript. Session
{escape(report.session_id)}.</p>
{_sources_footer(_image_sources(report.orders))}"""
    return _page("Session debrief", body)


def render_index(sessions: list[str]) -> str:
    """The list at /debrief, newest first."""
    if sessions:
        rows = "".join(
            f'<li><a class="session-row" href="/debrief/{escape(s)}">'
            f'<span class="session-row-text"><span class="session-row-name">{escape(s)}</span>'
            f"</span>{_CHEVRON}</a></li>"
            for s in sessions
        )
        content = f'<ul class="session-list">{rows}</ul>'
    else:
        content = (
            '<div class="card empty"><p class="muted">No debriefs yet. Finish a consultation '
            f'first.</p><a class="btn-primary" href="{APP_URL}">Start a consultation</a></div>'
        )
    body = (
        '<main class="wrap"><div class="intro"><h1 class="display">Session debriefs</h1>'
        f"</div>{content}</main>"
    )
    return _page("Session debriefs", body)


def render_pending() -> str:
    """Shown while the debrief is still being prepared; reloads itself."""
    body = (
        '<main class="wrap"><div class="card empty">'
        '<span class="chip chip-blue"><span class="dot" aria-hidden="true"></span>Preparing</span>'
        '<h1 class="title-sm">Your debrief is being prepared</h1>'
        '<p class="muted">This takes a few seconds after the consultation ends. '
        "The page refreshes on its own.</p></div></main>"
    )
    return _page("Preparing debrief", body, '<meta http-equiv="refresh" content="4">')
