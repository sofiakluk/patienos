"""Renders debrief pages as self-contained HTML (no build step).

The look matches the web app in `frontend/` ("Clinical Light": cool grey ground,
white cards, one blue accent, Space Grotesk headings), so moving from a
consultation to its debrief feels like one product. The layout mirrors the live
session screen: what was found on the left, the conversation on the right.

The report page is written next to the JSON in `debriefs/` and served by the
voice server at `/debrief/{session_id}`; the index and "still preparing" pages
are served at `/debrief` and until the call's data is saved.

The page builds itself top to bottom. While the OSCE examiner marks the
consultation (`status="pending"`, patienos.examiner) its places show a loading
circle and skeletons; `_JS` polls and swaps the changed `data-live` elements in.
The score card is the OSCE mark sheet (patienos.osce). All motion is off under
`prefers-reduced-motion`.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from html import escape

from patienos.debrief import (
    DebriefReport,
    KeyTest,
    FactResult,
    FeelingPoint,
    Turn,
)
from patienos.delivery import FAST_WPM, LOUD_DB, QUIET_DB, DeliveryTurn
from patienos.diagnosis import DiagnosisGrade, Verdict
from patienos.facts import CATEGORY_LABELS
from patienos.investigations import OrderedTest
from patienos.models import FEELINGS, Importance
from patienos.osce import RATINGS, OsceScore, Section, fmt, osce_score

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
.seg-intro{--seg:#0e93b5}.seg-hpc{--seg:#2b50d6}.seg-background{--seg:#8b46c9}.seg-ice{--seg:#e07b12}
.seg-communication{--seg:#0f9d76}.seg-closing{--seg:#d6336c}.seg-reasoning{--seg:#b54708}
.seg-patient{--seg:#c2255c}
.ring-list.osce{grid-template-columns:repeat(2,minmax(0,1fr))}
@media (max-width:420px){.ring-list.osce{grid-template-columns:1fr}}
.ring-list.osce i{flex-shrink:0}
.ring-list b small{font-size:13px;font-weight:500;color:var(--muted)}
.ring-total{display:inline-flex;align-items:center;gap:8px}
.ring-total .wait-label{font-size:14px;color:var(--blue-ink);font-weight:600}
.marks{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;padding:0 20px 8px}
@media (max-width:760px){.marks{grid-template-columns:1fr}}
.mark-sec{padding:12px 14px;border-radius:12px;background:var(--bg);display:flex;flex-direction:column;gap:8px}
.mark-sec h3{display:flex;justify-content:space-between;gap:8px}
.mark-sec ul{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:6px}
.mark{display:flex;align-items:flex-start;gap:10px;padding:8px 10px;border-radius:8px;
background:var(--surface);border-left:3px solid var(--line)}
.mark-text{flex-grow:1;min-width:0;display:flex;flex-direction:column;gap:1px;font-size:14px}
.mark b{font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}
.mark.full{border-left-color:var(--green)}.mark.part{border-left-color:#e0a030}
.mark.none{border-left-color:var(--red)}.mark.na{opacity:.6}.mark.pend{border-left-color:var(--blue-soft)}
.mark .skel{width:30px;height:14px}
.marks-note{padding:4px 20px 20px}
.exam{padding:clamp(18px,2.5vw,24px);display:flex;flex-direction:column;gap:14px}
.exam-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px 12px}
.exam-cols{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
@media (max-width:760px){.exam-cols{grid-template-columns:1fr}}
.exam-col{padding:12px 14px;border-radius:12px;background:var(--bg);display:flex;flex-direction:column;gap:8px}
.exam-col ul{margin:0;padding-left:18px;display:flex;flex-direction:column;gap:6px;font-size:15px;line-height:1.45}
.exam-col a{color:inherit}
.exam-wait{display:flex;align-items:center;gap:16px}
.exam-wait p{margin:0}
.exam-wait .skel{width:min(420px,60vw)}
.exam-wait .skel+.skel{width:min(300px,45vw);margin-top:8px}
.loader{display:inline-block;flex-shrink:0;width:var(--size,48px);height:var(--size,48px)}
.loader svg{display:block;width:100%;height:100%}
.loader circle{fill:none;stroke-width:4.5}
.loader-track{stroke:var(--blue-tint)}
.loader-arc{stroke:var(--blue);stroke-linecap:round;stroke-dasharray:34 86}
.loading-page{display:flex;flex-direction:column;align-items:center;gap:14px}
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
.fline{fill:none;stroke-width:2.6;stroke-linecap:round;stroke-linejoin:round}
.fend{font:600 12.5px var(--font);fill:var(--ink-2)}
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
.fgate line{stroke:var(--g);stroke-width:2;stroke-opacity:.7}
.fgate circle{fill:var(--g)}
.fgate{animation:fade 1s ease 3.6s backwards}
.fgate-note{margin:0 0 8px;padding:8px 10px;border-radius:8px;border-left:3px solid var(--g);
background:color-mix(in srgb,var(--g) 9%,#fff)}
.fgate-note b{display:flex;align-items:center;gap:6px;color:var(--g);font-size:12px}
.fgate-note q{display:inline;margin:0}
.fchart .fgate-note svg{display:inline;width:14px;height:14px;flex-shrink:0}
.feel-table summary{cursor:pointer;font-size:13px;color:var(--muted)}
.feel-table table{margin-top:10px;border-collapse:collapse;font-size:13px;
font-variant-numeric:tabular-nums}
.feel-table th,.feel-table td{padding:4px 10px;text-align:right;border-bottom:1px solid var(--line)}
.feel-table th:first-child{text-align:left}
@media (max-width:640px){.ftip{width:200px}.fend{display:none}}
@media (max-width:900px){.conversation{position:relative;top:0;max-height:none}}

.feedback{display:flex;flex-direction:column;gap:20px}
.panel>p{margin:0}
.skel{display:block;height:12px;border-radius:6px;
background:linear-gradient(90deg,var(--fill) 30%,#dde4f6 50%,var(--fill) 70%) 0 0/300% 100%}
.ring-list .skel{width:34px;height:18px;align-self:center}
.skel-fact{display:flex;align-items:flex-start;gap:10px;padding:12px 14px}
.skel-fact>.skel{width:18px;height:18px;border-radius:50%;flex-shrink:0}
.skel-fact div{flex-grow:1;display:flex;flex-direction:column;gap:8px;padding:3px 0}
.skel-fact div .skel+.skel{width:38%;height:9px}
.ring-total b{font-variant-numeric:tabular-nums}
.ring-total b.wait{color:var(--blue-soft)}
.radar-badge{transition:opacity .8s}
.radar-badge.wait{opacity:.45}
html{overflow-anchor:none}
.wrap{overflow-x:clip}
.word{display:inline-block}
.ring-list li .meter{grid-column:1/-1;display:block;height:4px;margin-top:6px;border-radius:2px;
background:var(--line);overflow:hidden}
.meter::after{content:"";display:block;width:var(--v);height:100%;border-radius:2px;background:var(--seg)}
@media screen and (prefers-reduced-motion:no-preference){
.loader svg{animation:spin 1s linear infinite}
.loader-arc{animation:arc 1.6s ease-in-out infinite}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes arc{0%{stroke-dasharray:10 110}50%{stroke-dasharray:70 50}100%{stroke-dasharray:10 110}}
.rise{animation:rise .9s var(--ease) var(--d,0s) backwards}
/* title: word by word */
.intro .eyebrow{animation:slide-left 1s var(--ease) backwards}
.word{animation:word 1.2s var(--ease) var(--d) backwards}
.intro .chip{animation:pop-in 1s var(--ease) .9s backwards}
.intro .chip+.chip{animation-delay:1.05s}.intro .chip+.chip+.chip{animation-delay:1.2s}
/* cards are built: they rise into place while a lit edge fades away. The glow is a
   pseudo-element so only opacity and transform animate (smooth on slow laptops). */
.card.rise:not(.conversation),.ring-list li{position:relative}
.card.rise::after,.ring-list li::after{content:"";position:absolute;inset:-1px;border-radius:inherit;
pointer-events:none;opacity:0;border:1px solid var(--blue);box-shadow:0 18px 50px rgba(43,80,214,.22)}
.wrap>.card.rise,.facts .panel.rise,.layout>.card.rise{
animation:build 1.4s var(--ease) var(--d,0s) backwards}
.card.rise::after{animation:glow 2.4s ease-in-out var(--d,0s)}
/* radar: kept quiet on purpose */
.radar-base,.radar-badge{animation:fade 1s ease .2s backwards}
.radar-data{transform-origin:0 0;animation:grow-in 1.4s var(--ease) .6s backwards}
.radar-dot.llm{animation:fade .6s ease backwards}
.ring-list li.rise{animation:slam 1.2s var(--ease) var(--d) backwards}
.ring-list li::after{border:2px solid var(--seg,var(--line));box-shadow:none}
.ring-list li.rise::after{animation:glow 1.8s ease-in-out calc(var(--d) + .4s)}
.meter::after{transform-origin:0 50%;animation:grow 1.4s var(--draw) calc(var(--d,0s) + .2s) backwards}
/* chart: grid, legend, then the lines */
.fgrid{transform-origin:34px 0;animation:gridline 1.4s var(--ease) var(--d,0s) backwards}
.faxis{animation:fade 1.2s ease .8s backwards}
.fchip{animation:pop-in .9s var(--ease) var(--d,0s) backwards}
/* conversation and facts: each side glides in from its own side */
.msg-doctor.rise{transform-origin:100% 100%;animation:from-right 1s var(--ease) var(--d) backwards}
.msg-patient.rise{transform-origin:0 100%;animation:from-left 1s var(--ease) var(--d) backwards}
.fact.rise,.test.rise,.session-list li.rise{animation:slide-left 1.1s var(--ease) var(--d) backwards}
.fact-icon{animation:stamp .8s var(--ease) calc(var(--d,0s) + .45s) backwards}
.ring-list li.arrived{animation:arrive 2.4s var(--ease)}
.ring-list li.arrived::after{animation:glow 2.4s ease-in-out}
.fline{stroke-dasharray:1 2;animation:fdraw 2.8s cubic-bezier(.45,0,.25,1) var(--d,1.1s) backwards}
.fend{animation:slide-left 1s var(--ease) 4.4s backwards}
.skel{animation:shimmer 2s linear infinite}
.ring-total .wait,.chip .dot{animation:pulse 1.8s ease-in-out infinite}
.js [data-reveal]:not(.in),.js [data-reveal]:not(.in) *,.js [data-reveal]:not(.in)::after,
.js [data-reveal]:not(.in) *::after{animation-play-state:paused!important}
.stalled .skel,.stalled .wait,.stalled .chip .dot,.stalled .loader svg,.stalled .loader-arc{animation:none}
}
:root{--ease:cubic-bezier(.22,1,.36,1);--draw:cubic-bezier(.33,1,.68,1)}
@keyframes rise{from{opacity:0;transform:translateY(var(--y,18px))}}
@keyframes word{from{opacity:0;transform:translateY(.6em)}}
@keyframes build{from{opacity:0;transform:translateY(48px) scale(.97)}}
@keyframes glow{0%{opacity:0}25%{opacity:1}100%{opacity:0}}
@keyframes slam{from{opacity:0;transform:translate(48px,12px) scale(.94)}}
@keyframes grow{from{transform:scaleX(0)}}
@keyframes gridline{from{transform:scaleX(0)}}
@keyframes pop-in{from{opacity:0;transform:scale(.75)}}
@keyframes from-right{from{opacity:0;transform:translateX(36px) scale(.92)}}
@keyframes from-left{from{opacity:0;transform:translateX(-36px) scale(.92)}}
@keyframes slide-left{from{opacity:0;transform:translateX(-28px)}}
@keyframes stamp{from{opacity:0;transform:scale(1.8) rotate(-25deg)}}
@keyframes arrive{30%{transform:scale(1.05)}}
@keyframes fdraw{from{stroke-dashoffset:1.01}}
@keyframes fade{from{opacity:0}}
@keyframes shimmer{from{background-position:100% 0}to{background-position:0 0}}
@keyframes grow-in{from{opacity:0;transform:scale(.6)}}
@keyframes pulse{50%{opacity:.35}}
"""

# Reveals sections in order as they come into view, counts the scores up, and,
# while the report is pending, polls for it and swaps the `data-live` parts in.
_JS = """
(() => {
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const count = root => still || root.querySelectorAll('[data-count]').forEach(n => {
  const end = +n.dataset.count, ms = +n.dataset.ms || 1400, dec = +n.dataset.dec || 0;
  const t0 = performance.now() + +n.dataset.delay;
  n.textContent = (0).toFixed(dec);
  const tick = t => {
    const k = Math.min(1, Math.max(0, (t - t0) / ms));
    n.textContent = (end * (1 - (1 - k) ** 3)).toFixed(dec);
    if (k < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
});
let free = 0;  // when the next section may start, so they build top to bottom
const seen = new IntersectionObserver(entries => entries.forEach(e => {
  if (!e.isIntersecting) return;
  seen.unobserve(e.target);
  const now = performance.now();  // never keep an on-screen section blank for long
  const at = still ? now : Math.max(now, Math.min(free, now + (now < 9000 ? 3500 : 700)));
  free = at + +e.target.dataset.reveal;
  setTimeout(() => { e.target.classList.add('in'); count(e.target); }, at - now);
}), {rootMargin: '0px 0px -40px 0px'});
// A swapped-in element can be a section itself, so `root` counts too; shown ones are skipped.
const watch = root => [root, ...root.querySelectorAll('[data-reveal]')]
  .filter(el => el.matches && el.matches('[data-reveal]') && !el.classList.contains('in'))
  .forEach(el => seen.observe(el));
// The ending: the score shape eases out to the newly marked corners, nothing is redrawn.
const morph = (old, fresh) => {
  const shape = old.querySelector('.radar-shape'), end = fresh.querySelector('.radar-shape');
  if (!shape || !end) return old.replaceWith(fresh);
  const nums = el => el.getAttribute('points').split(/[ ,]+/).map(Number);
  const a = nums(shape), b = nums(end), t0 = performance.now() + 200;
  if (a.length !== b.length) return old.replaceWith(fresh);
  const step = t => {
    const k = still ? 1 : Math.min(1, Math.max(0, (t - t0) / 900)), e = 1 - (1 - k) ** 3;
    shape.setAttribute('points', a.map((v, i) => (v + (b[i] - v) * e).toFixed(1)).join(' '));
    if (k < 1) return requestAnimationFrame(step);
    old.querySelectorAll('.radar-dot').forEach(d => d.remove());  // then the dots, all at once
    fresh.querySelectorAll('.radar-dot').forEach(d => old.append(d));
  };
  requestAnimationFrame(step);
};
// "12 s" next to a loading circle: how long the examiner has been at it.
const since = root => root.querySelectorAll('[data-since]').forEach(el => {
  const tick = () => {
    if (!el.isConnected) return;
    el.textContent = Math.max(0, Math.round((Date.now() - +el.dataset.since) / 1000)) + ' s';
    setTimeout(tick, 1000);
  };
  tick();
});
document.documentElement.classList.add('js');
watch(document);
since(document);

const main = document.querySelector('main[data-poll]');
if (!main) return;
const until = Date.now() + 180000;
const poll = async () => {
  try {
    const res = await fetch(main.dataset.poll, {cache: 'no-store'});
    const next = new DOMParser().parseFromString(await res.text(), 'text/html');
    const status = next.querySelector('main')?.dataset.status;
    if (res.ok && status && status !== 'pending') {
      const label = next.getElementById('ring-svg')?.getAttribute('aria-label');
      if (label) document.getElementById('ring-svg').setAttribute('aria-label', label);
      const swap = () => {
        // A reader in the transcript (below the feedback on phones) must not be pushed away.
        const talk = document.querySelector('.conversation');
        const top = talk.getBoundingClientRect().top;
        const text = el => el.textContent.replace(/\\s+/g, ' ').trim();
        next.querySelectorAll('[data-live]').forEach(fresh => {
          const old = document.getElementById(fresh.id);
          if (!old || text(old) === text(fresh)) return;  // unchanged: no replay
          // The finale: the marked sections draw and light up, then the total counts up.
          if (fresh.id === 'radar-data') return morph(old, fresh);
          if (fresh.id.startsWith('badge-'))  // only brighten it, no replay
            return old.firstElementChild.setAttribute('class', fresh.firstElementChild.getAttribute('class'));
          fresh.querySelectorAll('[data-count]').forEach(n => {
            const overall = fresh.id === 'ring-total';
            n.dataset.delay = overall ? 900 : 300;
            if (overall) n.dataset.ms = 2200;
          });
          if (fresh.id.startsWith('tile-')) {
            fresh.style.setProperty('--d', '0s');
            if (status === 'ready') fresh.classList.replace('rise', 'arrived');
          }
          // Replacing a section that is already on screen: show the new one at once
          // (its own entrance plays), instead of leaving it paused and invisible.
          if (old.classList.contains('in')) fresh.classList.add('in');
          old.replaceWith(fresh);
          watch(fresh);
          count(fresh);
          since(fresh);
        });
        if (top < innerHeight / 3) scrollBy(0, talk.getBoundingClientRect().top - top);
        main.dataset.status = status;
      };
      if (document.startViewTransition && !still) document.startViewTransition(swap);
      else swap();
      return;
    }
  } catch (e) { /* server busy or restarting: try again */ }
  if (Date.now() < until) return setTimeout(poll, 1500);
  main.classList.add('stalled');
  const note = document.getElementById('wait-note');
  if (note) note.textContent =
    'This is taking longer than expected. Reload the page in a little while.';
};
setTimeout(poll, 1500);
})();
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


_UNLOCK = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 7.5-2"/></svg>'
)


def _gate_unlocks(points: list[FeelingPoint], facts: list[FactResult]) -> dict[int, list[tuple[FactResult, str, str]]]:
    """Point index -> facts the patient told only because a feeling gate had opened.

    A fact counts when it has a trust or shame gate, the gate was open after the doctor
    turn before the reveal, and it was closed at some earlier point (else it never held
    the fact back). Each entry: (fact, feeling that opened the gate, why in words).
    """
    out: dict[int, list[tuple[FactResult, str, str]]] = {}
    for r in facts:
        if not r.uncovered or r.patient_turn is None or (r.min_trust is None and r.max_shame is None):
            continue
        before = [i for i, p in enumerate(points) if p.turn < r.patient_turn]
        if not before:
            continue
        i = before[-1]
        earlier = points[:i]
        trust, shame = points[i].values.get("trust"), points[i].values.get("shame")
        reasons = []
        if (r.min_trust is not None and trust is not None and trust >= r.min_trust
                and any(q.values.get("trust", 100) < r.min_trust for q in earlier)):
            reasons.append(("trust", f"trust reached {trust:.0f} (needs {r.min_trust})"))
        if (r.max_shame is not None and shame is not None and shame <= r.max_shame
                and any(q.values.get("shame", 0) > r.max_shame for q in earlier)):
            reasons.append(("shame", f"shame fell to {shame:.0f} (max {r.max_shame})"))
        if reasons:
            out.setdefault(i, []).append((r, reasons[0][0], " and ".join(w for _, w in reasons)))
    return out


def _feelings_chart(points: list[FeelingPoint], transcript: list[Turn], facts: list[FactResult] = ()) -> str:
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
        f'<line class="fgrid{" mid" if v in (25, 75) else ""}" style="--d:{v / 150:.2f}s" x1="{_PL}" x2="{_W - _PR}" '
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
    for k, f in enumerate(names):
        pts = [(xs[i], y(val(p, f))) for i, p in enumerate(points)]
        d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            m = (x0 + x1) / 2  # flat tangents at each point: smooth, never overshoots 0-100
            d += f" C{m:.1f},{y0:.1f} {m:.1f},{y1:.1f} {x1:.1f},{y1:.1f}"
        lines.append(
            f'<path class="fline s-{f}" pathLength="1" stroke="{_FEELING_COLORS[f]}" d="{d}" '
            f'style="--d:{1.1 + k * 0.25:.2f}s"/>'
        )
        ends.append([pts[-1][1], f])
    ends.sort()
    for i in range(1, len(ends)):  # nudge end labels apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 14)
    labels = "".join(
        f'<text class="fend s-{f}" x="{xs[-1] + 10:.1f}" y="{ly + 4:.1f}">{f.capitalize()}</text>'
        for ly, f in ends
    )

    unlocks = _gate_unlocks(points, list(facts))
    gates = "".join(
        f'<g class="fgate" style="--g:{_FEELING_COLORS[unlocks[i][0][1]]}">'
        f'<line x1="{xs[i]:.1f}" x2="{xs[i]:.1f}" y1="{_PT:.1f}" y2="{_H - _PB:.1f}"/>'
        f'<circle cx="{xs[i]:.1f}" cy="{_PT:.1f}" r="4"/></g>'
        for i in sorted(unlocks)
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
        note += "".join(
            f'<div class="fgate-note" style="--g:{_FEELING_COLORS[feel]}"><b>{_UNLOCK}Fact unlocked</b>'
            f'<span>The patient told you <q>{escape(r.fact)}</q> only because {why}.</span></div>'
            for r, feel, why in unlocks.get(i, [])
        )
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
        f'<label class="fchip" style="--d:{0.4 + k * 0.1:.2f}s"><input type="checkbox" id="fx-{f}"'
        f'{" checked" if f in shown else ""}><i style="background:{_FEELING_COLORS[f]}"></i>'
        f"{f.capitalize()}</label>"
        for k, f in enumerate(names)
    )
    toggles = "".join(f".feel:has(#fx-{f}:not(:checked)) .s-{f}{{display:none}}" for f in names)
    head_row = "".join(f"<th>{'Start' if p.turn == 0 else p.turn}</th>" for p in points)
    body_rows = "".join(
        f"<tr><th>{f.capitalize()}</th>"
        + "".join(f"<td>{val(p, f):.0f}</td>" for p in points)
        + "</tr>"
        for f in names
    )
    return f"""<section class="card panel feel rise" data-reveal="1400" aria-labelledby="h-feel"><style>{toggles}</style>
<div class="feel-head"><div><h2 id="h-feel" class="title-sm">How the patient felt</h2>
<p class="muted small">Each feeling from 0 to 100 after each of your turns. Hover a turn to see why.{
" A solid line marks a turn where enough trust (or little enough shame) unlocked a fact." if unlocks else ""}</p>
</div><div class="feel-legend" role="group" aria-label="Feelings shown">{chips}</div></div>
<div class="fchart"><svg viewBox="0 0 {_W} {_H}" role="img"
aria-label="The patient's feelings over the consultation">{grid}{gates}{ticks}{"".join(lines)}{labels}</svg>
{"".join(cols)}</div>
<details class="feel-table"><summary>Show as a table</summary><div style="overflow-x:auto"><table>
<thead><tr><th>Turn</th>{head_row}</tr></thead><tbody>{body_rows}</tbody></table></div></details>
</section>"""


def _fact(r: FactResult, delay: float = 0) -> str:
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
        f'<li class="fact {state} rise" style="--d:{delay:.2f}s"><details class="fx">'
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


def _row_delay(i: int) -> str:
    """Stagger of the i-th test row: the same rhythm as the open critical facts."""
    return f"{0.6 + min(i, 8) * 0.22:.2f}s"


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
            f'<li class="test {"is-key" if key else "is-other"} rise" style="--d:{_row_delay(len(rows))}">'
            '<details class="fx">'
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
                f'<li class="test is-missed rise" style="--d:{_row_delay(len(rows))}"><div class="test-top"><span class="fact-icon">{_CROSS}</span>'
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
        '<section class="card panel fold rise" data-reveal="350" aria-labelledby="h-tests">'
        '<details class="fx" open>'
        f'<summary>{_chev(20)}<h2 id="h-tests" class="title-sm">Tests</h2>{count}</summary>'
        f"{body}</details></section>"
    )


# 24x24 stroke glyphs, one per score dimension (OSCE sections, and the older ring keys).
_SEG_ICONS = {
    # OSCE sections (patienos.osce)
    "intro": '<circle cx="12" cy="8" r="3.5"/><path d="M5 20c1.5-4 4-5.5 7-5.5s5.5 1.5 7 5.5"/>',
    "hpc": '<path d="M6 7h12M6 12h12M6 17h7"/>',
    "background": '<rect x="6" y="5" width="12" height="15" rx="2"/><path d="M9 5V3.5h6V5M9 11h6M9 15h4"/>',
    "ice": '<circle cx="12" cy="12" r="9"/><path d="M9.6 9.2a2.5 2.5 0 1 1 3.4 2.3c-.6.3-1 .9-1 1.6v.6"/><path d="M12 17h.01"/>',
    "communication": '<path d="M5 6h14v9h-9l-4 3v-3H5z"/>',
    "closing": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "reasoning": '<circle cx="11" cy="11" r="6"/><path d="M20 20l-4.5-4.5"/>',
    "patient": '<path d="M12 19s-7-4.2-7-9.5A3.8 3.8 0 0 1 12 7.3a3.8 3.8 0 0 1 7 2.2C19 14.8 12 19 12 19z"/>',
    # the earlier score dimensions (patienos.debrief.ring_scores)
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


_LOADER = (
    '<span class="loader" style="--size:{size}px" aria-hidden="true"><svg viewBox="0 0 44 44">'
    '<circle class="loader-track" cx="22" cy="22" r="19"/>'
    '<circle class="loader-arc" cx="22" cy="22" r="19"/></svg></span>'
)


def _loader(size: int = 48) -> str:
    """A loading circle (spins unless motion is reduced)."""
    return _LOADER.format(size=size)


_GRADE_TONE = {
    "Excellent": "chip-green", "Good": "chip-green", "Pass": "chip-blue",
    "Borderline": "chip-amber", "Fail": "chip-red", "Clear fail": "chip-red",
}  # fmt: skip


def _section_note(x: Section) -> str:
    """One line under a section's points: the criteria that didn't get full marks, or none."""
    if x.pending:
        return "the examiner is marking"
    if x.percent is None:
        return "not assessed"
    short = [c.label for c in x.criteria if c.assessed and c.points < c.max_points - 0.05]
    if not short:
        return "full marks"
    names = [label[:1].lower() + label[1:] for label in short[:2]]  # keeps "ICE" as is
    return "to improve: " + ", ".join(names) + (" …" if len(short) > 2 else "")


def _osce_card(osce: OsceScore) -> str:
    """The OSCE score: a radar with one axis per section (its share of the section's
    points), the total with its grade, and a tile per section.

    While the examiner marks (`osce.pending`), its sections lie between their
    neighbours with a skeleton and the total is a loading circle; `_JS` eases the
    shape out and counts the numbers up when they arrive.
    """
    n, R = len(osce.sections), 80

    def pt(i: int, r: float) -> tuple[float, float]:
        a = 2 * math.pi * i / n - math.pi / 2  # first axis points up
        return r * math.cos(a), r * math.sin(a)

    def poly(rs: list[float]) -> str:
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, r) for i, r in enumerate(rs)))

    grid = "".join(
        f'<polygon class="radar-grid" style="--d:{0.4 + k * 0.18:.2f}s" points="{poly([R * k / 5] * n)}"/>'
        for k in range(1, 5)
    )
    spokes = "".join(
        f'<line class="radar-grid" style="--d:{0.5 + i * 0.1:.2f}s" x2="{x:.1f}" y2="{y:.1f}"/>'
        for i, (x, y) in enumerate(pt(i, R) for i in range(n))
    )
    badges, items, dots, points = [], [], [], []
    for i, s in enumerate(osce.sections):
        delay = 0.9 + i * 0.32
        value = s.percent  # None while pending or not assessed
        if s.pending:
            number = '<b class="skel"></b>'
        elif value is None:
            number = "<b>–</b>"
        else:
            shown = fmt(s.points)
            number = (
                f'<b><span data-count="{shown}" data-dec="{1 if "." in shown else 0}" '
                f'data-delay="{delay * 1000:.0f}">{shown}</span><small>/{fmt(s.assessed_max)}</small></b>'
            )
        x, y = pt(i, R * (value or 0) / 100)
        points.append(None if s.pending else (x, y))  # being marked is not a zero
        measured = ("being marked" if s.pending else "not assessed" if value is None
                    else f"{fmt(s.points)} of {fmt(s.assessed_max)} points")  # fmt: skip
        tip = f"<title>{escape(s.label)}: {measured}</title>"
        if value is not None:
            dots.append(f'<circle class="radar-dot" cx="{x:.1f}" cy="{y:.1f}" r="4">{tip}</circle>')
        bx, by = pt(i, R + 30)
        cls = f"seg-{s.key}" if value is not None else f"seg-{s.key} wait" if s.pending else "na"
        badges.append(
            f'<g id="badge-{s.key}" data-live><g class="radar-badge {cls}" '
            f'transform="translate({bx:.1f} {by:.1f})">{tip}<g><circle r="18"/>'
            f'<g transform="translate(-11 -11)">{_seg_icon(s.key, 22)}</g></g></g></g>'
        )
        meter = ("" if value is None else
                 f'<span class="meter" style="--v:{value:.0f}%" aria-hidden="true"></span>')  # fmt: skip
        state = f"seg-{s.key}" if value is not None or s.pending else "na"
        items.append(
            f'<li class="{state} rise" style="--d:{delay:.2f}s" id="tile-{s.key}" data-live>'
            f'<span class="eyebrow"><i>{_seg_icon(s.key, 18)}</i>{escape(s.label)}</span>{number}'
            f'<span class="muted small">{escape(_section_note(s))}</span>{meter}</li>'
        )

    for i, p in enumerate(points):
        if p is None:
            around = [q for q in (points[i - 1], points[(i + 1) % n]) if q] or [(0.0, 0.0)]
            points[i] = tuple(sum(axis) / len(around) for axis in zip(*around))
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    shape = f'<polygon class="radar-shape" points="{path}"/>' + "".join(dots)

    if osce.pending:
        label = "OSCE score: the examiner is still marking"
        total = f'{_loader(26)}<span class="wait-label">marking…</span>'
    else:
        label = f"OSCE score {osce.total} of 100: {osce.grade}"
        total = (
            f'<span class="chip {_GRADE_TONE[osce.grade]}">{osce.grade}</span>'
            f'<span><b data-count="{osce.total}" data-delay="900" data-ms="3400">{osce.total}</b>/100</span>'
        )
    return f"""<section class="card ring rise" data-reveal="3200" aria-labelledby="h-ring">
<svg id="ring-svg" class="radar" viewBox="-135 -135 270 270" role="img" aria-label="{label}">
<g class="radar-base"><polygon class="radar-bg" points="{poly([R] * n)}"/>{grid}{spokes}</g>
<g id="radar-data" class="radar-data" data-live>{shape}</g>
{"".join(badges)}</svg>
<div style="flex:1 1 300px;display:flex;flex-direction:column;gap:12px">
<div class="ring-head"><h2 id="h-ring" class="title-sm" title="Marked like a history-taking OSCE station: see the mark sheet below.">OSCE score</h2>
<span class="ring-total" id="ring-total" data-live>{total}</span></div>
<ul class="ring-list osce">{"".join(items)}</ul>
</div></section>"""


def _mark_sheet(osce: OsceScore) -> str:
    """Every criterion with its points and the evidence, like an examiner's mark sheet."""
    blocks = []
    for x in osce.sections:
        rows = []
        for c in x.criteria:
            if c.pending:
                state, pts = "pend", '<b class="skel"></b>'
            elif not c.assessed:
                state, pts = "na", "<b>–</b>"
            else:
                state = ("full" if c.points >= c.max_points - 0.05 else
                         "none" if c.points <= 0.05 else "part")  # fmt: skip
                pts = f"<b>{fmt(c.points)}/{fmt(c.max_points)}</b>"
            rows.append(
                f'<li class="mark {state}"><span class="mark-text"><span>{escape(c.label)}</span>'
                f'<span class="muted small">{escape(c.detail)}</span></span>{pts}</li>'
            )
        head = ("marking…" if x.pending else "not assessed" if x.percent is None
                else f"{fmt(x.points)}/{fmt(x.assessed_max)}")  # fmt: skip
        blocks.append(
            f'<div class="mark-sec"><h3 class="eyebrow"><span>{escape(x.label)}</span>'
            f'<span>{head}</span></h3><ul>{"".join(rows)}</ul></div>'
        )
    count = sum(len(x.criteria) for x in osce.sections)
    summary = f"{count} criteria · " + ("marking…" if osce.pending else f"{osce.total}/100")
    how = ("the OSCE examiner marked the consultation skills from the transcript"
           if osce.examined else
           "the consultation skills are estimated from how each of your turns came across")
    return (
        '<section class="card panel fold rise" data-reveal="350" aria-labelledby="h-marks">'
        f'<details class="fx"><summary>{_chev(20)}'
        '<h2 id="h-marks" class="title-sm">OSCE mark sheet</h2>'
        f'<span class="muted small" id="marks-total" data-live>{summary}</span></summary>'
        f'<div class="marks" id="marks-body" data-live>{"".join(blocks)}</div>'
        '<p class="footnote marks-note" id="marks-note" data-live>History marks come from the '
        "facts the patient told you (critical facts count three times, relevant twice; facts "
        f"told unprompted half); {how}; voice and conduct come from the audio and safeguarding. "
        "What couldn't be measured is left out and the total scaled to 100.</p>"
        "</details></section>"
    )


def _turn_links(text: str) -> str:
    """Escaped text with "turn 7" / "turns 3, 9" linked to the transcript."""
    def link(m: re.Match) -> str:
        nums = re.sub(r"\d+", lambda n: f'<a href="#t{n.group()}">{n.group()}</a>', m.group(2))
        return m.group(1) + nums
    return re.sub(r"(turns? )(\d+(?:(?:, | and |-|–)\d+)*)", link, escape(text))


def _examiner_card(report: DebriefReport) -> str:
    """The examiner's global rating and feedback; a loading circle while it marks."""
    if report.status == "pending" and report.exam is None:
        try:
            since = datetime.fromisoformat(report.created_at).timestamp() * 1000
        except ValueError:
            since = 0
        return (
            '<section class="card exam rise" data-reveal="350" id="examiner" data-live role="status">'
            f'<div class="exam-wait">{_loader(52)}<div>'
            '<h2 class="title-sm">The examiner is marking your consultation</h2>'
            '<p class="muted small" id="wait-note">It started when you ended the call and marks '
            "introduction, communication and closing against the OSCE mark sheet. "
            f'Working for <span data-since="{since:.0f}">0 s</span>.</p></div></div>'
            '<span class="skel"></span><span class="skel"></span></section>'
        )
    exam = report.exam
    if exam is None:
        if not report.exam_error:
            return '<span id="examiner" data-live hidden></span>'
        return (
            '<section class="card exam rise" data-reveal="350" id="examiner" data-live>'
            """<h2 class="title-sm">The examiner couldn't mark this consultation</h2>"""
            f'<p class="muted small">{escape(report.exam_error)}. Introduction, communication '
            "and closing are estimated from how each of your turns came across instead.</p></section>"
        )
    rating = ""
    if exam.global_rating:
        label = RATINGS[exam.global_rating]
        rating = (f'<span class="chip {_GRADE_TONE[label]}">Global rating: {label} '
                  f"({exam.global_rating}/5)</span>")  # fmt: skip

    def column(title: str, lines: list[str]) -> str:
        items = "".join(f"<li>{_turn_links(x)}</li>" for x in lines) or "<li>–</li>"
        return f'<div class="exam-col"><span class="eyebrow">{title}</span><ul>{items}</ul></div>'

    return (
        '<section class="card exam rise" data-reveal="350" id="examiner" data-live '
        'aria-labelledby="h-exam">'
        f'<div class="exam-head"><h2 id="h-exam" class="title-sm">Examiner\'s feedback</h2>{rating}</div>'
        f'<div class="exam-cols">{column("What went well", exam.strengths)}'
        f'{column("To work on", exam.improvements)}</div>'
        f'<p class="muted small">Marked by {escape(exam.model)} in {exam.seconds:.0f} s, '
        "starting the moment you ended the call.</p></section>"
    )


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


def render_dashboard(
    report: DebriefReport, diagnosis: DiagnosisGrade | None = None, poll: str = ""
) -> str:
    """`poll`: where a pending page looks for the finished report (default: its own URL)."""
    osce = osce_score(report, diagnosis)  # milliseconds; the examiner already ran (or runs)
    panels = []
    for imp in Importance:
        group = [r for r in report.facts if r.importance == imp]
        if not group:
            continue
        # Missed first: that's what the student needs to learn from.
        group.sort(key=lambda r: r.uncovered)
        t = report.by_importance[imp]
        # Critical facts start open; the other groups start closed, their count still visible.
        is_open = " open" if imp == Importance.critical else ""
        start, step = (0.6, 0.22) if is_open else (0, 0.07)
        items = "\n".join(_fact(r, start + min(i, 8) * step) for i, r in enumerate(group))
        panels.append(
            f'<section class="card panel fold rise" data-reveal="350" aria-labelledby="h-{imp.value}">'
            f'<details class="fx"{is_open}><summary>{_chev(20)}'
            f'<h2 id="h-{imp.value}" class="title-sm">{_LABELS[imp]} facts</h2>'
            f'<span class="muted small">{t.uncovered} of {t.total} uncovered</span></summary>'
            f'<ul class="fact-list">{items}</ul></details></section>'
        )
    if tests := _tests_panel(report.orders, report.key_tests):
        panels.append(tests)
    objectives = ""
    if report.learning_objectives:
        items = "".join(f"<li>{escape(x)}</li>" for x in report.learning_objectives)
        objectives = (
            '<section class="card panel rise" data-reveal="350">'
            '<h2 class="title-sm">Learning objectives</h2>'
            f'<ul class="obj">{items}</ul></section>'
        )

    # ponytail: k-th measured doctor turn = k-th doctor message; an unmeasured turn shifts it
    doctor_turns = [t.index for t in report.transcript if t.speaker == "Doctor"]
    voice = dict(zip(doctor_turns, report.delivery))
    transcript = "\n".join(
        f'<li class="msg {"msg-doctor" if t.speaker == "Doctor" else "msg-patient"} rise" '
        f'style="--d:{0.6 + min(i, 10) * 0.28:.2f}s" id="t{t.index}">'
        f'<span class="who">{"You" if t.speaker == "Doctor" else "Patient"} · turn {t.index}</span>'
        f'<span class="bubble">{escape(t.text)}</span>{_voice_line(voice.get(t.index))}</li>'
        for i, t in enumerate(report.transcript)
    )
    date = report.created_at[:16].replace("T", " ")

    judged = f"Facts judged by {escape(report.model)}"
    if report.exam:
        judged += f", consultation skills by {escape(report.exam.model)} as the OSCE examiner"
    judged += (
        ". Counts come from the case's importance labels; quotes marked ⚠ could not be "
        "matched to the transcript. "
    )
    polling = f' data-poll="{escape(poll)}"' if report.status == "pending" else ""
    title = " ".join(
        f'<span class="word" style="--d:{0.15 + i * 0.09:.2f}s">{escape(word)}</span>'
        for i, word in enumerate(report.case_title.split())
    )

    body = f"""<main class="wrap" data-status="{report.status}"{polling}>
<div class="intro" data-reveal="900">
<p class="eyebrow">Session debrief</p>
<h1 class="display">{title}</h1>
<div class="meta">
<span class="chip">Personality: {escape(report.personality_id)}</span>
<span class="chip">{len(report.transcript)} turns</span>
<span class="chip">{escape(date)}</span>
</div>
</div>

{_osce_card(osce)}

{_examiner_card(report)}

{_mark_sheet(osce)}

{_diagnosis_card(diagnosis)}

{_feelings_chart(report.feelings, report.transcript, report.facts)}

<div class="layout">
<div class="facts">
<div class="feedback" id="feedback" data-live>{"".join(panels)}</div>
{objectives}
</div>
<section class="card conversation rise" data-reveal="350" aria-labelledby="conversation-title">
<div class="conversation-head">
<h2 id="conversation-title" class="title-sm">Conversation</h2>
<span class="chip">{len(report.transcript)} turns</span>
</div>
<ol class="transcript">{transcript}</ol>
</section>
</div>
</main>
<p class="footnote page-foot" id="foot" data-live>{judged}Session {escape(report.session_id)}.</p>
{_sources_footer(_image_sources(report.orders))}
<script>{_JS}</script>"""
    return _page("Session debrief", body)


def render_index(sessions: list[str]) -> str:
    """The list at /debrief, newest first."""
    if sessions:
        rows = "".join(
            f'<li class="rise" style="--d:{0.15 + min(i, 12) * 0.08:.2f}s">'
            f'<a class="session-row" href="/debrief/{escape(s)}">'
            f'<span class="session-row-text"><span class="session-row-name">{escape(s)}</span>'
            f"</span>{_CHEVRON}</a></li>"
            for i, s in enumerate(sessions)
        )
        content = f'<ul class="session-list">{rows}</ul>'
    else:
        content = (
            '<div class="card empty rise"><p class="muted">No debriefs yet. Finish a consultation '
            f'first.</p><a class="btn-primary" href="{APP_URL}">Start a consultation</a></div>'
        )
    body = (
        '<main class="wrap"><div class="intro"><h1 class="display">Session debriefs</h1>'
        f"</div>{content}</main>"
    )
    return _page("Session debriefs", body)


def render_pending() -> str:
    """Shown for the moment before the call's data is saved; reloads itself."""
    body = (
        f'<main class="wrap"><div class="card empty loading-page" role="status">{_loader(56)}'
        '<h1 class="title-sm">Your debrief is being prepared</h1>'
        '<p class="muted">Saving the consultation. The page opens on its own in a moment.</p>'
        "</div></main>"
    )
    return _page("Preparing debrief", body, '<meta http-equiv="refresh" content="1">')
