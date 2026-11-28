"""Renders debrief pages as self-contained HTML (no build step).

The look matches the web app in `frontend/` ("Clinical Light": cool grey ground,
white cards, one blue accent, Space Grotesk headings), so moving from a
consultation to its debrief feels like one product. The layout mirrors the live
session screen: what was found on the left, the conversation on the right.

The report page is written next to the JSON in `debriefs/` and served by the
voice server at `/debrief/{session_id}`; the index and "still preparing" pages
are served at `/debrief` and until the call's data is saved.

The page builds itself top to bottom. While the LLM judges the facts
(`status="pending"`) their places show skeletons; `_JS` polls and swaps the
`data-live` elements in. All motion is off under `prefers-reduced-motion`.
"""

from __future__ import annotations

import math
from html import escape

from patienos.debrief import (
    DebriefReport,
    FactResult,
    FeelingPoint,
    RingSegment,
    Turn,
    overall_score,
    ring_scores,
)
from patienos.delivery import FAST_WPM, LOUD_DB, QUIET_DB, DeliveryTurn
from patienos.facts import CATEGORY_LABELS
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
--amber-tint:#fdf3e1;--font:Inter,system-ui,sans-serif;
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
.badge{font-size:11px;font-weight:700;padding:2px 7px;border-radius:999px;flex-shrink:0;
background:var(--bg);color:var(--muted)}

.wrap{flex-grow:1;width:100%;max-width:1280px;margin:0 auto;
padding:32px clamp(16px,4vw,40px) 56px;display:flex;flex-direction:column;gap:20px}
.intro{display:flex;flex-direction:column;gap:8px}
.meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:4px}

.ring{padding:clamp(18px,2.5vw,24px);display:flex;flex-wrap:wrap;gap:16px 32px;align-items:center}
.ring svg{flex:0 0 auto;width:min(190px,100%);height:auto}
.ring-track{stroke:var(--fill)}
.seg-content{--seg:#2b50d6}.seg-empathy{--seg:#0f9d76}.seg-loudness{--seg:#e07b12}
.seg-pace{--seg:#8b46c9}.seg-interruptions{--seg:#d6336c}.seg-tone{--seg:#0e93b5}
.ring circle[class^=seg-]{stroke:var(--seg)}
.ring-n{font:700 52px var(--font-display);fill:var(--ink)}
.ring-sub{font:500 13px var(--font);fill:var(--muted)}
.ring-list{list-style:none;margin:0;padding:0;display:grid;
grid-template-columns:repeat(3,minmax(0,1fr));grid-auto-rows:1fr;gap:10px}
@media (max-width:960px){.ring-list{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:600px){.ring{justify-content:center}}
@media (max-width:420px){.ring-list{grid-template-columns:1fr}}
.ring-list li{padding:10px 14px;border-radius:12px;background:var(--bg);display:grid;grid-template-columns:1fr auto;align-items:baseline;align-content:start;gap:2px 8px}
.ring-list li .small{grid-column:1/-1;font-size:13px}
.ring-list b{font-family:var(--font-display);font-size:22px;font-variant-numeric:tabular-nums}
.ring-list .na b{color:var(--muted)}
.ring-list i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;
background:var(--seg,var(--line))}
.voice{display:block;margin-top:2px;font-size:12px;color:var(--muted);text-align:right}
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
/* Below <main>, which grows, so it sits at the bottom of the page however short the content. */
.page-foot{width:100%;max-width:1280px;margin:0 auto;padding:16px clamp(16px,4vw,40px);line-height:1.45}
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
.feel-table summary{cursor:pointer;font-size:13px;color:var(--muted)}
.feel-table table{margin-top:10px;border-collapse:collapse;font-size:13px;
font-variant-numeric:tabular-nums}
.feel-table th,.feel-table td{padding:4px 10px;text-align:right;border-bottom:1px solid var(--line)}
.feel-table th:first-child{text-align:left}
@media (max-width:640px){.ftip{width:200px}.fend{display:none}}
@media (max-width:900px){.conversation{position:static;max-height:none}}

.feedback{display:flex;flex-direction:column;gap:20px}
.panel>p{margin:0}
.skel{display:block;height:12px;border-radius:6px;
background:linear-gradient(90deg,var(--fill) 30%,#dde4f6 50%,var(--fill) 70%) 0 0/300% 100%}
.ring-list .skel{width:34px;height:18px;align-self:center}
.skel-fact{display:flex;align-items:flex-start;gap:10px;padding:12px 14px}
.skel-fact>.skel{width:18px;height:18px;border-radius:50%;flex-shrink:0}
.skel-fact div{flex-grow:1;display:flex;flex-direction:column;gap:8px;padding:3px 0}
.skel-fact div .skel+.skel{width:38%;height:9px}
.ring-n{font-variant-numeric:tabular-nums}
.ring-n.wait{fill:var(--blue-soft)}
.ring circle.sweep{display:none}
html{overflow-anchor:none}
.wrap{overflow-x:clip}
.word{display:inline-block}
.ring-list li .meter{grid-column:1/-1;display:block;height:4px;margin-top:6px;border-radius:2px;
background:var(--line);overflow:hidden}
.meter::after{content:"";display:block;width:var(--v);height:100%;border-radius:2px;background:var(--seg)}
.burst{fill:none;stroke:var(--blue-soft);stroke-width:5;opacity:0}
@media screen and (prefers-reduced-motion:no-preference){
.rise{animation:rise .6s cubic-bezier(.2,.8,.2,1) var(--d,0s) backwards}
/* title: word by word */
.intro .eyebrow{animation:slide-left .6s var(--out) backwards}
.word{animation:word .8s var(--spring) var(--d) backwards}
.intro .chip{animation:pop-in .5s var(--spring) .55s backwards}
.intro .chip+.chip{animation-delay:.65s}.intro .chip+.chip+.chip{animation-delay:.75s}
/* cards are built: they swing up into place and their edge lights up */
.wrap>.card.rise,.facts .panel.rise,.layout>.card.rise{
animation:build .95s var(--spring) var(--d,0s) backwards,edge 1.5s ease-out var(--d,0s) backwards}
/* ring: spins in, empty track first, then slice by slice with its tile */
.ring .spin{animation:spin 1.8s var(--out) backwards}
.ring circle.ring-track:not(.wait){animation:arc .6s var(--out) var(--t,0s) backwards}
.ring circle.arc{animation:arc .75s var(--out) var(--d,0s) backwards,
pop .55s ease-in-out calc(var(--d,0s) + .55s)}
.ring-list li.rise{animation:slam .75s var(--spring) var(--d) backwards,
arrive 1.2s ease-out calc(var(--d) + .35s)}
.meter::after{animation:grow .9s var(--out) calc(var(--d,0s) + .2s) backwards}
.burst{transform-origin:0 0;animation:burst 1.1s ease-out var(--d,2.5s)}
/* chart: grid, legend, then the lines */
.fgrid{transform-origin:34px 0;animation:gridline .8s var(--out) var(--d,0s) backwards}
.faxis{animation:fade .6s ease .5s backwards}
.fchip{animation:pop-in .45s var(--spring) var(--d,0s) backwards}
/* conversation and facts: each side flies in from its own side, icons stamp on */
.msg-doctor.rise{transform-origin:100% 100%;animation:from-right .6s var(--spring) var(--d) backwards}
.msg-patient.rise{transform-origin:0 100%;animation:from-left .6s var(--spring) var(--d) backwards}
.fact.rise{animation:slide-left .65s var(--spring) var(--d) backwards}
.fact-icon{animation:stamp .5s var(--spring) calc(var(--d,0s) + .3s) backwards}
.ring circle.sweep{display:inline;stroke-dashoffset:var(--from);
animation:sweep 1.2s cubic-bezier(.65,0,.35,1) infinite alternate}
.ring-list li.arrived{animation:arrive-big 1.6s ease-out}
.fline{stroke-dasharray:1 2;animation:fdraw 1.7s cubic-bezier(.65,0,.35,1) var(--d,.6s) backwards}
.fend{animation:slide-left .5s var(--spring) 2.4s backwards}
.skel{animation:shimmer 1.6s linear infinite}
.ring-track.wait,.ring-n.wait,.chip .dot{animation:pulse 1.4s ease-in-out infinite}
.js [data-reveal]:not(.in),.js [data-reveal]:not(.in) *,
.js [data-reveal]:not(.in) *::after{animation-play-state:paused!important}
.stalled .skel,.stalled .wait,.stalled .chip .dot{animation:none}
.stalled .ring circle.sweep{display:none}
}
@keyframes rise{from{opacity:0;transform:translateY(var(--y,14px))}}
:root{--spring:cubic-bezier(.2,1.25,.35,1);--out:cubic-bezier(.16,1,.3,1)}
@keyframes word{from{opacity:0;transform:translateY(.9em) rotate(6deg);filter:blur(8px)}}
@keyframes build{from{opacity:0;transform:perspective(1000px) translateY(70px) rotateX(14deg) scale(.94)}}
@keyframes edge{0%,35%{border-color:var(--blue);box-shadow:0 18px 50px rgba(43,80,214,.22)}}
@keyframes spin{from{transform:rotate(-200deg) scale(.45);opacity:0}}
@keyframes pop{50%{stroke-width:33}}
@keyframes slam{from{opacity:0;transform:translate(70px,18px) scale(.8)}}
@keyframes grow{from{width:0}}
@keyframes burst{from{opacity:.8;transform:scale(1)}to{opacity:0;transform:scale(1.36)}}
@keyframes gridline{from{transform:scaleX(0)}}
@keyframes pop-in{from{opacity:0;transform:scale(.4)}}
@keyframes from-right{from{opacity:0;transform:translateX(60px) scale(.7)}}
@keyframes from-left{from{opacity:0;transform:translateX(-60px) scale(.7)}}
@keyframes slide-left{from{opacity:0;transform:translateX(-36px)}}
@keyframes stamp{from{opacity:0;transform:scale(2.6) rotate(-40deg)}}
@keyframes arrive-big{20%{box-shadow:0 0 0 4px var(--seg),0 12px 34px rgba(43,80,214,.3);transform:scale(1.09)}
to{box-shadow:0 0 0 4px transparent}}
@keyframes sweep{to{stroke-dashoffset:var(--to)}}
@keyframes arrive{20%{box-shadow:0 0 0 3px var(--seg)}to{box-shadow:0 0 0 3px transparent}}
@keyframes fdraw{from{stroke-dashoffset:1.01}}
@keyframes fade{from{opacity:0}}
@keyframes arc{from{stroke-dasharray:0 503}}
@keyframes shimmer{from{background-position:100% 0}to{background-position:0 0}}
@keyframes pulse{50%{opacity:.35}}
"""

# Reveals sections in order as they come into view, counts the scores up, and,
# while the report is pending, polls for it and swaps the `data-live` parts in.
_JS = """
(() => {
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const count = root => still || root.querySelectorAll('[data-count]').forEach(n => {
  const end = +n.dataset.count, ms = +n.dataset.ms || 750;
  const t0 = performance.now() + +n.dataset.delay;
  n.textContent = '0';
  const tick = t => {
    const k = Math.min(1, Math.max(0, (t - t0) / ms));
    n.textContent = Math.round(end * (1 - (1 - k) ** 4));
    if (k < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
});
let free = 0;  // when the next section may start, so they build top to bottom
const seen = new IntersectionObserver(entries => entries.forEach(e => {
  if (!e.isIntersecting) return;
  seen.unobserve(e.target);
  const now = performance.now();  // never keep an on-screen section blank for long
  const at = still ? now : Math.max(now, Math.min(free, now + 1800));
  free = at + +e.target.dataset.reveal;
  setTimeout(() => { e.target.classList.add('in'); count(e.target); }, at - now);
}), {rootMargin: '0px 0px -40px 0px'});
const watch = root => root.querySelectorAll('[data-reveal]').forEach(el => seen.observe(el));
document.documentElement.classList.add('js');
watch(document);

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
        next.querySelectorAll('[data-live]').forEach(fresh => {
          const old = document.getElementById(fresh.id);
          if (!old) return;
          // The finale: History draws and lights up, then the total counts up. No initial delays.
          fresh.querySelectorAll('.arc').forEach(a => a.style.setProperty('--d', '.2s'));
          fresh.querySelectorAll('[data-count]').forEach(n => {
            n.dataset.delay = n.matches('.ring-n') ? 500 : 200;
            if (n.matches('.ring-n')) n.dataset.ms = 1100;
          });
          fresh.querySelectorAll('.burst').forEach(b => b.style.setProperty('--d', '1.5s'));
          if (fresh.id === 'tile-content') {
            fresh.style.setProperty('--d', '0s');
            if (status === 'ready') fresh.classList.replace('rise', 'arrived');
          }
          old.replaceWith(fresh);
          watch(fresh);
          count(fresh);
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
        f'<line class="fgrid{" mid" if v in (25, 75) else ""}" style="--d:{v / 250:.2f}s" x1="{_PL}" x2="{_W - _PR}" '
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
            f'style="--d:{0.6 + k * 0.15:.2f}s"/>'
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
        f'<label class="fchip" style="--d:{0.25 + k * 0.06:.2f}s"><input type="checkbox" id="fx-{f}"'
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
    return f"""<section class="card panel feel rise" data-reveal="700" aria-labelledby="h-feel"><style>{toggles}</style>
<div class="feel-head"><div><h2 id="h-feel" class="title-sm">How the patient felt</h2>
<p class="muted small">Each feeling from 0 to 100 after each of your turns. Hover a turn to see why.</p>
</div><div class="feel-legend" role="group" aria-label="Feelings shown">{chips}</div></div>
<div class="fchart"><svg viewBox="0 0 {_W} {_H}" role="img"
aria-label="The patient's feelings over the consultation">{grid}{ticks}{"".join(lines)}{labels}</svg>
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


def _score_ring(segs: list[RingSegment], status: str = "ready") -> str:
    """Donut of equal slices, one per dimension; each slice fills to its score.

    Slices draw in one after another with their tiles. History (and so the total)
    comes from the LLM: until `status` is "ready" it waits.
    """
    if not segs:
        return ""
    r, w, c = 80, 22, 2 * math.pi * 80
    slot, gap = c / len(segs), 6
    arcs, items = [], []
    for i, s in enumerate(segs):
        start, length = i * slot + gap / 2, slot - gap
        delay = 0.55 + i * 0.24
        llm = s.key == "content"
        waiting = llm and status == "pending"
        value = None if llm and status != "ready" else s.score
        dash = lambda n: f'stroke-dasharray="{n:.1f} {c - n:.1f}" stroke-dashoffset="{-start:.1f}"'  # noqa: E731
        arc = (f'<circle class="ring-track{" wait" if waiting else ""}" style="--t:{0.1 + i * 0.07:.2f}s" '
               f'r="{r}" {dash(length)}/>')
        if value:
            arc += (f'<circle class="seg-{s.key} arc" style="--d:{delay:.2f}s" r="{r}" '
                    f"{dash(length * value / 100)}>"
                    f"<title>{escape(s.label)}: {value:.0f}</title></circle>")
        if waiting:
            dot = 24
            arc += (f'<circle class="seg-{s.key} sweep" r="{r}" stroke-dasharray="{dot} {c - dot:.1f}" '
                    f'style="--from:{-start:.1f};--to:{-(start + length - dot):.1f}"/>')
        arcs.append(f'<g id="arc-{s.key}"{" data-live" if llm else ""}>{arc}</g>')
        detail = s.detail
        if waiting:
            number, detail = '<b class="skel"></b>', "reading the transcript"
        elif value is None:
            number = "<b>–</b>"
            if llm and status == "failed":
                detail = "feedback unavailable"
        else:
            number = f'<b data-count="{value:.0f}" data-delay="{delay * 1000:.0f}">{value:.0f}</b>'
        state = f"seg-{s.key}" if value is not None or waiting else "na"
        meter = ("" if value is None else
                 f'<span class="meter" style="--v:{value:.0f}%" aria-hidden="true"></span>')
        items.append(
            f'<li class="{state} rise" style="--d:{delay:.2f}s" id="tile-{s.key}"'
            f'{" data-live" if llm else ""}>'
            f'<span class="eyebrow"><i aria-hidden="true"></i>{escape(s.label)}</span>{number}'
            f'<span class="muted small">{escape(detail)}</span>{meter}</li>'
        )
    total = overall_score(segs) if status == "ready" else None
    sub = "overall"
    if status == "pending":
        label, sub = "Overall score is still being worked out", "scoring"
        number = '<text class="ring-n wait" text-anchor="middle" y="14">···</text>'
    elif total is None:
        label = "No overall score"
        number = '<text class="ring-n" text-anchor="middle" y="14">–</text>'
    else:
        label = f"Overall {total:.0f} of 100"
        number = (f'<text class="ring-n" text-anchor="middle" y="14" data-count="{total:.0f}" '
                  f'data-delay="550" data-ms="2000">{total:.0f}</text>'
                  '<circle class="burst" r="80" aria-hidden="true"/>')
    return f"""<section class="card ring rise" data-reveal="1800" aria-labelledby="h-ring">
<svg id="ring-svg" viewBox="-110 -110 220 220" role="img" aria-label="{label}">
<g class="spin"><g transform="rotate(-90)" fill="none" stroke-width="{w}">{"".join(arcs)}</g></g>
<g id="ring-total" data-live>{number}
<text class="ring-sub" text-anchor="middle" y="38">{sub}</text></g></svg>
<div style="flex:1 1 300px;display:flex;flex-direction:column;gap:12px">
<h2 id="h-ring" class="title-sm" title="Overall = mean of the measured slices. Voice slices need a voice call.">How it went</h2>
<ul class="ring-list">{"".join(items)}</ul>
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


def _waiting(report: DebriefReport) -> str:
    """Stands where the LLM feedback will go (or says why it never will)."""
    if report.status == "failed":
        return (
            '<section class="card panel rise" data-reveal="150" role="status">'
            """<h2 class="title-sm">Feedback couldn't be generated</h2>"""
            '<p class="muted small">The fact check failed, so History and the overall score are '
            "missing. Everything else on this page is complete. The server log has the reason."
            "</p></section>"
        )
    rows = "".join(
        f'<li class="fact skel-fact rise" style="--d:{0.15 + i * 0.08:.2f}s" aria-hidden="true">'
        '<span class="skel"></span><div><span class="skel"></span><span class="skel"></span>'
        "</div></li>"
        for i in range(min(report.overall.total, 5))
    )
    return (
        '<section class="card panel rise" data-reveal="150" role="status">'
        '<div class="panel-head"><h2 class="title-sm">Your feedback</h2>'
        '<span class="chip chip-blue"><span class="dot" aria-hidden="true"></span>In progress</span>'
        '</div><p class="muted small" id="wait-note">Checking which of the '
        f"{report.overall.total} hidden facts you uncovered. The rest of the page is ready to "
        f'read.</p><ul class="fact-list">{rows}</ul></section>'
    )


def render_dashboard(report: DebriefReport, poll: str = "") -> str:
    """`poll`: where a pending page looks for the finished report (default: its own URL)."""
    panels = []
    for imp in Importance if report.status == "ready" else []:
        group = [r for r in report.facts if r.importance == imp]
        if not group:
            continue
        # Missed first: that's what the student needs to learn from.
        group.sort(key=lambda r: r.uncovered)
        t = report.by_importance[imp]
        # Critical facts start open; the other groups start closed, their count still visible.
        is_open = " open" if imp == Importance.critical else ""
        start, step = (0.35, 0.12) if is_open else (0, 0.04)
        items = "\n".join(_fact(r, start + min(i, 8) * step) for i, r in enumerate(group))
        panels.append(
            f'<section class="card panel fold rise" data-reveal="150" aria-labelledby="h-{imp.value}">'
            f'<details class="fx"{is_open}><summary>{_chev(20)}'
            f'<h2 id="h-{imp.value}" class="title-sm">{_LABELS[imp]} facts</h2>'
            f'<span class="muted small">{t.uncovered} of {t.total} uncovered</span></summary>'
            f'<ul class="fact-list">{items}</ul></details></section>'
        )
    if report.status != "ready":
        panels.append(_waiting(report))
    objectives = ""
    if report.learning_objectives:
        items = "".join(f"<li>{escape(x)}</li>" for x in report.learning_objectives)
        objectives = (
            '<section class="card panel rise" data-reveal="150">'
            '<h2 class="title-sm">Learning objectives</h2>'
            f'<ul class="obj">{items}</ul></section>'
        )

    # ponytail: k-th measured doctor turn = k-th doctor message; an unmeasured turn shifts it
    doctor_turns = [t.index for t in report.transcript if t.speaker == "Doctor"]
    voice = dict(zip(doctor_turns, report.delivery))
    transcript = "\n".join(
        f'<li class="msg {"msg-doctor" if t.speaker == "Doctor" else "msg-patient"} rise" '
        f'style="--d:{0.35 + min(i, 10) * 0.14:.2f}s" id="t{t.index}">'
        f'<span class="who">{"You" if t.speaker == "Doctor" else "Patient"} · turn {t.index}</span>'
        f'<span class="bubble">{escape(t.text)}</span>{_voice_line(voice.get(t.index))}</li>'
        for i, t in enumerate(report.transcript)
    )
    date = report.created_at[:16].replace("T", " ")

    judged = (
        f"Judged by {escape(report.model)}. Counts come from the case's importance labels; "
        "quotes marked ⚠ could not be matched to the transcript. "
        if report.status == "ready" else ""
    )
    polling = f' data-poll="{escape(poll)}"' if report.status == "pending" else ""
    title = " ".join(
        f'<span class="word" style="--d:{0.1 + i * 0.05:.2f}s">{escape(word)}</span>'
        for i, word in enumerate(report.case_title.split())
    )

    body = f"""<main class="wrap" data-status="{report.status}"{polling}>
<div class="intro" data-reveal="550">
<p class="eyebrow">Session debrief</p>
<h1 class="display">{title}</h1>
<div class="meta">
<span class="chip">Personality: {escape(report.personality_id)}</span>
<span class="chip">{len(report.transcript)} turns</span>
<span class="chip">{escape(date)}</span>
</div>
</div>

{_score_ring(report.ring or ring_scores(report.overall, report.feelings, report.delivery),
             report.status)}

{_feelings_chart(report.feelings, report.transcript)}

<div class="layout">
<div class="facts">
<div class="feedback" id="feedback" data-live>{"".join(panels)}</div>
{objectives}
</div>
<section class="card conversation rise" data-reveal="150" aria-labelledby="conversation-title">
<div class="conversation-head">
<h2 id="conversation-title" class="title-sm">Conversation</h2>
<span class="chip">{len(report.transcript)} turns</span>
</div>
<ol class="transcript">{transcript}</ol>
</section>
</div>
</main>
<p class="footnote page-foot" id="foot" data-live>{judged}Session {escape(report.session_id)}.</p>
<script>{_JS}</script>"""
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
    """Shown for the moment before the call's data is saved; reloads itself."""
    body = (
        '<main class="wrap"><div class="card empty">'
        '<span class="chip chip-blue"><span class="dot" aria-hidden="true"></span>Preparing</span>'
        '<h1 class="title-sm">Your debrief is being prepared</h1>'
        '<p class="muted">This takes a few seconds after the consultation ends. '
        "The page refreshes on its own.</p></div></main>"
    )
    return _page("Preparing debrief", body, '<meta http-equiv="refresh" content="1">')
