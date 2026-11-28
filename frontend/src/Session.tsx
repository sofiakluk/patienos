import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  initials,
  listInvestigations,
  type CasePreview,
  type CatalogueTest,
  type Fact,
  type OrderedTest,
  type SafeguardCategory,
  type SafeguardFlag,
} from "./api";
import { ArrowIcon, CheckCircleIcon, MicIcon, MicOffIcon, UnlockIcon, WarningIcon } from "./icons";
import { useConsultation, type Status } from "./useConsultation";

type Props = {
  conversationId: string;
  preview: CasePreview;
  voice: boolean;
  onLeave: () => void;
};

export default function Session({ conversationId, preview, voice, onLeave }: Props) {
  const c = useConsultation(conversationId, voice);
  const [draft, setDraft] = useState("");
  const elapsed = useElapsed(c.status === "ready");
  const turns = c.messages.filter((m) => m.role === "doctor").length;
  // The backend only writes a debrief once the patient has said something
  // (run_debrief skips a conversation without a patient turn), so only then is
  // there a debrief to open; otherwise its page would say "preparing" forever.
  const hasDebrief = c.messages.some((m) => m.role === "patient" && m.text.trim() !== "");
  const [leaving, setLeaving] = useState(false); // "End consultation" clicked: on the way out
  const live = c.status === "ready";
  const sources = imageSources(c.orders);

  const transcriptEnd = useRef<HTMLLIElement | null>(null);
  useEffect(() => {
    transcriptEnd.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [c.messages, c.interim]);

  async function send(e: FormEvent) {
    e.preventDefault();
    const text = draft.trim();
    if (!text || !live) return;
    setDraft("");
    await c.sendText(text);
  }

  // Ending goes straight to the debrief, which shows "being prepared" and reloads
  // itself until the report is ready. Before the patient has replied there is
  // nothing to grade (no report is ever written), so it goes back to the cases instead.
  // After an error or a server-side hang-up, the same button leads back to the cases.
  async function endOrLeave() {
    if (c.status === "ended" || c.status === "error") {
      onLeave();
      return;
    }
    // Hanging up flips the status to "ended" a moment before the page changes;
    // without this the "consultation has ended" banner flashes up in between.
    setLeaving(true);
    await c.end();
    if (hasDebrief) window.location.assign(debriefUrl(conversationId));
    else onLeave();
  }

  return (
    <div className="page">
      <header className="session-bar">
        <span className="session-patient">
          <span className="avatar" aria-hidden="true">
            {initials(preview.patient.name)}
          </span>
          <span className="session-patient-text">
            <span className="case-row-name">
              {preview.patient.name}, {preview.patient.age}
            </span>
            <span className="case-row-sub">
              {preview.chief_complaint} · {elapsed} · turn {turns}
            </span>
          </span>
        </span>
        <StatusChip status={c.status} patientSpeaking={c.patientSpeaking} doctorSpeaking={c.doctorSpeaking} />
        <button type="button" className="btn-dark" onClick={endOrLeave} disabled={leaving}>
          {leaving
            ? "Ending…"
            : c.status === "ended" || c.status === "error"
              ? "Back to cases"
              : "End consultation"}
        </button>
      </header>

      {c.status === "error" && (
        <p className="alert banner" role="alert">
          {c.error} Check that the backend is running and its API keys are set, then try again.
        </p>
      )}
      {/* Only when the call ended by itself (connection lost, server hung up). */}
      {c.status === "ended" && !leaving && (
        <div className="notice banner ended-banner" role="status">
          <span>
            {hasDebrief
              ? "The consultation has ended. Your debrief is ready in a few seconds."
              : "The consultation has ended before the patient replied, so there is no debrief."}
          </span>
          {hasDebrief && (
            <a className="btn-primary btn-sm" href={debriefUrl(conversationId)}>
              View debrief
              <ArrowIcon />
            </a>
          )}
        </div>
      )}

      <div className="session-layout">
        <div className="session-side">
          <FactMapPanel unlocked={c.facts.unlocked} newIds={c.facts.newIds} />
          <TestsPanel orders={c.orders} orderTest={c.orderTest} live={live} sources={sources} />
        </div>

        <section aria-labelledby="conversation-title" className="card conversation">
          <div className="conversation-head">
            <h2 id="conversation-title" className="title-sm">
              Conversation
            </h2>
            {voice && live && (
              <span className={`chip${c.micOn ? " chip-blue" : ""}`}>
                <span className="dot" aria-hidden="true" />
                {c.micOn ? "Mic on" : "Mic muted"}
              </span>
            )}
          </div>

          <ol className="transcript" aria-live="polite">
            {c.messages.length === 0 && (
              <li className="empty muted">
                {c.status === "connecting"
                  ? "Connecting to the patient…"
                  : voice
                    ? "You speak first. Greet the patient and ask what brings them in."
                    : "You speak first. Type a greeting below."}
              </li>
            )}
            {c.messages.map((m) => (
              <li key={m.id} className={`msg msg-${m.role}`}>
                <span className={`bubble${m.flag ? " is-flagged" : ""}`}>{m.text || "…"}</span>
                {m.flag && <SafeguardNote flag={m.flag} />}
                <RevealNote label="Found" facts={m.revealed.filter((f) => f.asked)} />
                <RevealNote
                  label="Told unprompted"
                  facts={m.revealed.filter((f) => !f.asked)}
                  volunteered
                />
              </li>
            ))}
            {c.interim && (
              <li className="msg msg-doctor">
                <span className="bubble bubble-interim">{c.interim}</span>
                <span className="muted small">Listening…</span>
              </li>
            )}
            <li ref={transcriptEnd} aria-hidden="true" />
          </ol>

          <form className="composer" onSubmit={send}>
            {voice && (
              <button
                type="button"
                className={`round-btn${c.micOn ? " is-on" : ""}`}
                aria-pressed={c.micOn}
                aria-label={c.micOn ? "Mute microphone" : "Unmute microphone"}
                onClick={c.toggleMic}
                disabled={!live}
              >
                {c.micOn ? <MicIcon /> : <MicOffIcon />}
              </button>
            )}
            <label className="composer-field">
              <span className="sr-only">Message to the patient</span>
              <input
                type="text"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                placeholder={voice ? "Or type your question…" : "Type your question…"}
                disabled={!live}
              />
            </label>
            <button
              type="submit"
              className="round-btn is-primary"
              aria-label="Send"
              disabled={!live || !draft.trim()}
            >
              <ArrowIcon />
            </button>
          </form>
        </section>
      </div>

      {sources.length > 0 && <ImageSources sources={sources} />}
    </div>
  );
}

/** The post-call debrief, served by the backend (not part of this app). */
const debriefUrl = (conversationId: string) => `/debrief/${encodeURIComponent(conversationId)}`;

/**
 * Order tests (bloods, ECG, X-ray...) and read their results. The list to pick
 * from is the same for every case, so it gives nothing away; the patient only
 * hears that a test was ordered, never the result.
 */
function TestsPanel({
  orders,
  orderTest,
  live,
  sources,
}: {
  orders: OrderedTest[];
  orderTest: (test: string) => Promise<OrderedTest>;
  live: boolean;
  /** Image citations, numbered as in the "Image sources" list at the bottom of the page. */
  sources: string[];
}) {
  const [catalogue, setCatalogue] = useState<CatalogueTest[]>([]);
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // The list scrolls inside the panel, newest first: show each new result at the top.
  const resultsRef = useRef<HTMLOListElement | null>(null);
  useEffect(() => {
    resultsRef.current?.scrollTo({ top: 0, behavior: "smooth" });
  }, [orders.length]);

  useEffect(() => {
    listInvestigations()
      .then(setCatalogue)
      .catch(() => setCatalogue([])); // typing a test name still works without the list
  }, []);

  async function submit(e: FormEvent) {
    e.preventDefault();
    const text = query.trim();
    if (!text || !live || busy) return;
    // A name picked from the list orders by id; anything else is matched by the bot.
    const picked = catalogue.find((t) => t.name.toLowerCase() === text.toLowerCase());
    setBusy(true);
    setError(null);
    try {
      await orderTest(picked?.id ?? text);
      setQuery("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "The test could not be ordered.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-labelledby="tests-title" className="card tests-panel">
      <h2 id="tests-title" className="title-sm">
        Tests
      </h2>
      <form className="order-form" onSubmit={submit}>
        <label className="order-field">
          <span className="sr-only">Test to order</span>
          <input
            type="text"
            list="test-catalogue"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Order a test, e.g. chest X-ray"
            disabled={!live || busy}
          />
          <datalist id="test-catalogue">
            {catalogue.map((t) => (
              <option key={t.id} value={t.name} />
            ))}
          </datalist>
        </label>
        <button type="submit" className="btn-primary btn-sm" disabled={!live || busy || !query.trim()}>
          {busy ? "Ordering…" : "Order"}
        </button>
      </form>
      {error && (
        <p className="alert small" role="alert">
          {error}
        </p>
      )}

      {orders.length === 0 ? (
        <p className="muted small">Results appear here. The patient won't hear them.</p>
      ) : (
        <ol
          ref={resultsRef}
          className="results"
          aria-live="polite"
          aria-label="Test results, newest first"
          tabIndex={0}
        >
          {[...orders].reverse().map((o) => (
            <li key={`${o.id}-${o.ordered_at}`} className={`result ${o.key ? "is-key" : "is-other"}`}>
              <div className="result-head">
                <span className="result-name">{o.name}</span>
                {o.key && <span className="badge badge-key">Key test</span>}
                <span className="muted small">turn {o.turn}</span>
              </div>
              <p className="result-text">{o.result}</p>
              {o.images.map((img) => (
                <figure key={img.url} className="result-img">
                  <a href={img.url} target="_blank" rel="noreferrer">
                    <img src={img.url} alt={img.caption ?? o.name} loading="lazy" />
                  </a>
                  <figcaption>
                    {img.caption}{" "}
                    <a className="source-ref" href={`#source-${sources.indexOf(img.source) + 1}`}>
                      [{sources.indexOf(img.source) + 1}]
                    </a>
                  </figcaption>
                </figure>
              ))}
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}

/** Citations of the images shown, in the order they first appeared (unique). */
function imageSources(orders: OrderedTest[]): string[] {
  return [...new Set(orders.flatMap((o) => o.images.map((i) => i.source)))];
}

/** Bottom-of-page list of where the images come from, with the dataset credit. */
function ImageSources({ sources }: { sources: string[] }) {
  return (
    <footer className="image-sources" aria-labelledby="image-sources-title">
      <h2 id="image-sources-title" className="eyebrow">
        Image sources
      </h2>
      <ol>
        {sources.map((s, i) => (
          <li key={s} id={`source-${i + 1}`}>
            {linkify(s)}
          </li>
        ))}
      </ol>
      <p>
        Images from the MultiCaRe dataset (de-identified PubMed Central case reports),{" "}
        <a href="https://doi.org/10.5281/zenodo.10079369" target="_blank" rel="noreferrer">
          doi:10.5281/zenodo.10079369
        </a>
        . They show other patients, chosen to match this case.
      </p>
    </footer>
  );
}

/** Plain text with its https:// addresses as links. */
function linkify(text: string) {
  return text.split(/(https?:\/\/\S+)/).map((part, i) =>
    /^https?:\/\//.test(part) ? (
      <a key={i} href={part} target="_blank" rel="noreferrer">
        {part}
      </a>
    ) : (
      part
    ),
  );
}

// No counts or totals: how many facts exist would hint at what is left to find.
function FactMapPanel({ unlocked, newIds }: { unlocked: Fact[]; newIds: string[] }) {
  // Categories in the order their first fact was found.
  const groups = useMemo(() => {
    const map = new Map<string, Fact[]>();
    for (const f of unlocked) map.set(f.category, [...(map.get(f.category) ?? []), f]);
    return [...map.entries()];
  }, [unlocked]);

  return (
    <aside aria-labelledby="factmap-title" className="card factmap">
      <div className="factmap-head">
        <h2 id="factmap-title" className="title-sm">
          Fact map
        </h2>
      </div>

      {groups.length === 0 ? (
        <p className="muted small">Facts appear here as the patient tells you them.</p>
      ) : (
        <div className="factmap-body" tabIndex={0} aria-label="Facts found so far">
          {groups.map(([category, facts]) => (
            <div key={category} className="fact-group">
              <h3 className="eyebrow">{category}</h3>
              <ul>
                {facts.map((f) => (
                  <li
                    key={f.id}
                    className={`fact${newIds.includes(f.id) ? " is-new" : ""}${f.asked ? "" : " is-volunteered"}`}
                    title={f.asked ? undefined : "The patient said this without being asked for it"}
                  >
                    <span className="fact-icon">
                      <CheckCircleIcon />
                    </span>
                    <span className="fact-text">{f.text}</span>
                    {!f.asked && <span className="badge badge-muted">Unprompted</span>}
                    {newIds.includes(f.id) && <span className="badge">New</span>}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      )}
    </aside>
  );
}

function StatusChip({
  status,
  patientSpeaking,
  doctorSpeaking,
}: {
  status: Status;
  patientSpeaking: boolean;
  doctorSpeaking: boolean;
}) {
  const label =
    status === "connecting"
      ? "Connecting…"
      : status === "error"
        ? "Connection failed"
        : status === "ended"
          ? "Ended"
          : patientSpeaking
            ? "Patient speaking"
            : doctorSpeaking
              ? "You're speaking"
              : "Live";
  const tone = status === "error" ? " chip-red" : status === "ready" ? " chip-blue" : "";
  return (
    <span className={`chip${tone}`} role="status">
      <span className="dot" aria-hidden="true" />
      {label}
    </span>
  );
}

function useElapsed(running: boolean): string {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, [running]);
  const mm = String(Math.floor(seconds / 60)).padStart(2, "0");
  const ss = String(seconds % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

/** The facts a patient reply revealed, under the reply. */
function RevealNote({ label, facts, volunteered = false }: { label: string; facts: Fact[]; volunteered?: boolean }) {
  if (facts.length === 0) return null;
  return (
    <span className={`found-note${volunteered ? " is-volunteered" : ""}`}>
      <UnlockIcon />
      {label}: {facts.map((f) => shortText(f.text)).join(" · ")}
    </span>
  );
}

const SAFEGUARD_LABELS: Record<SafeguardCategory, string> = {
  off_task: "Off-task",
  unprofessional: "Unprofessional",
  harassment: "Inappropriate",
  sim_break: "Breaks the simulation",
};

/** Safeguarding warning under a flagged doctor line. It never blocks the reply. */
function SafeguardNote({ flag }: { flag: SafeguardFlag }) {
  return (
    <span className={`safeguard-note is-${flag.category}`} role="alert">
      <WarningIcon />
      <span>
        <strong>{SAFEGUARD_LABELS[flag.category] ?? "Flagged"}:</strong> {flag.reason}
      </span>
    </span>
  );
}

/** First sentence of a fact, for the note under a reply. */
function shortText(text: string): string {
  const first = text.split(/(?<=\.)\s/)[0] ?? text;
  return first.length > 80 ? `${first.slice(0, 77)}…` : first.replace(/\.$/, "");
}
