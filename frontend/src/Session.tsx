import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { initials, type CasePreview, type Fact, type SafeguardCategory, type SafeguardFlag } from "./api";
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
  const live = c.status === "ready";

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
        <button type="button" className="btn-dark" onClick={endOrLeave}>
          {c.status === "ended" || c.status === "error" ? "Back to cases" : "End consultation"}
        </button>
      </header>

      {c.status === "error" && (
        <p className="alert banner" role="alert">
          {c.error} Check that the backend is running and its API keys are set, then try again.
        </p>
      )}
      {c.status === "ended" && (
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
        <FactMapPanel unlocked={c.facts.unlocked} newIds={c.facts.newIds} />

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
    </div>
  );
}

/** The post-call debrief, served by the backend (not part of this app). */
const debriefUrl = (conversationId: string) => `/debrief/${encodeURIComponent(conversationId)}`;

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
        groups.map(([category, facts]) => (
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
        ))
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
