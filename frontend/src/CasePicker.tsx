import { useEffect, useState } from "react";
import {
  createConversation,
  initials,
  listCases,
  listPersonaAxes,
  listPersonalities,
  type CasePreview,
  type Persona,
  type PersonaAxis,
  type Personality,
} from "./api";
import { ArrowIcon, ChevronIcon, KeyboardIcon, Logo, MicIcon } from "./icons";

export type StartChoice = { conversationId: string; preview: CasePreview; voice: boolean };

export default function CasePicker({ onStart }: { onStart: (choice: StartChoice) => void }) {
  const [cases, setCases] = useState<CasePreview[] | null>(null);
  const [personalities, setPersonalities] = useState<Personality[]>([]);
  const [caseId, setCaseId] = useState<string | null>(null);
  const [personalityId, setPersonalityId] = useState<string | null>(null);
  const [axes, setAxes] = useState<PersonaAxis[]>([]);
  const [persona, setPersona] = useState<Persona>({});
  const [voice, setVoice] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [startError, setStartError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  useEffect(() => {
    Promise.all([listCases(), listPersonalities(), listPersonaAxes()])
      .then(([c, p, a]) => {
        setCases(c);
        setPersonalities(p);
        setAxes(a);
        setPersona(Object.fromEntries(a.map((axis) => [axis.axis_id, axis.default])));
        setCaseId(c[0]?.case_id ?? null);
        setPersonalityId(p[0]?.personality_id ?? null);
      })
      .catch((e: Error) => setLoadError(e.message));
  }, []);

  const selected = cases?.find((c) => c.case_id === caseId) ?? null;

  async function start() {
    if (!selected || !personalityId) return;
    setStarting(true);
    setStartError(null);
    try {
      const conversation = await createConversation(selected.case_id, personalityId, persona);
      onStart({ conversationId: conversation.id, preview: selected, voice });
    } catch (e) {
      setStartError(e instanceof Error ? e.message : "Could not start the consultation.");
      setStarting(false);
    }
  }

  return (
    <div className="page">
      <header className="topbar">
        <div className="topbar-inner">
          <span className="brand">
            <Logo />
            <span className="brand-name">PatienOS</span>
          </span>
        </div>
      </header>

      <main className="picker">
        <div className="picker-intro">
          <h1 className="display">Who are you seeing today?</h1>
          <p className="lead">
            Pick a patient. They only tell you what you ask about, so ask the right questions.
          </p>
        </div>

        {loadError && (
          <p className="alert" role="alert">
            Couldn't load the cases: {loadError}. Is the backend running (<code>uv run patienos</code>)?
          </p>
        )}
        {!cases && !loadError && <p className="muted">Loading cases…</p>}

        {cases && (
          <div className="picker-layout">
            <section aria-label="Case list" className="case-list">
              {cases.map((c) => {
                const on = c.case_id === caseId;
                return (
                  <button
                    key={c.case_id}
                    type="button"
                    className={`case-row${on ? " is-selected" : ""}`}
                    aria-pressed={on}
                    onClick={() => setCaseId(c.case_id)}
                  >
                    <span className="avatar" aria-hidden="true">
                      {initials(c.patient.name)}
                    </span>
                    <span className="case-row-text">
                      <span className="case-row-name">
                        {c.patient.name}, {c.patient.age}
                      </span>
                      <span className="case-row-sub">{c.chief_complaint}</span>
                    </span>
                    <span className="case-row-chev">
                      <ChevronIcon />
                    </span>
                  </button>
                );
              })}
            </section>

            {selected && (
              <section aria-labelledby="preview-title" className="card preview">
                <div className="preview-head">
                  <span className="avatar avatar-lg" aria-hidden="true">
                    {initials(selected.patient.name)}
                  </span>
                  <div>
                    <h2 id="preview-title" className="title">
                      {selected.patient.name}
                    </h2>
                    <span className="muted">
                      {[selected.patient.age, cap(selected.patient.sex), selected.patient.occupation]
                        .filter(Boolean)
                        .join(" · ")}
                    </span>
                  </div>
                </div>

                <div className="quote-box">
                  <span className="label">When you greet them</span>
                  <span className="quote">“{selected.opening_statement}”</span>
                </div>

                <p className="muted setting">{selected.setting}</p>

                {personalities.length > 0 && (
                  <fieldset className="choice">
                    <legend className="label">Personality</legend>
                    <div className="pills">
                      {personalities.map((p) => (
                        <button
                          key={p.personality_id}
                          type="button"
                          className="pill"
                          aria-pressed={p.personality_id === personalityId}
                          title={p.description}
                          onClick={() => setPersonalityId(p.personality_id)}
                        >
                          {p.name}
                        </button>
                      ))}
                    </div>
                  </fieldset>
                )}

                {axes.map((axis) => (
                  <fieldset key={axis.axis_id} className="choice">
                    <legend className="label" title={axis.description}>
                      {axis.name}
                    </legend>
                    <div className="pills">
                      {axis.levels.map((level) => (
                        <button
                          key={level.id}
                          type="button"
                          className="pill"
                          aria-pressed={persona[axis.axis_id] === level.id}
                          title={level.description}
                          onClick={() => setPersona((cur) => ({ ...cur, [axis.axis_id]: level.id }))}
                        >
                          {level.name}
                        </button>
                      ))}
                    </div>
                    <span className="choice-hint">
                      {axis.levels.find((l) => l.id === persona[axis.axis_id])?.description}
                    </span>
                  </fieldset>
                ))}

                <div className="preview-actions">
                  <fieldset className="choice">
                    <legend className="label">Talk by</legend>
                    <div className="pills">
                      <button
                        type="button"
                        className="pill"
                        aria-pressed={voice}
                        onClick={() => setVoice(true)}
                      >
                        <MicIcon size={16} /> Voice
                      </button>
                      <button
                        type="button"
                        className="pill"
                        aria-pressed={!voice}
                        onClick={() => setVoice(false)}
                      >
                        <KeyboardIcon /> Keyboard
                      </button>
                    </div>
                  </fieldset>
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={start}
                    disabled={starting || !personalityId}
                  >
                    {starting ? "Starting…" : "Start consultation"}
                    <ArrowIcon />
                  </button>
                </div>
                {startError && (
                  <p className="alert" role="alert">
                    {startError}
                  </p>
                )}
              </section>
            )}
          </div>
        )}
      </main>
    </div>
  );
}

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
