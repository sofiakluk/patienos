import { useEffect, useRef, useState, type FormEvent } from "react";
import { submitDiagnosis, type DiagnosisGrade, type DiagnosisVerdict } from "./api";
import { ArrowIcon } from "./icons";

const VERDICTS: Record<DiagnosisVerdict, { label: string; tone: string }> = {
  correct: { label: "Correct", tone: "chip-green" },
  partially_correct: { label: "Partly correct", tone: "chip-amber" },
  differential: { label: "A differential", tone: "chip-amber" },
  incorrect: { label: "Incorrect", tone: "chip-red" },
};

const MAX_LENGTH = 300; // keep in step with patienos.diagnosis.MAX_LENGTH

type Props = {
  conversationId: string;
  debriefUrl: string;
  /** The call ended without the student pressing "End consultation" (connection lost). */
  endedByItself: boolean;
};

/** After the call: the student types a suspected diagnosis and sees its grade at once.
 *  The grade is saved with the conversation and shown on the debrief as well. */
export default function DiagnosisCard({ conversationId, debriefUrl, endedByItself }: Props) {
  const [text, setText] = useState("");
  const [grading, setGrading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [grade, setGrade] = useState<DiagnosisGrade | null>(null);

  async function submit(e: FormEvent) {
    e.preventDefault();
    const diagnosis = text.trim();
    if (!diagnosis || grading) return;
    setGrading(true);
    setError(null);
    try {
      setGrade(await submitDiagnosis(conversationId, diagnosis));
    } catch (err) {
      setError(
        err instanceof TypeError // fetch itself failed
          ? "Could not reach the server. Check that it is running, then try again."
          : err instanceof Error
            ? err.message
            : String(err),
      );
    } finally {
      setGrading(false);
    }
  }

  if (grade) return <GradeView grade={grade} debriefUrl={debriefUrl} />;

  return (
    <form className="card banner diagnosis" onSubmit={submit} aria-labelledby="diagnosis-title">
      <div className="diagnosis-head">
        <h2 id="diagnosis-title" className="title-sm">
          What is your suspected diagnosis?
        </h2>
        <p className="muted small">
          {endedByItself && "The consultation has ended. "}
          Your answer is compared with the case diagnosis. Meanwhile an examiner is already marking
          your consultation against the OSCE mark sheet; both appear in your debrief.
        </p>
      </div>
      <div className="diagnosis-row">
        <label className="diagnosis-field">
          <span className="sr-only">Suspected diagnosis</span>
          <input
            type="text"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Your most likely diagnosis"
            maxLength={MAX_LENGTH}
            autoFocus
            disabled={grading}
          />
        </label>
        <button type="submit" className="btn-primary btn-sm" disabled={grading || !text.trim()}>
          {grading ? "Grading…" : "Submit diagnosis"}
        </button>
      </div>
      {grading && (
        <p className="muted small" role="status">
          Comparing your diagnosis with the case…
        </p>
      )}
      {error && (
        <p className="alert" role="alert">
          {error}
        </p>
      )}
      <a className="diagnosis-skip small" href={debriefUrl}>
        Skip and view the debrief
      </a>
    </form>
  );
}

function GradeView({ grade, debriefUrl }: { grade: DiagnosisGrade; debriefUrl: string }) {
  const verdict = VERDICTS[grade.verdict];
  // The form (and the focused button) just disappeared: move focus to the result.
  const heading = useRef<HTMLHeadingElement | null>(null);
  useEffect(() => heading.current?.focus(), []);

  return (
    <section className="card banner diagnosis" aria-labelledby="diagnosis-title">
      <div className="diagnosis-result-head">
        <h2 id="diagnosis-title" className="title-sm" tabIndex={-1} ref={heading}>
          Your diagnosis: {grade.text}
        </h2>
        <span className={`chip ${verdict.tone}`}>{verdict.label}</span>
      </div>
      <div className="diagnosis-score">
        <span>
          <b>{grade.closeness}</b>
          <span className="muted small">/100</span>
        </span>
        <span className="diagnosis-bar" role="img" aria-label={`${grade.closeness} of 100`}>
          <i style={{ width: `${grade.closeness}%` }} />
        </span>
      </div>
      <p className="diagnosis-feedback">{grade.feedback}</p>
      <div className="diagnosis-case">
        <span className="eyebrow">Case diagnosis</span>
        <p>{grade.case_diagnosis}</p>
      </div>
      <div className="diagnosis-actions">
        <a className="btn-primary btn-sm" href={debriefUrl}>
          View debrief
          <ArrowIcon />
        </a>
      </div>
    </section>
  );
}
