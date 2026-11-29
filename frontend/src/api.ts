// HTTP API of the PatienOS backend (see docs/api.md). Same origin: the backend
// serves this app at /app, and the Vite dev server proxies /api to it.

export type CasePreview = {
  case_id: string;
  title: string;
  language: string;
  patient: { name: string; age: number; sex: string; occupation: string | null };
  chief_complaint: string;
  opening_statement: string;
  setting: string;
  fact_count: number;
};

export type Personality = {
  personality_id: string;
  name: string;
  description: string;
};

export type Conversation = {
  id: string;
  case_id: string;
  personality_id: string;
};

/** A fact the patient has revealed. Unrevealed facts never reach the browser. */
export type Fact = {
  id: string;
  category: string;
  text: string;
  /** false: the patient told it without being asked (it doesn't count as found). */
  asked: boolean;
};

/** RTVI server message the bot sends after each reply that revealed something. */
export type FactsMessage = { type: "facts"; total: number; new: string[]; unlocked: Fact[] };

export type SafeguardCategory = "off_task" | "unprofessional" | "harassment" | "sim_break";

/** A doctor question the safeguarding classifier flagged (never sent for "ok"). */
export type SafeguardFlag = {
  type: "safeguard_flag";
  category: SafeguardCategory;
  reason: string;
  turn: number;
  question: string;
};

/** A test that can be ordered (the catalogue is the same for every case). */
export type CatalogueTest = {
  id: string;
  name: string;
  kind: "bedside" | "lab" | "ecg" | "imaging" | "procedure";
  aliases: string[];
};

/** A test the doctor ordered, with its result. Only the doctor sees it; the patient never does. */
export type OrderedTest = {
  id: string;
  name: string;
  kind: CatalogueTest["kind"];
  /** Doctor turns before the order (0 = before saying anything). */
  turn: number;
  result: string;
  /** A test the case expects the student to order (shown green). */
  key: boolean;
  images: { url: string; caption: string | null; source: string }[];
  ordered_at: string;
};

/** RTVI server message with the tests ordered so far, sent on (re)connect. */
export type OrdersMessage = { type: "orders"; orders: OrderedTest[] };

export type DiagnosisVerdict = "correct" | "partially_correct" | "differential" | "incorrect";

/** The suspected diagnosis typed after the consultation, graded against the case. */
export type DiagnosisGrade = {
  text: string;
  verdict: DiagnosisVerdict;
  /** How close the student got, 0-100. */
  closeness: number;
  /** One or two sentences to the student. */
  feedback: string;
  case_diagnosis: string;
  differentials: string[];
  model: string;
  graded_at: string;
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? `${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const listCases = () => request<CasePreview[]>("/api/cases");
export const listPersonalities = () => request<Personality[]>("/api/personalities");
export const listInvestigations = () => request<CatalogueTest[]>("/api/investigations");
export const createConversation = (case_id: string, personality_id: string) =>
  request<Conversation>("/api/conversations", {
    method: "POST",
    body: JSON.stringify({ case_id, personality_id }),
  });

/** Grade the suspected diagnosis (once per conversation; takes a few seconds). */
export const submitDiagnosis = (conversationId: string, diagnosis: string) =>
  request<DiagnosisGrade>(`/api/conversations/${encodeURIComponent(conversationId)}/diagnosis`, {
    method: "POST",
    body: JSON.stringify({ diagnosis }),
  });

export function initials(name: string): string {
  return name
    .split(/\s+/)
    .filter(Boolean)
    .map((part) => part[0]!.toUpperCase())
    .slice(0, 2)
    .join("");
}
