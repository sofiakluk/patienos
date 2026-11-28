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

/** A persona axis (language proficiency, medical history recall) and its levels. */
export type PersonaAxis = {
  axis_id: string;
  name: string;
  description: string;
  default: string;
  levels: { id: string; name: string; description: string }[];
};

/** Axis id -> level id, e.g. { language: "basic", recall: "low" }. */
export type Persona = Record<string, string>;

export type Conversation = {
  id: string;
  case_id: string;
  personality_id: string;
  persona: Persona;
};

/** A fact the patient has revealed. Unrevealed facts never reach the browser. */
export type Fact = { id: string; category: string; text: string };

/** RTVI server message the bot sends after each reply that revealed something. */
export type FactsMessage = { type: "facts"; total: number; new: string[]; unlocked: Fact[] };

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
export const listPersonaAxes = () => request<PersonaAxis[]>("/api/persona");
export const createConversation = (case_id: string, personality_id: string, persona: Persona) =>
  request<Conversation>("/api/conversations", {
    method: "POST",
    body: JSON.stringify({ case_id, personality_id, persona }),
  });

export function initials(name: string): string {
  return name
    .split(/\s+/)
    .filter(Boolean)
    .map((part) => part[0]!.toUpperCase())
    .slice(0, 2)
    .join("");
}
