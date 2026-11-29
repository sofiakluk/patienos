"""Conversation storage: one SQLite row per conversation, the transcript as JSON.

A conversation is the durable unit the frontend lists and resumes; each voice
connection to it is one Pipecat session. The transcript is saved whole after
every patient reply and on disconnect, so a crash loses at most the turn in
progress. Only `{"role", "content"}` text is kept (no provider-specific blocks
such as Claude's thinking), so any LLM provider can resume any conversation.

shortcut: sqlite3 calls block the event loop for a few ms; fine for one machine,
move to a server database when several hosts share conversations.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id             TEXT PRIMARY KEY,
    user_id        TEXT,
    case_id        TEXT NOT NULL,
    personality_id TEXT NOT NULL,
    prompt_id      TEXT NOT NULL,
    messages       TEXT NOT NULL DEFAULT '[]',
    facts          TEXT NOT NULL DEFAULT '[]',
    orders         TEXT NOT NULL DEFAULT '[]',
    diagnosis      TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
)
"""
_SUMMARY = (
    "id, user_id, case_id, personality_id, prompt_id, created_at, updated_at, "
    "json_array_length(messages) AS message_count"
)


def transcript(messages: list[Any]) -> list[dict[str, str]]:
    """Doctor/patient text from an LLMContext's messages, in order.

    Skips system messages, provider-specific entries (e.g. Claude thinking) and
    turns without text.
    """
    out = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = "".join(
                b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
            )
        if isinstance(content, str) and content.strip():
            out.append({"role": m["role"], "content": content})
    return out


class ConversationStore:
    def __init__(self, path: Path):
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(_SCHEMA)
            # Older databases lack the columns added later (fact map, ordered tests,
            # suspected diagnosis).
            columns = {row["name"] for row in db.execute("PRAGMA table_info(conversations)")}
            for column in ("facts", "orders"):
                if column not in columns:
                    db.execute(
                        f"ALTER TABLE conversations ADD COLUMN {column} TEXT NOT NULL DEFAULT '[]'"
                    )
            if "diagnosis" not in columns:  # NULL until the student gives one
                db.execute("ALTER TABLE conversations ADD COLUMN diagnosis TEXT")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self._path)
        db.row_factory = sqlite3.Row
        return db

    def create(
        self, *, case_id: str, personality_id: str, prompt_id: str, user_id: str | None
    ) -> dict:
        now = datetime.now(UTC).isoformat()
        conversation_id = str(uuid.uuid4())
        with self._connect() as db:
            db.execute(
                "INSERT INTO conversations (id, user_id, case_id, personality_id, prompt_id,"
                " created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (conversation_id, user_id, case_id, personality_id, prompt_id, now, now),
            )
        return self.get(conversation_id)

    def get(self, conversation_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute(
                f"SELECT {_SUMMARY}, messages, facts, orders, diagnosis FROM conversations"
                " WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        if row is None:
            return None
        conversation = dict(row)
        conversation["messages"] = json.loads(conversation["messages"])
        conversation["facts"] = json.loads(conversation["facts"])
        conversation["orders"] = json.loads(conversation["orders"])
        diagnosis = conversation["diagnosis"]
        conversation["diagnosis"] = json.loads(diagnosis) if diagnosis else None
        return conversation

    def list(self, user_id: str | None = None) -> list[dict]:
        """Newest activity first, without the messages."""
        query = f"SELECT {_SUMMARY} FROM conversations"
        args: tuple = ()
        if user_id is not None:
            query += " WHERE user_id = ?"
            args = (user_id,)
        with self._connect() as db:
            return [dict(r) for r in db.execute(query + " ORDER BY updated_at DESC", args)]

    def save_messages(self, conversation_id: str, messages: list[dict], prompt_id: str) -> None:
        """Replace the transcript. `prompt_id` records the prompt version used last."""
        with self._connect() as db:
            db.execute(
                "UPDATE conversations SET messages = ?, prompt_id = ?, updated_at = ?"
                " WHERE id = ?",
                (json.dumps(messages), prompt_id, datetime.now(UTC).isoformat(), conversation_id),
            )

    def save_facts(self, conversation_id: str, facts: list[dict]) -> None:
        """Replace the revealed facts: `{"id", "asked"}` in reveal order.

        Conversations saved before `asked` existed hold plain ids; readers treat
        those as asked (see FactTracker).
        """
        with self._connect() as db:
            db.execute(
                "UPDATE conversations SET facts = ?, updated_at = ? WHERE id = ?",
                (json.dumps(facts), datetime.now(UTC).isoformat(), conversation_id),
            )

    def save_orders(self, conversation_id: str, orders: list[dict]) -> None:
        """Replace the tests ordered so far (patienos.investigations.OrderedTest dumps)."""
        with self._connect() as db:
            db.execute(
                "UPDATE conversations SET orders = ?, updated_at = ? WHERE id = ?",
                (json.dumps(orders), datetime.now(UTC).isoformat(), conversation_id),
            )

    def save_diagnosis(self, conversation_id: str, diagnosis: dict) -> bool:
        """Save the graded suspected diagnosis (patienos.diagnosis.DiagnosisGrade dump).

        Only the first one counts: returns False, and changes nothing, if the
        conversation already has one.
        """
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE conversations SET diagnosis = ?, updated_at = ?"
                " WHERE id = ? AND diagnosis IS NULL",
                (json.dumps(diagnosis), datetime.now(UTC).isoformat(), conversation_id),
            )
        return cursor.rowcount == 1
