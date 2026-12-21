from __future__ import annotations

import copy
import json
from typing import Any, Protocol

from pydantic import BaseModel, Field

from clinical_harness.config import Settings, get_settings
from clinical_harness.db.connection import get_connection


class Checkpoint(BaseModel):
    thread_id: str
    step: int
    messages: list[dict[str, Any]] = Field(default_factory=list)


class CheckpointStore(Protocol):
    def load_latest(self, thread_id: str) -> Checkpoint | None: ...

    def save(self, thread_id: str, step: int, messages: list[dict[str, Any]]) -> Checkpoint: ...

    def fork_from_step(
        self,
        source_thread_id: str,
        step: int,
        new_thread_id: str,
    ) -> Checkpoint: ...

    def append_context_note(self, thread_id: str, note: str) -> Checkpoint: ...


def append_user_text(messages: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Append user text while preserving Bedrock's alternating user/assistant role contract."""
    updated = copy.deepcopy(messages)
    if updated and updated[-1].get("role") == "user":
        content = updated[-1].setdefault("content", [])
        if isinstance(content, list):
            content.append({"text": text})
            return updated
    updated.append({"role": "user", "content": [{"text": text}]})
    return updated


class InMemoryCheckpointStore:
    """Offline CheckpointStore for unit tests and local dry runs."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, int], list[dict[str, Any]]] = {}

    def load_latest(self, thread_id: str) -> Checkpoint | None:
        steps = [step for (tid, step) in self._rows if tid == thread_id]
        if not steps:
            return None
        latest = max(steps)
        return Checkpoint(
            thread_id=thread_id,
            step=latest,
            messages=copy.deepcopy(self._rows[(thread_id, latest)]),
        )

    def save(self, thread_id: str, step: int, messages: list[dict[str, Any]]) -> Checkpoint:
        snapshot = copy.deepcopy(messages)
        self._rows[(thread_id, step)] = snapshot
        return Checkpoint(thread_id=thread_id, step=step, messages=copy.deepcopy(snapshot))

    def fork_from_step(
        self,
        source_thread_id: str,
        step: int,
        new_thread_id: str,
    ) -> Checkpoint:
        key = (source_thread_id, step)
        if key not in self._rows:
            raise ValueError(f"Checkpoint not found for thread={source_thread_id!r}, step={step}")
        return self.save(new_thread_id, step, self._rows[key])

    def append_context_note(self, thread_id: str, note: str) -> Checkpoint:
        latest = self.load_latest(thread_id)
        prior_messages = latest.messages if latest else []
        next_step = (latest.step + 1) if latest else 1
        updated = append_user_text(prior_messages, f"[LIVE CALL CONTEXT] {note}")
        return self.save(thread_id, next_step, updated)


class PostgresCheckpointStore:
    """Persist, replay, and fork conversation state by (thread_id, step) in PostgreSQL."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def load_latest(self, thread_id: str) -> Checkpoint | None:
        with get_connection(self._settings, register_vec=False) as conn:
            row = conn.execute(
                """
                SELECT thread_id, step, messages_json
                FROM checkpoints
                WHERE thread_id = %s
                ORDER BY step DESC
                LIMIT 1
                """,
                (thread_id,),
            ).fetchone()
        if row is None:
            return None
        return Checkpoint(
            thread_id=str(row["thread_id"]),
            step=int(row["step"]),
            messages=list(row["messages_json"]),
        )

    def save(self, thread_id: str, step: int, messages: list[dict[str, Any]]) -> Checkpoint:
        snapshot = copy.deepcopy(messages)
        with get_connection(self._settings, register_vec=False) as conn:
            conn.execute(
                """
                INSERT INTO checkpoints (thread_id, step, messages_json)
                VALUES (%s, %s, %s::jsonb)
                ON CONFLICT (thread_id, step)
                DO UPDATE SET messages_json = EXCLUDED.messages_json
                """,
                (thread_id, step, json.dumps(snapshot)),
            )
        return Checkpoint(thread_id=thread_id, step=step, messages=snapshot)

    def fork_from_step(
        self,
        source_thread_id: str,
        step: int,
        new_thread_id: str,
    ) -> Checkpoint:
        with get_connection(self._settings, register_vec=False) as conn:
            row = conn.execute(
                """
                SELECT messages_json
                FROM checkpoints
                WHERE thread_id = %s AND step = %s
                """,
                (source_thread_id, step),
            ).fetchone()
        if row is None:
            raise ValueError(f"Checkpoint not found for thread={source_thread_id!r}, step={step}")
        return self.save(new_thread_id, step, list(row["messages_json"]))

    def append_context_note(self, thread_id: str, note: str) -> Checkpoint:
        latest = self.load_latest(thread_id)
        prior_messages = latest.messages if latest else []
        next_step = (latest.step + 1) if latest else 1
        updated = append_user_text(prior_messages, f"[LIVE CALL CONTEXT] {note}")
        return self.save(thread_id, next_step, updated)
