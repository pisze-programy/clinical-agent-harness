from __future__ import annotations

import json
import uuid
from typing import Any

from clinical_harness.background.models import CallJobRecord, CallSummaryNote, JobMode
from clinical_harness.config import Settings
from clinical_harness.db.connection import get_connection


def _row_to_record(row: dict[str, Any]) -> CallJobRecord:
    raw_summary = row.get("summary_json")
    summary: CallSummaryNote | None = None
    if raw_summary is not None:
        payload = json.loads(raw_summary) if isinstance(raw_summary, str) else raw_summary
        summary = CallSummaryNote.model_validate(payload)

    return CallJobRecord(
        id=str(row["id"]),
        patient_id=str(row["patient_id"]),
        mode=row["mode"],
        status=row["status"],
        audio_path=row.get("audio_path"),
        transcript=row.get("transcript"),
        summary=summary,
        error=row.get("error"),
    )


def enqueue_job(
    patient_id: str,
    mode: JobMode,
    audio_path: str | None = None,
    transcript: str | None = None,
    *,
    settings: Settings | None = None,
) -> CallJobRecord:
    if mode == "audio" and not audio_path:
        raise ValueError("audio_path is required when mode is 'audio'")
    if mode == "dry_text" and not (transcript and transcript.strip()):
        raise ValueError("transcript is required when mode is 'dry_text'")

    job_id = f"call-{uuid.uuid4().hex[:12]}"
    with get_connection(settings, register_vec=False) as conn:
        row = conn.execute(
            """
            INSERT INTO call_jobs (id, patient_id, mode, audio_path, transcript, status)
            VALUES (%s, %s, %s, %s, %s, 'queued')
            RETURNING id, patient_id, mode, status, audio_path, transcript, summary_json, error
            """,
            (job_id, patient_id, mode, audio_path, transcript),
        ).fetchone()
    if row is None:
        raise RuntimeError(f"Failed to insert call job {job_id}")
    return _row_to_record(row)


def claim_next_job(*, settings: Settings | None = None) -> CallJobRecord | None:
    with get_connection(settings, register_vec=False) as conn:
        row = conn.execute(
            """
            WITH next_job AS (
                SELECT id
                FROM call_jobs
                WHERE status = 'queued'
                ORDER BY created_at ASC
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            )
            UPDATE call_jobs AS cj
            SET status = 'processing', updated_at = NOW()
            FROM next_job
            WHERE cj.id = next_job.id
            RETURNING cj.id, cj.patient_id, cj.mode, cj.status, cj.audio_path,
                      cj.transcript, cj.summary_json, cj.error
            """
        ).fetchone()
    return _row_to_record(row) if row is not None else None


def complete_job(
    job_id: str,
    transcript: str,
    summary: CallSummaryNote,
    *,
    settings: Settings | None = None,
) -> CallJobRecord | None:
    with get_connection(settings, register_vec=False) as conn:
        row = conn.execute(
            """
            UPDATE call_jobs
            SET status = 'done',
                transcript = %s,
                summary_json = %s::jsonb,
                error = NULL,
                updated_at = NOW()
            WHERE id = %s
            RETURNING id, patient_id, mode, status, audio_path, transcript, summary_json, error
            """,
            (transcript, summary.model_dump_json(), job_id),
        ).fetchone()
    return _row_to_record(row) if row is not None else None


def fail_job(
    job_id: str,
    error: str,
    *,
    settings: Settings | None = None,
) -> CallJobRecord | None:
    with get_connection(settings, register_vec=False) as conn:
        row = conn.execute(
            """
            UPDATE call_jobs
            SET status = 'failed',
                error = %s,
                updated_at = NOW()
            WHERE id = %s
            RETURNING id, patient_id, mode, status, audio_path, transcript, summary_json, error
            """,
            (error, job_id),
        ).fetchone()
    return _row_to_record(row) if row is not None else None


def get_job(job_id: str, *, settings: Settings | None = None) -> CallJobRecord | None:
    with get_connection(settings, register_vec=False) as conn:
        row = conn.execute(
            """
            SELECT id, patient_id, mode, status, audio_path, transcript, summary_json, error
            FROM call_jobs
            WHERE id = %s
            """,
            (job_id,),
        ).fetchone()
    return _row_to_record(row) if row is not None else None
