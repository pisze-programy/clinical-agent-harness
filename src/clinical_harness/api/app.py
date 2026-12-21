from __future__ import annotations

import uuid
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from clinical_harness.background.jobs import enqueue_job, get_job
from clinical_harness.background.models import CallJobRecord
from clinical_harness.harness.runner import AgentHarness
from clinical_harness.harness.types import ChatRequest, ChatResponse

UPLOAD_DIR = Path("data/uploads")

app = FastAPI(title="Clinical Agent Harness", version="0.1.0")


@lru_cache(maxsize=1)
def get_harness() -> AgentHarness:
    return AgentHarness()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    return get_harness().run_turn(request)


@app.post("/calls", response_model=CallJobRecord, status_code=202)
async def create_call_job(
    patient_id: Annotated[str, Form(min_length=1)],
    audio: Annotated[UploadFile | None, File()] = None,
    dry_text: Annotated[str | None, Form()] = None,
) -> CallJobRecord:
    has_audio = audio is not None and bool(audio.filename)
    has_text = dry_text is not None and bool(dry_text.strip())
    if has_audio == has_text:
        raise HTTPException(
            status_code=400,
            detail="Provide either an .mp3 audio upload or non-empty dry_text, not both.",
        )

    cleaned_patient_id = patient_id.strip()
    if not cleaned_patient_id:
        raise HTTPException(status_code=400, detail="patient_id must not be empty.")
    if has_audio and audio is not None and audio.filename is not None:
        safe_name = Path(audio.filename).name
        if not safe_name.lower().endswith(".mp3"):
            raise HTTPException(status_code=400, detail="Only .mp3 audio uploads are supported.")
        payload = await audio.read()
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded .mp3 file is empty.")
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        dest_path = UPLOAD_DIR / f"{uuid.uuid4().hex[:12]}_{safe_name}"
        dest_path.write_bytes(payload)
        return enqueue_job(
            patient_id=cleaned_patient_id,
            mode="audio",
            audio_path=str(dest_path),
        )

    if dry_text is None:
        raise HTTPException(status_code=400, detail="dry_text is required.")
    return enqueue_job(
        patient_id=cleaned_patient_id,
        mode="dry_text",
        transcript=dry_text.strip(),
    )


@app.get("/calls/{job_id}", response_model=CallJobRecord)
def read_call_job(job_id: str) -> CallJobRecord:
    record = get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Call job '{job_id}' not found.")
    return record
