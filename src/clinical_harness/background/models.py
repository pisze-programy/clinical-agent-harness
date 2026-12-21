from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from clinical_harness.harness.types import ChatResponse

GateAction = Literal["WAIT", "INJECT_CONTEXT", "ACT"]
JobMode = Literal["audio", "dry_text"]
JobStatus = Literal["queued", "processing", "done", "failed"]


class TranscriptChunk(BaseModel):
    text: str
    is_partial: bool
    speaker: str = "unknown"
    timestamp_sec: float = 0.0


class GateDecision(BaseModel):
    action: GateAction
    buffered_text: str
    reason: str


class LiveChunkResult(BaseModel):
    decision: GateDecision
    response: ChatResponse | None = None


class PrescribingSuggestion(BaseModel):
    drug_name: str
    rationale: str
    caution: str
    citations: list[str] = Field(default_factory=list)


class CallSummaryNote(BaseModel):
    patient_id: str
    chief_complaint: str
    assessment: str
    plan: list[str] = Field(default_factory=list)
    prescribing_suggestions: list[PrescribingSuggestion] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)


class CallJobRecord(BaseModel):
    id: str
    patient_id: str
    mode: JobMode
    status: JobStatus
    audio_path: str | None = None
    transcript: str | None = None
    summary: CallSummaryNote | None = None
    error: str | None = None
