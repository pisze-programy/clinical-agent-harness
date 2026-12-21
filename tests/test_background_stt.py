from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from clinical_harness.api import app as api_module
from clinical_harness.background.live_session import LiveCallGate, LiveCallSession
from clinical_harness.background.models import (
    CallJobRecord,
    CallSummaryNote,
    JobMode,
    TranscriptChunk,
)
from clinical_harness.background.transcribe import stream_dry_text_chunks
from clinical_harness.background.worker import process_job
from clinical_harness.domain.models import Citation
from clinical_harness.harness.types import ChatRequest, ChatResponse

EVAL_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "live_gate_evals.json"


class FakeCheckpointStore:
    def __init__(self) -> None:
        self.notes: list[tuple[str, str]] = []

    def append_context_note(self, thread_id: str, note: str) -> None:
        self.notes.append((thread_id, note))


class FakeHarness:
    def __init__(
        self,
        answer: str = "Avoid ibuprofen with warfarin [pat-101] [PMID:12345].",
    ) -> None:
        self.answer = answer
        self.requests: list[ChatRequest] = []

    def run_turn(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        return ChatResponse(
            thread_id=request.thread_id,
            answer=self.answer,
            stop_reason="end_turn",
            citations=[
                Citation(source_type="patient", source_id="pat-101", label="Martha Jenkins"),
                Citation(source_type="literature", source_id="PMID:12345", label="Warfarin-NSAID"),
            ],
            refused=False,
            grounded=True,
        )


def test_live_gate_eval_dataset() -> None:
    cases: list[dict[str, Any]] = json.loads(EVAL_DATA_PATH.read_text(encoding="utf-8"))
    assert len(cases) >= 8

    for case in cases:
        gate = LiveCallGate()
        decisions = [gate.evaluate(TranscriptChunk.model_validate(c)) for c in case["chunks"]]
        actual_actions = [d.action for d in decisions]
        assert actual_actions == case["expected_actions"], (
            f"Case '{case['id']}' failed: got {actual_actions}, expected {case['expected_actions']}"
        )
        expected_sub = case.get("expected_final_buffered_contains")
        if expected_sub:
            assert expected_sub in decisions[-1].buffered_text


def test_live_call_session_waits_injects_acts_and_supports_manual_query() -> None:
    checkpoints = FakeCheckpointStore()
    harness = FakeHarness()
    session = LiveCallSession(
        thread_id="live-pat-101",
        patient_id="pat-101",
        harness=harness,
        checkpoints=checkpoints,
    )

    partial = session.handle_chunk(
        TranscriptChunk(text="Can we check ibuprofen", is_partial=True, speaker="doctor")
    )
    assert partial.decision.action == "WAIT"
    assert partial.response is None
    assert checkpoints.notes == []
    assert harness.requests == []

    statement = session.handle_chunk(
        TranscriptChunk(
            text="Patient is taking warfarin 5 mg once daily.",
            is_partial=False,
            speaker="doctor",
        )
    )
    assert statement.decision.action == "INJECT_CONTEXT"
    assert statement.response is None
    assert len(checkpoints.notes) == 1
    assert checkpoints.notes[0][0] == "live-pat-101"
    assert harness.requests == []

    trigger = session.handle_chunk(
        TranscriptChunk(
            text="Can she take ibuprofen for knee pain?",
            is_partial=False,
            speaker="patient",
        )
    )
    assert trigger.decision.action == "ACT"
    assert trigger.response is not None
    assert len(checkpoints.notes) == 2
    assert len(harness.requests) == 1
    assert harness.requests[0].thread_id == "live-pat-101"

    manual = session.ask_manual("What analgesic is safer for Martha?")
    assert manual.thread_id == "live-pat-101"
    assert len(harness.requests) == 2


@pytest.mark.asyncio
async def test_stream_dry_text_chunks_emits_partials_before_final() -> None:
    raw = (
        "Doctor: Patient takes warfarin five milligrams daily.\n"
        "Patient: Can I take ibuprofen for knee pain?"
    )
    chunks = [chunk async for chunk in stream_dry_text_chunks(raw)]
    partials = [c for c in chunks if c.is_partial]
    finals = [c for c in chunks if not c.is_partial]

    assert len(partials) >= 2
    assert len(finals) == 2
    assert finals[0].speaker == "doctor"
    assert finals[1].speaker == "patient"
    assert "ibuprofen" in finals[1].text


@pytest.mark.asyncio
async def test_worker_process_dry_text_job_parses_typed_summary() -> None:
    payload = {
        "patient_id": "pat-101",
        "chief_complaint": "Right knee pain for 3 days",
        "assessment": "High bleeding risk if ibuprofen is combined with warfarin.",
        "plan": ["Avoid NSAIDs", "Consider topical analgesia or acetaminophen review"],
        "prescribing_suggestions": [
            {
                "drug_name": "Acetaminophen",
                "rationale": "Avoids NSAID-warfarin GI bleeding interaction.",
                "caution": "Monitor INR if used regularly at high doses.",
                "citations": ["pat-101", "PMID:12345"],
            }
        ],
        "citations": ["pat-101", "PMID:12345"],
    }
    harness = FakeHarness(answer=f"```json\n{json.dumps(payload)}\n```")
    job = CallJobRecord(
        id="call-abc123",
        patient_id="pat-101",
        mode="dry_text",
        status="processing",
        transcript="Patient: Can I take ibuprofen while on warfarin?",
    )

    transcript, summary = await process_job(job, harness)
    assert "ibuprofen" in transcript
    assert isinstance(summary, CallSummaryNote)
    assert summary.patient_id == "pat-101"
    assert len(summary.prescribing_suggestions) == 1
    assert summary.prescribing_suggestions[0].drug_name == "Acetaminophen"
    assert "PMID:12345" in summary.citations


def test_post_calls_validation_and_get_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    stored: dict[str, CallJobRecord] = {}

    def fake_enqueue(
        patient_id: str,
        mode: JobMode,
        audio_path: str | None = None,
        transcript: str | None = None,
    ) -> CallJobRecord:
        record = CallJobRecord(
            id="call-test01",
            patient_id=patient_id,
            mode=mode,
            status="queued",
            audio_path=audio_path,
            transcript=transcript,
        )
        stored[record.id] = record
        return record

    def fake_get(job_id: str) -> CallJobRecord | None:
        return stored.get(job_id)

    monkeypatch.setattr(api_module, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(api_module, "enqueue_job", fake_enqueue)
    monkeypatch.setattr(api_module, "get_job", fake_get)

    client = TestClient(api_module.app)

    bad_empty = client.post("/calls", data={"patient_id": "pat-101"})
    assert bad_empty.status_code == 400

    bad_both = client.post(
        "/calls",
        data={"patient_id": "pat-101", "dry_text": "Hello doctor."},
        files={"audio": ("sample.mp3", b"ID3fakebytes", "audio/mpeg")},
    )
    assert bad_both.status_code == 400

    bad_ext = client.post(
        "/calls",
        data={"patient_id": "pat-101"},
        files={"audio": ("sample.wav", b"RIFFfake", "audio/wav")},
    )
    assert bad_ext.status_code == 400

    ok_text = client.post(
        "/calls",
        data={"patient_id": "pat-101", "dry_text": "Patient asks about ibuprofen."},
    )
    assert ok_text.status_code == 202
    assert ok_text.json()["mode"] == "dry_text"

    ok_audio = client.post(
        "/calls",
        data={"patient_id": "pat-101"},
        files={"audio": ("call_pat101.mp3", b"ID3mp3data", "audio/mpeg")},
    )
    assert ok_audio.status_code == 202
    assert ok_audio.json()["mode"] == "audio"

    found = client.get("/calls/call-test01")
    assert found.status_code == 200
    assert found.json()["id"] == "call-test01"

    missing = client.get("/calls/call-missing")
    assert missing.status_code == 404
