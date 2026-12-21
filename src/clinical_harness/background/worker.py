from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
from pathlib import Path

from pydantic import ValidationError

from clinical_harness.background.jobs import claim_next_job, complete_job, fail_job
from clinical_harness.background.live_session import TurnRunner
from clinical_harness.background.models import CallJobRecord, CallSummaryNote
from clinical_harness.background.transcribe import stream_aws_transcribe
from clinical_harness.config import Settings, get_settings
from clinical_harness.harness.runner import AgentHarness
from clinical_harness.harness.types import ChatRequest, ChatResponse

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
logger = logging.getLogger(__name__)


def _build_summary_prompt(patient_id: str, transcript: str) -> str:
    return (
        f"Review this completed telehealth call transcript for patient {patient_id}. "
        "First inspect the patient record, active prescriptions, and relevant medical literature. "
        "Return ONLY valid JSON matching this schema:\n"
        '{"patient_id": str, "chief_complaint": str, "assessment": str, '
        '"plan": [str], "prescribing_suggestions": '
        '[{"drug_name": str, "rationale": str, "caution": str, "citations": [str]}], '
        '"citations": [str]}\n\n'
        f"Transcript:\n{transcript}"
    )


def parse_summary_note(patient_id: str, response: ChatResponse) -> CallSummaryNote:
    response_citations = [c.source_id for c in response.citations]
    raw = response.answer.strip()
    match = _JSON_BLOCK_RE.search(raw)
    candidate = match.group(1) if match else raw

    try:
        data = json.loads(candidate)
        if isinstance(data, dict):
            data.setdefault("patient_id", patient_id)
            note = CallSummaryNote.model_validate(data)
            merged_citations = list(dict.fromkeys([*note.citations, *response_citations]))
            return note.model_copy(update={"citations": merged_citations})
    except (json.JSONDecodeError, ValidationError) as exc:
        logger.warning(
            "Falling back to unstructured CallSummaryNote for patient %s: %s",
            patient_id,
            exc,
        )

    return CallSummaryNote(
        patient_id=patient_id,
        chief_complaint="Post-call clinical review",
        assessment=raw or "No clinical assessment generated.",
        plan=[],
        prescribing_suggestions=[],
        citations=response_citations,
    )


async def transcribe_audio_file(mp3_path: Path, region: str) -> str:
    lines: list[str] = []
    async for chunk in stream_aws_transcribe(mp3_path, region):
        if not chunk.is_partial and chunk.text.strip():
            lines.append(f"{chunk.speaker}: {chunk.text.strip()}")
    transcript = "\n".join(lines).strip()
    if not transcript:
        raise RuntimeError(f"No finalized transcript received for {mp3_path}")
    return transcript


async def process_job(
    job: CallJobRecord,
    harness: TurnRunner,
    *,
    settings: Settings | None = None,
) -> tuple[str, CallSummaryNote]:
    if job.mode == "audio":
        if not job.audio_path:
            raise ValueError(f"Audio job {job.id} is missing audio_path")
        cfg = settings or get_settings()
        transcript = await transcribe_audio_file(Path(job.audio_path), cfg.aws_region)
    else:
        transcript = (job.transcript or "").strip()
        if not transcript:
            raise ValueError(f"Dry-text job {job.id} is missing transcript")

    prompt = _build_summary_prompt(job.patient_id, transcript)
    response = await asyncio.to_thread(
        harness.run_turn,
        ChatRequest(thread_id=f"postcall-{job.id}", message=prompt),
    )
    summary = parse_summary_note(job.patient_id, response)
    return transcript, summary


async def run_once(
    harness: TurnRunner | None = None,
    *,
    settings: Settings | None = None,
) -> CallJobRecord | None:
    job = claim_next_job(settings=settings)
    if job is None:
        return None

    runner: TurnRunner = harness or AgentHarness()
    try:
        transcript, summary = await process_job(job, runner, settings=settings)
    except Exception as exc:
        return fail_job(job.id, str(exc), settings=settings)

    return complete_job(job.id, transcript, summary, settings=settings)


async def run_worker_loop(*, poll_interval_sec: float = 2.0, once: bool = False) -> None:
    harness = AgentHarness()
    while True:
        record = await run_once(harness=harness)
        if record is not None:
            print(f"[worker] job={record.id} status={record.status}")
        if once:
            break
        if record is None:
            await asyncio.sleep(poll_interval_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-call background STT & summary worker.")
    parser.add_argument("--once", action="store_true", help="Process one queued job and exit.")
    parser.add_argument("--poll-interval", type=float, default=2.0, help="Poll interval (sec).")
    args = parser.parse_args()
    asyncio.run(run_worker_loop(poll_interval_sec=args.poll_interval, once=args.once))


if __name__ == "__main__":
    main()
