from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from clinical_harness.background.live_session import LiveCallSession
from clinical_harness.background.transcribe import stream_aws_transcribe, stream_dry_text_chunks
from clinical_harness.config import get_settings
from clinical_harness.db.checkpoints import PostgresCheckpointStore
from clinical_harness.harness.runner import AgentHarness

DEFAULT_DRY_TEXT = (
    "Doctor: Good morning Martha, I see you take warfarin 5 mg daily for atrial fibrillation.\n"
    "Patient: My right knee has been aching for three days.\n"
    "Patient: Can I take ibuprofen 400 mg for the knee pain?"
)


async def _consume_call(
    session: LiveCallSession,
    *,
    mp3_path: Path | None,
    dry_text: str,
    delay_sec: float,
) -> None:
    chunks = (
        stream_aws_transcribe(mp3_path, get_settings().aws_region)
        if mp3_path is not None
        else stream_dry_text_chunks(dry_text, delay_sec=delay_sec)
    )
    async for result in session.consume_stream(chunks):
        decision = result.decision
        print(f"\n[{decision.action}] ({decision.reason}) {decision.buffered_text}")
        if result.response is not None:
            cites = ", ".join(c.source_id for c in result.response.citations) or "none"
            print(f"[AGENT] {result.response.answer}\n[CITATIONS] {cites}")


async def _manual_prompt_loop(session: LiveCallSession) -> None:
    if not sys.stdin.isatty():
        return
    print("Type a live clinical question at any time (or 'quit' to exit):")
    while True:
        try:
            line = await asyncio.to_thread(input, "clinician> ")
        except EOFError:
            break
        query = line.strip()
        if not query:
            continue
        if query.lower() in {"quit", "exit"}:
            break
        response = await asyncio.to_thread(session.ask_manual, query)
        cites = ", ".join(c.source_id for c in response.citations) or "none"
        print(f"[MANUAL ANSWER] {response.answer}\n[CITATIONS] {cites}")


async def run_cli(args: argparse.Namespace) -> None:
    thread_id: str = args.thread_id or f"live-{args.patient_id}"
    checkpoints = PostgresCheckpointStore()
    session = LiveCallSession(
        thread_id=thread_id,
        patient_id=args.patient_id,
        harness=AgentHarness(checkpoints=checkpoints),
        checkpoints=checkpoints,
    )
    print(f"Starting live session thread_id={thread_id} patient_id={args.patient_id}")
    stream_task = asyncio.create_task(
        _consume_call(
            session,
            mp3_path=args.mp3,
            dry_text=args.dry_text or DEFAULT_DRY_TEXT,
            delay_sec=args.delay,
        )
    )
    prompt_task = asyncio.create_task(_manual_prompt_loop(session))
    await asyncio.gather(stream_task, prompt_task)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live clinical call stream with Wait-vs-Act gate.")
    parser.add_argument("--patient-id", default="pat-101")
    parser.add_argument("--thread-id", default=None)
    parser.add_argument("--mp3", type=Path, default=None, help="Stream MP3 via AWS Transcribe.")
    parser.add_argument(
        "--dry-text",
        nargs="?",
        const=DEFAULT_DRY_TEXT,
        default=None,
        help="Stream dry text without AWS STT (optional custom text).",
    )
    parser.add_argument("--delay", type=float, default=0.25, help="Dry-text chunk delay (sec).")
    asyncio.run(run_cli(parser.parse_args()))


if __name__ == "__main__":
    main()
