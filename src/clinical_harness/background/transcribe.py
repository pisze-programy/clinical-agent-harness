from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from clinical_harness.background.audio_stream import stream_mp3_pcm
from clinical_harness.background.models import TranscriptChunk

_SPEAKER_PREFIX_RE = re.compile(r"^(?P<speaker>[A-Za-z][A-Za-z0-9 _-]{0,20}):\s*(?P<text>.+)$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!])\s+")


def _split_utterances(raw_text: str) -> list[tuple[str, str]]:
    utterances: list[tuple[str, str]] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        speaker = "unknown"
        match = _SPEAKER_PREFIX_RE.match(line)
        if match:
            speaker = match.group("speaker").strip().lower()
            line = match.group("text").strip()
        for sentence in _SENTENCE_SPLIT_RE.split(line):
            cleaned = sentence.strip()
            if cleaned:
                utterances.append((speaker, cleaned))
    return utterances


async def stream_dry_text_chunks(
    raw_text: str,
    *,
    delay_sec: float = 0.0,
) -> AsyncIterator[TranscriptChunk]:
    """Emit incremental partial chunks followed by a final chunk for offline testing."""
    timestamp = 0.0
    for speaker, utterance in _split_utterances(raw_text):
        words = utterance.split()
        if len(words) >= 4:
            step = max(2, len(words) // 3)
            for end_idx in range(step, len(words), step):
                partial_text = " ".join(words[:end_idx])
                yield TranscriptChunk(
                    text=partial_text,
                    is_partial=True,
                    speaker=speaker,
                    timestamp_sec=round(timestamp, 2),
                )
                timestamp += 0.35
                if delay_sec > 0:
                    await asyncio.sleep(delay_sec)

        yield TranscriptChunk(
            text=utterance,
            is_partial=False,
            speaker=speaker,
            timestamp_sec=round(timestamp, 2),
        )
        timestamp += 0.65
        if delay_sec > 0:
            await asyncio.sleep(delay_sec)


async def stream_aws_transcribe(
    mp3_path: Path,
    region: str,
) -> AsyncIterator[TranscriptChunk]:
    """Stream 16 kHz PCM audio into AWS Transcribe Streaming and yield transcript chunks."""
    from amazon_transcribe.client import TranscribeStreamingClient

    client: Any = TranscribeStreamingClient(region=region)
    stream: Any = await client.start_stream_transcription(
        language_code="en-US",
        media_sample_rate_hz=16000,
        media_encoding="pcm",
        show_speaker_label=True,
    )

    async def _feed_audio() -> None:
        async for pcm_chunk in stream_mp3_pcm(mp3_path):
            await stream.input_stream.send_audio_event(audio_chunk=pcm_chunk)
        await stream.input_stream.end_stream()

    sender = asyncio.create_task(_feed_audio())
    try:
        async for event in stream.output_stream:
            transcript = getattr(event, "transcript", None)
            results = getattr(transcript, "results", None) or []
            for result in results:
                alternatives = getattr(result, "alternatives", None) or []
                if not alternatives:
                    continue
                alt = alternatives[0]
                text = str(getattr(alt, "transcript", "")).strip()
                if not text:
                    continue
                items = getattr(alt, "items", None) or []
                raw_speaker = next(
                    (
                        str(getattr(item, "speaker", ""))
                        for item in items
                        if getattr(item, "speaker", None)
                    ),
                    "",
                )
                speaker = f"spk_{raw_speaker}" if raw_speaker else "unknown"
                start_time = float(getattr(result, "start_time", 0.0) or 0.0)
                is_partial = bool(getattr(result, "is_partial", False))
                yield TranscriptChunk(
                    text=text,
                    is_partial=is_partial,
                    speaker=speaker,
                    timestamp_sec=round(start_time, 2),
                )
        await sender
    finally:
        if not sender.done():
            sender.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sender
