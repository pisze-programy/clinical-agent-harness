from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path


async def stream_mp3_pcm(
    mp3_path: Path,
    chunk_bytes: int = 8192,
) -> AsyncIterator[bytes]:
    """Decode an .mp3 file into 16 kHz mono signed 16-bit PCM chunks via ffmpeg."""
    if not mp3_path.exists():
        raise FileNotFoundError(f"Audio file not found: {mp3_path}")
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")

    process = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(mp3_path),
        "-f",
        "s16le",
        "-ac",
        "1",
        "-ar",
        "16000",
        "pipe:1",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    if process.stdout is None or process.stderr is None:
        raise RuntimeError("ffmpeg process failed to open stdout/stderr pipes")

    completed = False
    try:
        while True:
            chunk = await process.stdout.read(chunk_bytes)
            if not chunk:
                completed = True
                break
            yield chunk
    finally:
        if not completed and process.returncode is None:
            process.terminate()
        stderr_bytes = await process.stderr.read()
        returncode = await process.wait()
        if completed and returncode != 0:
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg exited with code {returncode}: {err_msg}")
