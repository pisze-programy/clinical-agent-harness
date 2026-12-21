# 08 · Gate live call streams and run a post-call background agent

Start: `lesson-8` · Finished solution: `main` (`lesson-final`)

**Outcome:** Gate streaming clinical speech with a stateful `WAIT`/`INJECT_CONTEXT`/`ACT` turn gate and run a durable PostgreSQL-backed post-call STT and summary worker.

## The engineering idea

A chat agent describes an interface. A background agent describes a lifecycle. Through `lesson-8`, `AgentHarness` only runs when a clinician sends a finished prompt to `POST /chat`. Real telehealth workflows split across two phases: live speech streaming in unstable fragments during the visit, and asynchronous chart summarization after hang-up.

Streaming ASR constantly revises its last few words. Triggering `AgentHarness.run_turn` on `is_partial=True` chunks or unfinished clauses like `"Patient is currently taking"` fires premature tool calls on half-spoken drug names and interrupts the consultation. Even finalized statements like `"Patient reports right knee swelling"` should silently update context rather than demanding an agent reply.

You solve live calls with `LiveCallGate` (`WAIT`, `INJECT_CONTEXT`, `ACT`) and `LiveCallSession`, which persists finalized utterances onto the shared checkpoint thread. For post-call notes, `POST /calls` enqueues a row in `call_jobs` (`202 Accepted`), while `clinical_harness.background.worker` claims rows with `FOR UPDATE SKIP LOCKED`, streams `.mp3` audio via `ffmpeg` into AWS Transcribe (or uses `dry_text`), and stores a typed `CallSummaryNote`.

### Live vs post-call boundaries

- **`LiveCallGate`:** Returns `WAIT` on partials and unfinished clauses, `INJECT_CONTEXT` on complete non-trigger statements, and `ACT` only on complete utterances matching both a request cue and a clinical trigger.
- **`LiveCallSession`:** Persists every finalized utterance with `checkpoints.append_context_note`, keeping live audio and manual `ask_manual()` queries on one `thread_id`.
- **Durable `call_jobs` queue:** PostgreSQL lifecycle (`queued` -> `processing` -> `done` | `failed`) exposed at `POST /calls` and `GET /calls/{job_id}` and claimed safely by concurrent workers.

## See it in the lab

Inspect `src/clinical_harness/api/app.py` on `lesson-8`. Only `/health` and `/chat` exist, and `src/clinical_harness/background/` is absent—leaving no streaming turn gate and no asynchronous post-call worker.

## Live coding

Unprefixed context stays, `+` lines are added, and `-` lines are removed.

### Edit 1 · `src/clinical_harness/background/live_session.py`

Define the typed models (`TranscriptChunk`, `GateDecision`, `LiveChunkResult`, `CallSummaryNote`, `PrescribingSuggestion`, `CallJobRecord`) in `src/clinical_harness/background/models.py` (see `main`), then build `LiveCallGate` to hold incomplete speech before acting.

```python
_DANGLING_WORDS = frozenset(
    "a about an and are because but can check could currently for if is may might "
    "of on or prescribe should taking the to was were whether with would".split()
)

class LiveCallGate:
    def _is_complete_utterance(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped or stripped.endswith("...") or stripped[-1] not in ".?!":
            return False
        words = re.findall(r"[A-Za-z0-9'-]+", stripped)
        return len(words) >= self._min_words and words[-1].lower() not in _DANGLING_WORDS

    def evaluate(self, chunk: TranscriptChunk) -> GateDecision:
        cleaned = chunk.text.strip()
        if not cleaned:
            return GateDecision(action="WAIT", buffered_text=self.buffered_text, reason="empty_chunk")
        if chunk.is_partial:
            self._active_partial = cleaned
            return GateDecision(action="WAIT", buffered_text=self.buffered_text, reason="partial_transcript")

        self._active_partial = ""
        self._committed_parts.append(cleaned)
        combined = " ".join(self._committed_parts).strip()
        if not self._is_complete_utterance(combined):
            return GateDecision(action="WAIT", buffered_text=combined, reason="incomplete_utterance")

        self._committed_parts.clear()
        if self._is_clinical_trigger(combined):
            return GateDecision(action="ACT", buffered_text=combined, reason="clinical_trigger_detected")
        return GateDecision(action="INJECT_CONTEXT", buffered_text=combined, reason="clinical_context_statement")
```

Holding `WAIT` on `is_partial=True`, missing terminal punctuation, trailing ellipses (`...`), and `_DANGLING_WORDS` (`taking`, `check`, `with`, `and`) guarantees the agent never fires mid-sentence. Requiring both `_REQUEST_CUE_RE` and `_CLINICAL_TRIGGER_RE` (full patterns on `main`) routes non-clinical scheduling questions to `INJECT_CONTEXT` instead of interrupting the visit.

### Edit 2 · `src/clinical_harness/background/live_session.py`

Add `LiveCallSession` to commit finalized utterances to checkpoints and run `AgentHarness` only on `ACT` or manual queries.

```python
class LiveCallSession:
    def handle_chunk(self, chunk: TranscriptChunk) -> LiveChunkResult:
        decision = self._gate.evaluate(chunk)
        if decision.action == "WAIT":
            return LiveChunkResult(decision=decision, response=None)

        note = f"[Live call | patient={self.patient_id} | {chunk.speaker}] {decision.buffered_text}"
        self.transcript_lines.append(f"{chunk.speaker}: {decision.buffered_text}")
        self._checkpoints.append_context_note(self.thread_id, note)
        if decision.action == "INJECT_CONTEXT":
            return LiveChunkResult(decision=decision, response=None)

        prompt = f"Live call clinical question for patient {self.patient_id}: {decision.buffered_text}"
        response = self._harness.run_turn(ChatRequest(thread_id=self.thread_id, message=prompt))
        return LiveChunkResult(decision=decision, response=response)

    def ask_manual(self, question: str) -> ChatResponse:
        return self._harness.run_turn(ChatRequest(thread_id=self.thread_id, message=question.strip()))
```

Writing out-of-band context notes on every finalized utterance ensures manual clinician queries (`ask_manual()` or `scripts/live_call_cli.py`) automatically inherit everything said earlier in the call.

### Edit 3 · `src/clinical_harness/background/audio_stream.py` and `transcribe.py`

Decode `.mp3` files to 16 kHz mono signed 16-bit PCM with `ffmpeg` (`stream_mp3_pcm`), feed PCM chunks into `TranscribeStreamingClient` (`stream_aws_transcribe`), and provide `stream_dry_text_chunks` for offline runs.

```python
# src/clinical_harness/background/audio_stream.py -> stream_mp3_pcm
process = await asyncio.create_subprocess_exec(
    "ffmpeg", "-hide_banner", "-loglevel", "error",
    "-i", str(mp3_path), "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1",
    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
)
# src/clinical_harness/background/transcribe.py -> stream_aws_transcribe
stream = await TranscribeStreamingClient(region=region).start_stream_transcription(
    language_code="en-US", media_sample_rate_hz=16000, media_encoding="pcm", show_speaker_label=True,
)
```

Piping a two-voice `.mp3` (`scripts/make_sample_audio.py`) through `ffmpeg` reproduces live PCM streaming and speaker diarization without WebRTC browser overhead, while `stream_dry_text_chunks` emits realistic partial-before-final streams offline at zero AWS cost.

### Edit 4 · `src/clinical_harness/background/jobs.py`

Implement `enqueue_job`, `claim_next_job`, `complete_job`, `fail_job`, and `get_job` against `call_jobs`.

```python
def claim_next_job(*, settings: Settings | None = None) -> CallJobRecord | None:
    with get_connection(settings, register_vec=False) as conn:
        row = conn.execute(
            """
            WITH next_job AS (
                SELECT id FROM call_jobs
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
```

`FOR UPDATE SKIP LOCKED` lets multiple worker processes poll `call_jobs` concurrently without double-processing a call: PostgreSQL locks the oldest queued row for one worker and skips it for every peer.

### Edit 5 · `src/clinical_harness/api/app.py` and `src/clinical_harness/background/worker.py`

Add `POST /calls` (`202`) and `GET /calls/{job_id}` in FastAPI, and implement `process_job`, `parse_summary_note`, and `run_once` in `worker.py` (along with `data/live_gate_evals.json`, `scripts/live_call_cli.py`, and `tests/test_background_stt.py` on `main`).

```diff
-from fastapi import FastAPI
+from typing import Annotated
+from fastapi import FastAPI, File, Form, HTTPException, UploadFile
+from clinical_harness.background.jobs import enqueue_job, get_job
+from clinical_harness.background.models import CallJobRecord
...
+@app.post("/calls", response_model=CallJobRecord, status_code=202)
+async def create_call_job(
+    patient_id: Annotated[str, Form(min_length=1)],
+    audio: Annotated[UploadFile | None, File()] = None,
+    dry_text: Annotated[str | None, Form()] = None,
+) -> CallJobRecord:
+    has_audio = audio is not None and bool(audio.filename)
+    has_text = dry_text is not None and bool(dry_text.strip())
+    if has_audio == has_text:
+        raise HTTPException(
+            status_code=400,
+            detail="Provide either an .mp3 audio upload or non-empty dry_text, not both.",
+        )
+    # Save valid .mp3 to UPLOAD_DIR -> enqueue_job(..., mode="audio"); else mode="dry_text"
+
+@app.get("/calls/{job_id}", response_model=CallJobRecord)
+def read_call_job(job_id: str) -> CallJobRecord:
+    record = get_job(job_id)
+    if record is None:
+        raise HTTPException(status_code=404, detail=f"Call job '{job_id}' not found.")
+    return record
```

Returning `202` decouples slow STT and Bedrock loops from HTTP timeouts. In `worker.py`, `process_job` runs `harness.run_turn` via `asyncio.to_thread` on `thread_id=f"postcall-{job.id}"`, parses `CallSummaryNote` with graceful fallback, merges tool `response.citations`, and records exceptions via `fail_job`. Run `mypy` and `ruff` before testing.

## Verify

```bash
uv run pytest tests/test_background_stt.py tests/test_harness_unit.py
uv run python scripts/live_call_cli.py --dry-text
uv run python -m clinical_harness.background.worker --once
```

All 9 gate cases in `data/live_gate_evals.json` and all tests in `tests/test_background_stt.py` pass; the CLI prints `[WAIT]`, `[INJECT_CONTEXT]`, and `[ACT]` live; and the worker claims one `call_jobs` row and writes `summary_json`.

## Break it on purpose

Temporarily remove the terminal-punctuation and `_DANGLING_WORDS` checks in `LiveCallGate._is_complete_utterance`, then run the partial-sentence premature-trigger drill:

```bash
uv run python -c '
from clinical_harness.background import LiveCallGate, TranscriptChunk
gate = LiveCallGate()
for text in ["Patient is currently taking", "warfarin 5 mg daily for atrial fibrillation."]:
    print(gate.evaluate(TranscriptChunk(text=text, is_partial=False, speaker="doctor")))
'
uv run pytest tests/test_background_stt.py -k test_live_gate_eval_dataset
```

`"Patient is currently taking"` fires prematurely instead of returning `WAIT` (`incomplete_utterance`), breaking `incomplete-trailing-statement-waits-then-injects`. Restore `_is_complete_utterance` and explain why checking `is_partial` alone fails when ASR pauses mid-clause.

## Engineering challenge

If a worker dies from `SIGKILL` mid-`process_job`, its `call_jobs` row stays stuck in `status = 'processing'`. What lease columns and reaper query would safely reclaim abandoned jobs without double-generating clinical notes?

## Catch up

```bash
git status --short
git stash push -u -m "lesson 8 progress"
git switch main
```

Switching branches changes Python code only; PostgreSQL tables (`call_jobs`, `checkpoints`), files in `data/uploads`, and `pgvector` rows remain on disk.

**Common mistake:** Calling `AgentHarness.run_turn` synchronously on the `asyncio` event loop inside `worker.py` or `live_call_cli.py`. Blocking `boto3` and `psycopg` calls starve concurrent audio streaming unless offloaded with `asyncio.to_thread`.

**Optional extension:** Push `LiveCallSession` decisions over a FastAPI WebSocket so a telehealth browser UI renders silent context updates for `INJECT_CONTEXT` and clinical alerts for `ACT`.
