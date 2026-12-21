from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import Protocol

from clinical_harness.background.models import (
    GateDecision,
    LiveChunkResult,
    TranscriptChunk,
)
from clinical_harness.harness.types import ChatRequest, ChatResponse

_DANGLING_WORDS = frozenset(
    "a about an and are because but can check could currently for if is may might "
    "of on or prescribe should taking the to was were whether with would".split()
)

_REQUEST_CUE_RE = re.compile(
    r"(\?|"
    r"\b(?:can|could|should|may|would)\s+(?:i|we|she|he|they|the patient)\b|"
    r"\b(?:is it safe|is there any|are there any|does .+ interact|check|verify|"
    r"what dose|what dosage|recommend|suggest|safe to take|safe with)\b)",
    re.IGNORECASE,
)

_CLINICAL_TRIGGER_RE = re.compile(
    r"\b(?:interact\w*|allerg\w*|dos(?:e|age|ing)|prescrib\w*|prescription\w*|"
    r"contraindicat\w*|safe(?:ty)?|side effect\w*|conflict\w*|alternative\w*|"
    r"bleed\w*|medicat\w*|drug\w*|rx|"
    r"warfarin|ibuprofen|nsaid\w*|amoxicillin|penicillin|metformin|lisinopril|"
    r"aspirin|acetaminophen)\b",
    re.IGNORECASE,
)


class TurnRunner(Protocol):
    def run_turn(self, request: ChatRequest) -> ChatResponse: ...


class ContextCheckpointStore(Protocol):
    def append_context_note(self, thread_id: str, note: str) -> object: ...


class LiveCallGate:
    """Stateful Wait-vs-Act gate preventing premature LLM triggers on streaming STT."""

    def __init__(self, *, min_words: int = 3) -> None:
        self._min_words = min_words
        self._committed_parts: list[str] = []
        self._active_partial: str = ""

    @property
    def buffered_text(self) -> str:
        parts = [*self._committed_parts]
        if self._active_partial:
            parts.append(self._active_partial)
        return " ".join(parts).strip()

    def reset(self) -> None:
        self._committed_parts.clear()
        self._active_partial = ""

    def _is_complete_utterance(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped or stripped.endswith("..."):
            return False
        if stripped[-1] not in ".?!":
            return False
        words = re.findall(r"[A-Za-z0-9'-]+", stripped)
        if len(words) < self._min_words:
            return False
        return words[-1].lower() not in _DANGLING_WORDS

    def _is_clinical_trigger(self, text: str) -> bool:
        return bool(_REQUEST_CUE_RE.search(text) and _CLINICAL_TRIGGER_RE.search(text))

    def evaluate(self, chunk: TranscriptChunk) -> GateDecision:
        cleaned = chunk.text.strip()
        if not cleaned:
            return GateDecision(
                action="WAIT",
                buffered_text=self.buffered_text,
                reason="empty_chunk",
            )

        if chunk.is_partial:
            self._active_partial = cleaned
            return GateDecision(
                action="WAIT",
                buffered_text=self.buffered_text,
                reason="partial_transcript",
            )

        self._active_partial = ""
        self._committed_parts.append(cleaned)
        combined = " ".join(self._committed_parts).strip()

        if not self._is_complete_utterance(combined):
            return GateDecision(
                action="WAIT",
                buffered_text=combined,
                reason="incomplete_utterance",
            )

        self._committed_parts.clear()
        if self._is_clinical_trigger(combined):
            return GateDecision(
                action="ACT",
                buffered_text=combined,
                reason="clinical_trigger_detected",
            )

        return GateDecision(
            action="INJECT_CONTEXT",
            buffered_text=combined,
            reason="clinical_context_statement",
        )


class LiveCallSession:
    """Coordinate LiveCallGate, out-of-band checkpoint notes, and live AgentHarness turns."""

    def __init__(
        self,
        thread_id: str,
        patient_id: str,
        harness: TurnRunner,
        checkpoints: ContextCheckpointStore,
        gate: LiveCallGate | None = None,
    ) -> None:
        self.thread_id = thread_id
        self.patient_id = patient_id
        self._harness = harness
        self._checkpoints = checkpoints
        self._gate = gate or LiveCallGate()
        self.transcript_lines: list[str] = []

    def handle_chunk(self, chunk: TranscriptChunk) -> LiveChunkResult:
        decision = self._gate.evaluate(chunk)
        if decision.action == "WAIT":
            return LiveChunkResult(decision=decision, response=None)

        note = (
            f"[Live call | patient={self.patient_id} | {chunk.speaker}] "
            f"{decision.buffered_text}"
        )
        self.transcript_lines.append(f"{chunk.speaker}: {decision.buffered_text}")
        self._checkpoints.append_context_note(self.thread_id, note)

        if decision.action == "INJECT_CONTEXT":
            return LiveChunkResult(decision=decision, response=None)

        prompt = (
            f"Live call clinical question for patient {self.patient_id}: "
            f"{decision.buffered_text}"
        )
        response = self._harness.run_turn(
            ChatRequest(thread_id=self.thread_id, message=prompt)
        )
        return LiveChunkResult(decision=decision, response=response)

    def ask_manual(self, question: str) -> ChatResponse:
        return self._harness.run_turn(
            ChatRequest(thread_id=self.thread_id, message=question.strip())
        )

    async def consume_stream(
        self,
        chunks: AsyncIterator[TranscriptChunk],
    ) -> AsyncIterator[LiveChunkResult]:
        async for chunk in chunks:
            yield self.handle_chunk(chunk)
