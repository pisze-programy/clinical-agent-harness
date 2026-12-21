from __future__ import annotations

from typing import Any, Protocol

from clinical_harness.harness.bedrock import BedrockClient
from clinical_harness.harness.types import (
    BedrockTurnResult,
    ChatRequest,
    ChatResponse,
    StepTrace,
)

DEFAULT_SYSTEM_PROMPT = (
    "You assist licensed U.S. healthcare providers with clinical decision support. "
    "Be concise, accurate, and never fabricate patient records or clinical guidelines."
)
EMPTY_RESPONSE_FALLBACK = (
    "No clinical response was generated. Please clarify the patient or clinical question."
)
MAX_STEPS_FALLBACK = (
    "Stopped after reaching the maximum reasoning step limit before a final answer."
)
CONTINUATION_PROMPT = "Continue concisely from where you stopped without repeating prior text."


class LLMClient(Protocol):
    def converse(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        tool_config: dict[str, Any] | None = None,
    ) -> BedrockTurnResult: ...


def _to_assistant_message(turn: BedrockTurnResult) -> dict[str, Any]:
    if turn.assistant_message:
        return turn.assistant_message
    content: list[dict[str, Any]] = [{"text": turn.text}] if turn.text else []
    return {"role": "assistant", "content": content}


class AgentHarness:
    """Bounded turn loop and stop-reason state machine for clinical chat turns."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 6,
    ) -> None:
        self._llm: LLMClient = llm or BedrockClient()
        self._system_prompt = system_prompt
        self._max_steps = max_steps

    def run_turn(self, request: ChatRequest) -> ChatResponse:
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": [{"text": request.message}]}
        ]
        traces: list[StepTrace] = []
        answer_chunks: list[str] = []
        truncated = False

        for step in range(1, self._max_steps + 1):
            turn = self._llm.converse(
                messages=messages,
                system_prompt=self._system_prompt,
            )
            messages.append(_to_assistant_message(turn))
            traces.append(
                StepTrace(
                    step=step,
                    stop_reason=turn.stop_reason,
                    tool_names=[str(u.get("name", "")) for u in turn.tool_uses],
                    text_length=len(turn.text),
                )
            )
            if turn.text:
                answer_chunks.append(turn.text)

            if turn.stop_reason == "end_turn":
                answer = "\n".join(answer_chunks).strip() or EMPTY_RESPONSE_FALLBACK
                return ChatResponse(
                    thread_id=request.thread_id,
                    answer=answer,
                    stop_reason="end_turn",
                    traces=traces,
                    truncated=truncated,
                )

            if turn.stop_reason == "max_tokens":
                truncated = True
                if step < self._max_steps:
                    messages.append(
                        {"role": "user", "content": [{"text": CONTINUATION_PROMPT}]}
                    )
                    continue
                answer = "\n".join(answer_chunks).strip() or MAX_STEPS_FALLBACK
                return ChatResponse(
                    thread_id=request.thread_id,
                    answer=answer,
                    stop_reason="max_tokens",
                    traces=traces,
                    truncated=True,
                )

            if turn.stop_reason == "tool_use":
                answer = (
                    "\n".join(answer_chunks).strip()
                    or "Model requested tool execution, which is not enabled in Lesson 1."
                )
                return ChatResponse(
                    thread_id=request.thread_id,
                    answer=answer,
                    stop_reason="tool_use",
                    traces=traces,
                    truncated=truncated,
                )

            answer = "\n".join(answer_chunks).strip() or EMPTY_RESPONSE_FALLBACK
            return ChatResponse(
                thread_id=request.thread_id,
                answer=answer,
                stop_reason=turn.stop_reason,
                traces=traces,
                truncated=truncated,
            )

        answer = "\n".join(answer_chunks).strip() or MAX_STEPS_FALLBACK
        return ChatResponse(
            thread_id=request.thread_id,
            answer=answer,
            stop_reason="max_steps",
            traces=traces,
            truncated=truncated,
        )
