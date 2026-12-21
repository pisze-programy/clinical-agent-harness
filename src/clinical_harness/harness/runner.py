from __future__ import annotations

from typing import Any, Protocol

from clinical_harness.harness.bedrock import BedrockClient
from clinical_harness.harness.types import BedrockTurnResult, ChatRequest, ChatResponse

DEFAULT_SYSTEM_PROMPT = (
    "You assist licensed U.S. healthcare providers with clinical decision support. "
    "Be concise, accurate, and never fabricate patient records or clinical guidelines."
)


class LLMClient(Protocol):
    def converse(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        tool_config: dict[str, Any] | None = None,
    ) -> BedrockTurnResult: ...


class AgentHarness:
    """Naive single-shot chat wrapper (Lesson 1 starting point)."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self._llm: LLMClient = llm or BedrockClient()
        self._system_prompt = system_prompt

    def run_turn(self, request: ChatRequest) -> ChatResponse:
        messages = [{"role": "user", "content": [{"text": request.message}]}]
        result = self._llm.converse(messages=messages, system_prompt=self._system_prompt)
        return ChatResponse(
            thread_id=request.thread_id,
            answer=result.text,
            stop_reason=result.stop_reason,
        )
