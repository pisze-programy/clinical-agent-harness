from __future__ import annotations

from typing import Any, Protocol

from clinical_harness.harness.bedrock import BedrockClient
from clinical_harness.harness.tools import ToolRegistry, build_default_registry
from clinical_harness.harness.types import (
    BedrockTurnResult,
    ChatRequest,
    ChatResponse,
    StepTrace,
    ToolCallRecord,
)

DEFAULT_SYSTEM_PROMPT = (
    "You assist licensed U.S. healthcare providers with clinical decision support. "
    "Use the patient and prescription tools before answering patient-specific questions. "
    "Never fabricate patient records or medications."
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
    """Bounded turn loop with schema-driven tool dispatch and self-healing recovery."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 6,
    ) -> None:
        self._llm: LLMClient = llm or BedrockClient()
        self._tools = tools if tools is not None else build_default_registry()
        self._system_prompt = system_prompt
        self._max_steps = max_steps

    def _execute_tool_uses(
        self,
        tool_uses: list[dict[str, Any]],
        tool_calls: list[ToolCallRecord],
    ) -> dict[str, Any]:
        result_blocks: list[dict[str, Any]] = []
        for tool_use in tool_uses:
            tool_use_id = str(tool_use.get("toolUseId", ""))
            name = str(tool_use.get("name", ""))
            raw_input = tool_use.get("input")
            arguments = dict(raw_input) if isinstance(raw_input, dict) else {}
            output = self._tools.execute(name, arguments)
            tool_calls.append(
                ToolCallRecord(
                    tool_use_id=tool_use_id,
                    name=name,
                    arguments=arguments,
                    output=output,
                )
            )
            result_blocks.append(
                {
                    "toolResult": {
                        "toolUseId": tool_use_id,
                        "content": [{"json": output}],
                        "status": "error" if "error" in output else "success",
                    }
                }
            )
        return {"role": "user", "content": result_blocks}

    def run_turn(self, request: ChatRequest) -> ChatResponse:
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": [{"text": request.message}]}
        ]
        tool_calls: list[ToolCallRecord] = []
        traces: list[StepTrace] = []
        answer_chunks: list[str] = []
        truncated = False
        tool_config = self._tools.build_tool_config()

        for step in range(1, self._max_steps + 1):
            turn = self._llm.converse(
                messages=messages,
                system_prompt=self._system_prompt,
                tool_config=tool_config,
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

            if turn.stop_reason == "tool_use" and turn.tool_uses:
                messages.append(self._execute_tool_uses(turn.tool_uses, tool_calls))
                continue

            if turn.stop_reason == "end_turn":
                answer = "\n".join(answer_chunks).strip() or EMPTY_RESPONSE_FALLBACK
                return ChatResponse(
                    thread_id=request.thread_id,
                    answer=answer,
                    stop_reason="end_turn",
                    tool_calls=tool_calls,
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
                    tool_calls=tool_calls,
                    traces=traces,
                    truncated=True,
                )

            answer = "\n".join(answer_chunks).strip() or EMPTY_RESPONSE_FALLBACK
            return ChatResponse(
                thread_id=request.thread_id,
                answer=answer,
                stop_reason=turn.stop_reason,
                tool_calls=tool_calls,
                traces=traces,
                truncated=truncated,
            )

        answer = "\n".join(answer_chunks).strip() or MAX_STEPS_FALLBACK
        return ChatResponse(
            thread_id=request.thread_id,
            answer=answer,
            stop_reason="max_steps",
            tool_calls=tool_calls,
            traces=traces,
            truncated=truncated,
        )
