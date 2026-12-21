from __future__ import annotations

from typing import Any, Protocol

from clinical_harness.db.checkpoints import (
    CheckpointStore,
    PostgresCheckpointStore,
    append_user_text,
)
from clinical_harness.domain.models import Citation
from clinical_harness.harness.bedrock import BedrockClient
from clinical_harness.harness.tools import Retriever, ToolRegistry, build_default_registry
from clinical_harness.harness.types import (
    BedrockTurnResult,
    ChatRequest,
    ChatResponse,
    StepTrace,
    ToolCallRecord,
)

DEFAULT_SYSTEM_PROMPT = (
    "You assist licensed U.S. healthcare providers with clinical decision support. "
    "Use patient, prescription, and medical literature tools before answering. "
    "Cite retrieved source IDs such as [pat-101], [rx-201], and [PMID:...]."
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


def extract_citations(tool_calls: list[ToolCallRecord]) -> list[Citation]:
    seen: set[str] = set()
    citations: list[Citation] = []
    for call in tool_calls:
        for patient in call.output.get("patients", []):
            source_id = str(patient.get("id", ""))
            if source_id and source_id not in seen:
                seen.add(source_id)
                label = f"{patient.get('full_name', 'Patient')} ({source_id})"
                citations.append(
                    Citation(source_type="patient", source_id=source_id, label=label)
                )
        for rx in call.output.get("prescriptions", []):
            source_id = str(rx.get("id", ""))
            if source_id and source_id not in seen:
                seen.add(source_id)
                label = f"{rx.get('drug_name', 'Rx')} {rx.get('dosage', '')} ({source_id})".strip()
                citations.append(
                    Citation(source_type="prescription", source_id=source_id, label=label)
                )
        for article in call.output.get("articles", []):
            source_id = str(article.get("source_id", ""))
            if source_id and source_id not in seen:
                seen.add(source_id)
                label = f"{article.get('title', 'Article')} ({source_id})"
                citations.append(
                    Citation(source_type="literature", source_id=source_id, label=label)
                )
    return citations


class AgentHarness:
    """Bounded agentic loop with tool dispatch, checkpoints, and RAG citation extraction."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
        checkpoints: CheckpointStore | None = None,
        retriever: Retriever | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 6,
    ) -> None:
        self._llm: LLMClient = llm or BedrockClient()
        self._tools = tools if tools is not None else build_default_registry(retriever=retriever)
        self._checkpoints: CheckpointStore = checkpoints or PostgresCheckpointStore()
        self._system_prompt = system_prompt
        self._max_steps = max_steps

    def _load_thread_state(self, request: ChatRequest) -> tuple[list[dict[str, Any]], int]:
        latest = self._checkpoints.load_latest(request.thread_id)
        prior_messages = latest.messages if latest else []
        step = latest.step if latest else 0
        return append_user_text(prior_messages, request.message), step

    def _save_step(self, thread_id: str, step: int, messages: list[dict[str, Any]]) -> int:
        next_step = step + 1
        self._checkpoints.save(thread_id, next_step, messages)
        return next_step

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
        messages, checkpoint_step = self._load_thread_state(request)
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
                checkpoint_step = self._save_step(request.thread_id, checkpoint_step, messages)
                continue

            checkpoint_step = self._save_step(request.thread_id, checkpoint_step, messages)
            if turn.stop_reason == "max_tokens":
                truncated = True
                if step < self._max_steps:
                    messages = append_user_text(messages, CONTINUATION_PROMPT)
                    continue

            answer = "\n".join(answer_chunks).strip() or EMPTY_RESPONSE_FALLBACK
            return ChatResponse(
                thread_id=request.thread_id,
                answer=answer,
                stop_reason=turn.stop_reason,
                tool_calls=tool_calls,
                citations=extract_citations(tool_calls),
                traces=traces,
                truncated=truncated,
            )

        answer = "\n".join(answer_chunks).strip() or MAX_STEPS_FALLBACK
        return ChatResponse(
            thread_id=request.thread_id,
            answer=answer,
            stop_reason="max_steps",
            tool_calls=tool_calls,
            citations=extract_citations(tool_calls),
            traces=traces,
            truncated=truncated,
        )
