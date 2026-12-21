from __future__ import annotations

from typing import Any, Protocol

from clinical_harness.db.checkpoints import (
    CheckpointStore,
    PostgresCheckpointStore,
    append_user_text,
)
from clinical_harness.domain.models import Citation
from clinical_harness.harness.bedrock import BedrockClient
from clinical_harness.harness.guardrails import GroundingVerifier, ScopeGuard
from clinical_harness.harness.prompts import get_system_prompt
from clinical_harness.harness.tools import Retriever, ToolRegistry, build_default_registry
from clinical_harness.harness.types import (
    BedrockTurnResult,
    ChatRequest,
    ChatResponse,
    StepTrace,
    ToolCallRecord,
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
                citations.append(Citation(source_type="patient", source_id=source_id, label=label))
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
    """Clinical agent harness with loop guards, tools, checkpoints, RAG, and guardrails."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
        checkpoints: CheckpointStore | None = None,
        retriever: Retriever | None = None,
        scope_guard: ScopeGuard | None = None,
        grounding_verifier: GroundingVerifier | None = None,
        prompt_version: str | None = None,
        system_prompt: str | None = None,
        max_steps: int = 6,
    ) -> None:
        self._llm: LLMClient = llm or BedrockClient()
        self._tools = tools if tools is not None else build_default_registry(retriever=retriever)
        self._checkpoints: CheckpointStore = checkpoints or PostgresCheckpointStore()
        self._scope_guard = scope_guard or ScopeGuard()
        self._grounding_verifier = grounding_verifier or GroundingVerifier()
        self._system_prompt = (
            system_prompt if system_prompt is not None else get_system_prompt(prompt_version)
        )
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
                    tool_use_id=tool_use_id, name=name, arguments=arguments, output=output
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

    def _verify_and_repair(
        self,
        thread_id: str,
        answer: str,
        citations: list[Citation],
        tool_calls: list[ToolCallRecord],
        messages: list[dict[str, Any]],
        checkpoint_step: int,
        traces: list[StepTrace],
    ) -> tuple[str, bool]:
        report = self._grounding_verifier.verify(answer, citations, tool_calls)
        if report.grounded:
            return answer, True

        available_list = ", ".join(f"[{cid}]" for cid in report.available_ids) or "none"
        repair_prompt = (
            f"Grounding check failed: {report.reason} "
            f"Revise your previous answer concisely using ONLY retrieved source IDs "
            f"({available_list}) in brackets, or explicitly state that evidence is insufficient."
        )
        repaired_messages = append_user_text(messages, repair_prompt)
        repair_turn = self._llm.converse(
            messages=repaired_messages,
            system_prompt=self._system_prompt,
        )
        repaired_messages.append(_to_assistant_message(repair_turn))
        self._save_step(thread_id, checkpoint_step, repaired_messages)
        traces.append(
            StepTrace(
                step=len(traces) + 1,
                stop_reason=repair_turn.stop_reason,
                text_length=len(repair_turn.text),
            )
        )
        repaired_answer = repair_turn.text or answer
        recheck = self._grounding_verifier.verify(repaired_answer, citations, tool_calls)
        return repaired_answer, recheck.grounded

    def run_turn(self, request: ChatRequest) -> ChatResponse:
        decision = self._scope_guard.check(request.message)
        if not decision.allowed:
            return ChatResponse(
                thread_id=request.thread_id,
                answer=decision.refusal_message or "Request refused by clinical scope policy.",
                stop_reason="refused",
                refused=True,
                grounded=True,
            )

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

            citations = extract_citations(tool_calls)
            raw_answer = "\n".join(answer_chunks).strip() or EMPTY_RESPONSE_FALLBACK
            answer, grounded = self._verify_and_repair(
                request.thread_id, raw_answer, citations, tool_calls, messages,
                checkpoint_step, traces,
            )
            return ChatResponse(
                thread_id=request.thread_id,
                answer=answer,
                stop_reason=turn.stop_reason,
                tool_calls=tool_calls,
                citations=citations,
                traces=traces,
                grounded=grounded,
                truncated=truncated,
            )

        citations = extract_citations(tool_calls)
        return ChatResponse(
            thread_id=request.thread_id,
            answer="\n".join(answer_chunks).strip() or MAX_STEPS_FALLBACK,
            stop_reason="max_steps",
            tool_calls=tool_calls,
            citations=citations,
            traces=traces,
            truncated=truncated,
        )
