from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from clinical_harness.domain.models import Citation


class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    message: str = Field(min_length=1)


class ToolCallRecord(BaseModel):
    tool_use_id: str
    name: str
    arguments: dict[str, Any]
    output: dict[str, Any] = Field(default_factory=dict)


class BedrockTurnResult(BaseModel):
    stop_reason: str
    text: str = ""
    assistant_message: dict[str, Any] = Field(default_factory=dict)
    tool_uses: list[dict[str, Any]] = Field(default_factory=list)


class StepTrace(BaseModel):
    step: int
    stop_reason: str
    tool_names: list[str] = Field(default_factory=list)
    text_length: int = 0


class ChatResponse(BaseModel):
    thread_id: str
    answer: str
    stop_reason: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    traces: list[StepTrace] = Field(default_factory=list)
    refused: bool = False
    grounded: bool = True
    truncated: bool = False
