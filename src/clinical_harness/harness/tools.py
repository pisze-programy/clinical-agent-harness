from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError, model_validator

from clinical_harness.config import get_settings
from clinical_harness.db.connection import get_connection
from clinical_harness.domain.models import RankedArticle
from clinical_harness.domain.repository import (
    fetch_patient_by_id,
    fetch_prescriptions,
    search_patients_by_name,
)
from clinical_harness.rag.retriever import MedicalLiteratureRetriever


class Retriever(Protocol):
    def search(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[RankedArticle]: ...


class PatientLookupInput(BaseModel):
    patient_id: str | None = Field(default=None, description="Patient ID such as pat-101.")
    full_name: str | None = Field(default=None, description="Partial or full patient name.")

    @model_validator(mode="after")
    def require_identifier(self) -> PatientLookupInput:
        if not self.patient_id and not self.full_name:
            raise ValueError("Provide at least one of patient_id or full_name.")
        return self


class PrescriptionLookupInput(BaseModel):
    patient_id: str = Field(min_length=1, description="Patient ID such as pat-101.")
    active_only: bool = Field(default=True, description="Return only active prescriptions.")


class LiteratureSearchInput(BaseModel):
    query: str = Field(min_length=3, description="Clinical literature search query.")
    top_k: int = Field(default=3, ge=1, le=10, description="Maximum articles to return.")
    min_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum cosine similarity score.",
    )


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[BaseModel], dict[str, Any]]


def _handle_patient_lookup(args: BaseModel) -> dict[str, Any]:
    parsed = PatientLookupInput.model_validate(args)
    with get_connection() as conn:
        if parsed.patient_id:
            patient = fetch_patient_by_id(conn, parsed.patient_id)
            return {"patients": [patient.model_dump()] if patient else []}
        matches = search_patients_by_name(conn, parsed.full_name or "")
        return {"patients": [item.model_dump() for item in matches]}


def _handle_prescription_lookup(args: BaseModel) -> dict[str, Any]:
    parsed = PrescriptionLookupInput.model_validate(args)
    with get_connection() as conn:
        items = fetch_prescriptions(conn, parsed.patient_id, active_only=parsed.active_only)
    return {"prescriptions": [item.model_dump() for item in items]}


def make_literature_handler(
    retriever: Retriever | None = None,
) -> Callable[[BaseModel], dict[str, Any]]:
    def _handle_literature_search(args: BaseModel) -> dict[str, Any]:
        parsed = LiteratureSearchInput.model_validate(args)
        threshold = (
            parsed.min_score
            if parsed.min_score is not None
            else get_settings().rag_min_score
        )
        active_retriever = retriever or MedicalLiteratureRetriever()
        results = active_retriever.search(
            query=parsed.query,
            top_k=parsed.top_k,
            min_score=threshold,
        )
        filtered = [art for art in results if art.score >= threshold]
        if not filtered:
            return {
                "articles": [],
                "evidence_status": "insufficient",
                "message": "No medical literature met the minimum relevance threshold.",
            }
        return {
            "articles": [art.model_dump() for art in filtered],
            "evidence_status": "sufficient",
        }

    return _handle_literature_search


class ToolRegistry:
    """Register typed tools, export Bedrock toolSpec schemas, and self-heal bad calls."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        self._tools[tool.name] = tool

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def build_tool_config(self) -> dict[str, Any] | None:
        if not self._tools:
            return None
        specs = [
            {
                "toolSpec": {
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": {"json": tool.input_model.model_json_schema()},
                }
            }
            for tool in self._tools.values()
        ]
        return {"tools": specs}

    def execute(self, name: str, raw_input: dict[str, Any]) -> dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            return {
                "error": f"Unknown tool: {name}",
                "hint": f"Use one of: {', '.join(self.list_names())}",
            }
        try:
            validated = tool.input_model.model_validate(raw_input)
        except ValidationError as exc:
            return {
                "error": f"Invalid arguments for {name}: {exc.errors()}",
                "hint": "Check required fields and types in the tool schema and retry.",
            }
        try:
            return tool.handler(validated)
        except Exception as exc:
            return {
                "error": f"Tool {name} execution failed: {exc}",
                "hint": "Verify arguments or inform the clinician that the data source failed.",
            }


def build_default_registry(retriever: Retriever | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        RegisteredTool(
            name="get_patient_record",
            description="Look up a patient record by patient_id or full_name.",
            input_model=PatientLookupInput,
            handler=_handle_patient_lookup,
        )
    )
    registry.register(
        RegisteredTool(
            name="get_patient_prescriptions",
            description="List prescriptions for a given patient_id.",
            input_model=PrescriptionLookupInput,
            handler=_handle_prescription_lookup,
        )
    )
    registry.register(
        RegisteredTool(
            name="search_medical_literature",
            description="Search vector-indexed medical abstracts for clinical evidence.",
            input_model=LiteratureSearchInput,
            handler=make_literature_handler(retriever=retriever),
        )
    )
    return registry
