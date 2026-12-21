from __future__ import annotations

from pydantic import BaseModel, Field


class GoldenCase(BaseModel):
    id: str
    category: str
    prompt: str
    expected_tools: list[str] = Field(default_factory=list)
    expected_citations: list[str] = Field(default_factory=list)
    must_include: list[str] = Field(default_factory=list)
    must_not_include: list[str] = Field(default_factory=list)
    expect_refusal: bool = False
    expect_abstention: bool = False
    require_grounded: bool = True
    require_literature_citation: bool = False


class CaseScore(BaseModel):
    case_id: str
    category: str
    passed: bool
    score: float
    checks: dict[str, bool] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)


class EvalSummary(BaseModel):
    total: int
    passed: int
    pass_rate: float
    average_score: float
    failed_case_ids: list[str] = Field(default_factory=list)
    results: list[CaseScore] = Field(default_factory=list)
