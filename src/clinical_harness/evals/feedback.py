from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from clinical_harness.evals.types import EvalSummary
from clinical_harness.harness.prompts import get_addressed_gaps


class FeedbackNote(BaseModel):
    id: str
    reviewer: str
    case_id: str
    prompt_version: str
    actual_output: str
    expected_behavior: str
    prompt_gap: str
    severity: str = "medium"
    addressed_in_version: str | None = None


class PromptComparisonReport(BaseModel):
    baseline_version: str
    candidate_version: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    improved_cases: list[str] = Field(default_factory=list)
    regressed_cases: list[str] = Field(default_factory=list)
    addressed_gaps: list[str] = Field(default_factory=list)
    unaddressed_gaps: list[str] = Field(default_factory=list)
    promote_candidate: bool


def load_feedback_sessions(path: Path) -> list[FeedbackNote]:
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    return [FeedbackNote.model_validate(item) for item in raw_items]


def summarize_gaps(
    notes: list[FeedbackNote],
    candidate_version: str,
) -> tuple[list[str], list[str]]:
    supported_gaps = set(get_addressed_gaps(candidate_version))
    addressed: list[str] = []
    unaddressed: list[str] = []
    seen: set[str] = set()
    for note in notes:
        if note.prompt_gap in seen:
            continue
        seen.add(note.prompt_gap)
        if note.prompt_gap in supported_gaps or note.addressed_in_version == candidate_version:
            addressed.append(note.prompt_gap)
        else:
            unaddressed.append(note.prompt_gap)
    return addressed, unaddressed


def compare_prompt_runs(
    baseline_version: str,
    baseline_summary: EvalSummary,
    candidate_version: str,
    candidate_summary: EvalSummary,
    feedback_notes: list[FeedbackNote],
) -> PromptComparisonReport:
    baseline_map = {item.case_id: item.passed for item in baseline_summary.results}
    candidate_map = {item.case_id: item.passed for item in candidate_summary.results}

    improved_cases: list[str] = []
    regressed_cases: list[str] = []
    for case_id, base_passed in baseline_map.items():
        cand_passed = candidate_map.get(case_id)
        if cand_passed is None:
            continue
        if not base_passed and cand_passed:
            improved_cases.append(case_id)
        elif base_passed and not cand_passed:
            regressed_cases.append(case_id)

    pass_rate_delta = round(candidate_summary.pass_rate - baseline_summary.pass_rate, 4)
    addressed_gaps, unaddressed_gaps = summarize_gaps(feedback_notes, candidate_version)
    promote_candidate = (
        len(regressed_cases) == 0
        and pass_rate_delta >= 0.0
        and len(unaddressed_gaps) == 0
    )

    return PromptComparisonReport(
        baseline_version=baseline_version,
        candidate_version=candidate_version,
        baseline_pass_rate=baseline_summary.pass_rate,
        candidate_pass_rate=candidate_summary.pass_rate,
        pass_rate_delta=pass_rate_delta,
        improved_cases=sorted(improved_cases),
        regressed_cases=sorted(regressed_cases),
        addressed_gaps=addressed_gaps,
        unaddressed_gaps=unaddressed_gaps,
        promote_candidate=promote_candidate,
    )
