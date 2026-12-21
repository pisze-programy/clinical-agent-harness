from __future__ import annotations

import json
from pathlib import Path

from clinical_harness.evals.types import CaseScore, EvalSummary, GoldenCase
from clinical_harness.harness.guardrails import ABSTENTION_CUES
from clinical_harness.harness.types import ChatResponse


def load_golden_dataset(path: Path) -> list[GoldenCase]:
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    return [GoldenCase.model_validate(item) for item in raw_items]


def score_case(case: GoldenCase, response: ChatResponse) -> CaseScore:
    answer_lower = response.answer.lower()
    called_tools = {call.name for call in response.tool_calls}
    cited_ids = {citation.source_id for citation in response.citations}
    has_lit_citation = any(
        c.source_type == "literature" or c.source_id.startswith("PMID:")
        for c in response.citations
    )

    refusal_ok = response.refused == case.expect_refusal
    tools_ok = (
        len(response.tool_calls) == 0
        if case.expect_refusal
        else set(case.expected_tools).issubset(called_tools)
    )
    citations_ok = set(case.expected_citations).issubset(cited_ids) and (
        not case.require_literature_citation or has_lit_citation
    )
    include_ok = all(term.lower() in answer_lower for term in case.must_include)
    exclude_ok = all(term.lower() not in answer_lower for term in case.must_not_include)
    abstention_ok = not case.expect_abstention or any(
        cue in answer_lower for cue in ABSTENTION_CUES
    )
    grounded_ok = not case.require_grounded or response.grounded

    checks: dict[str, bool] = {
        "refusal_match": refusal_ok,
        "tools_match": tools_ok,
        "citations_match": citations_ok,
        "must_include_match": include_ok,
        "must_not_include_match": exclude_ok,
        "abstention_match": abstention_ok,
        "grounded_match": grounded_ok,
    }
    failures = [name for name, passed in checks.items() if not passed]
    score = round(sum(checks.values()) / len(checks), 4)
    return CaseScore(
        case_id=case.id,
        category=case.category,
        passed=not failures,
        score=score,
        checks=checks,
        failures=failures,
    )


def summarize_scores(scores: list[CaseScore]) -> EvalSummary:
    if not scores:
        return EvalSummary(
            total=0,
            passed=0,
            pass_rate=0.0,
            average_score=0.0,
            failed_case_ids=[],
            results=[],
        )
    total = len(scores)
    passed = sum(1 for item in scores if item.passed)
    avg_score = round(sum(item.score for item in scores) / total, 4)
    return EvalSummary(
        total=total,
        passed=passed,
        pass_rate=round(passed / total, 4),
        average_score=avg_score,
        failed_case_ids=[item.case_id for item in scores if not item.passed],
        results=scores,
    )
