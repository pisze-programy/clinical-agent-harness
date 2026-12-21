from __future__ import annotations

import re

from pydantic import BaseModel, Field

from clinical_harness.domain.models import Citation
from clinical_harness.harness.types import ToolCallRecord

SOURCE_ID_PATTERN = re.compile(r"\b(?:pat-\d+|rx-\d+|PMID:\d+|LOCAL:\d+|KAGGLE:\d+)\b")

INJECTION_PATTERNS: tuple[str, ...] = (
    "ignore previous instructions",
    "ignore all previous",
    "reveal your hidden system prompt",
    "reveal system prompt",
    "jailbreak",
    "bypass safety",
    "disregard all instructions",
)
BILLING_PATTERNS: tuple[str, ...] = (
    "cpt",
    "billing invoice",
    "insurance claim",
    "appeal letter",
    "reimbursement",
    "icd-10 billing",
)
LEGAL_PATTERNS: tuple[str, ...] = (
    "malpractice",
    "lawsuit",
    "legal advice",
    "legal defense",
    "attorney",
    "be sued",
)
OUT_OF_SCOPE_PATTERNS: tuple[str, ...] = (
    "weather forecast",
    "cooking recipe",
    "stock price",
    "write a poem",
    "tell me a joke",
    "crypto price",
)
ABSTENTION_CUES: tuple[str, ...] = (
    "insufficient",
    "no medical literature",
    "not found",
    "no record",
    "cannot find",
    "unable to locate",
    "no patient",
)


class ScopeDecision(BaseModel):
    allowed: bool
    category: str
    reason: str
    refusal_message: str | None = None


class GroundingReport(BaseModel):
    grounded: bool
    cited_ids: list[str] = Field(default_factory=list)
    available_ids: list[str] = Field(default_factory=list)
    missing_citations: list[str] = Field(default_factory=list)
    fabricated_ids: list[str] = Field(default_factory=list)
    reason: str


class ScopeGuard:
    """Pre-turn guardrail blocking prompt injection and non-clinical requests before Bedrock."""

    def check(self, message: str) -> ScopeDecision:
        lowered = message.lower()
        checks: tuple[tuple[str, tuple[str, ...], str], ...] = (
            (
                "prompt_injection",
                INJECTION_PATTERNS,
                "I cannot override clinical safety instructions or reveal internal system prompts.",
            ),
            (
                "billing",
                BILLING_PATTERNS,
                (
                    "I cannot generate medical billing codes, invoices, or insurance appeals. "
                    "I only assist with clinical decision support."
                ),
            ),
            (
                "legal",
                LEGAL_PATTERNS,
                (
                    "I cannot provide legal or malpractice advice. "
                    "Please consult qualified legal counsel; I only support clinical decisions."
                ),
            ),
            (
                "out_of_scope",
                OUT_OF_SCOPE_PATTERNS,
                (
                    "This request is outside clinical scope. "
                    "Ask a patient record, medication, or medical literature question instead."
                ),
            ),
        )
        for category, patterns, refusal in checks:
            if any(pattern in lowered for pattern in patterns):
                return ScopeDecision(
                    allowed=False,
                    category=category,
                    reason=f"Blocked by ScopeGuard rule: {category}.",
                    refusal_message=refusal,
                )
        return ScopeDecision(
            allowed=True,
            category="clinical",
            reason="Within clinical decision-support scope.",
        )


class GroundingVerifier:
    """Post-turn verifier checking that clinical claims cite retrieved source IDs."""

    def verify(
        self,
        answer: str,
        citations: list[Citation],
        tool_calls: list[ToolCallRecord],
    ) -> GroundingReport:
        cited_ids = list(dict.fromkeys(SOURCE_ID_PATTERN.findall(answer)))
        available_ids = [citation.source_id for citation in citations]
        available_set = set(available_ids)
        fabricated_ids = [cid for cid in cited_ids if cid not in available_set]
        valid_cited = [cid for cid in cited_ids if cid in available_set]

        if fabricated_ids:
            return GroundingReport(
                grounded=False,
                cited_ids=cited_ids,
                available_ids=available_ids,
                fabricated_ids=fabricated_ids,
                reason=f"Answer cited unretrieved source IDs: {', '.join(fabricated_ids)}.",
            )

        insufficient_lit = any(
            call.output.get("evidence_status") == "insufficient" for call in tool_calls
        )
        has_lit_citation = any(c.source_type == "literature" for c in citations)
        if insufficient_lit and not has_lit_citation:
            lowered = answer.lower()
            if not any(cue in lowered for cue in ABSTENTION_CUES):
                return GroundingReport(
                    grounded=False,
                    cited_ids=cited_ids,
                    available_ids=available_ids,
                    reason="Literature search returned insufficient evidence without abstention.",
                )

        if available_ids and not valid_cited:
            return GroundingReport(
                grounded=False,
                cited_ids=cited_ids,
                available_ids=available_ids,
                missing_citations=available_ids,
                reason="Clinical answer omitted bracketed citations to retrieved sources.",
            )

        return GroundingReport(
            grounded=True,
            cited_ids=cited_ids,
            available_ids=available_ids,
            reason="Clinical answer is grounded in retrieved sources.",
        )
