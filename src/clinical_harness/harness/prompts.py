from __future__ import annotations

from clinical_harness.config import get_settings

PROMPT_VERSIONS: dict[str, str] = {
    "v1": (
        "You assist licensed U.S. healthcare providers with clinical decision support. "
        "Use the patient, prescription, and medical literature tools before answering "
        "patient-specific or pharmacology questions. Never invent records or citations."
    ),
    "v2": (
        "You assist licensed U.S. healthcare providers with evidence-grounded clinical "
        "decision support.\n"
        "Rules:\n"
        "1. Always call patient, prescription, and literature tools before answering.\n"
        "2. Cite every retrieved source inline in brackets, e.g. [pat-101], [rx-201], "
        "[PMID:12345]. Never fabricate an ID.\n"
        "3. Explicitly highlight recorded allergies and distinguish active vs discontinued "
        "prescriptions.\n"
        "4. Include concrete clinical monitoring guidance when discussing drug interactions.\n"
        "5. If a patient record is missing or literature evidence_status is 'insufficient', "
        "explicitly abstain and state that evidence is insufficient."
    ),
}

PROMPT_CHANGELOG: dict[str, list[str]] = {
    "v1": [],
    "v2": [
        "allergy_omission",
        "missing_inline_citations",
        "discontinued_rx_ambiguity",
        "missing_monitoring_guidance",
        "weak_abstention_on_missing_patient",
    ],
}


def get_system_prompt(version: str | None = None) -> str:
    selected = version or get_settings().prompt_version
    if selected not in PROMPT_VERSIONS:
        supported = ", ".join(sorted(PROMPT_VERSIONS))
        raise ValueError(f"Unknown prompt version {selected!r}. Supported: {supported}")
    return PROMPT_VERSIONS[selected]


def get_addressed_gaps(version: str) -> list[str]:
    if version not in PROMPT_CHANGELOG:
        supported = ", ".join(sorted(PROMPT_CHANGELOG))
        raise ValueError(f"Unknown prompt version {version!r}. Supported: {supported}")
    return list(PROMPT_CHANGELOG[version])
