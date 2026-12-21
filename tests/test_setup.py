from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from clinical_harness.api.app import app
from clinical_harness.config import Settings, get_settings
from clinical_harness.domain.models import Patient, Prescription, RankedArticle

_REQUIRED_ENV_KEYS = (
    "DATABASE_URL",
    "AWS_REGION",
    "BEDROCK_MODEL_ID",
    "BEDROCK_EMBED_MODEL_ID",
    "AWS_BEARER_TOKEN_BEDROCK",
)


def test_health_endpoint() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_domain_models_validate() -> None:
    patient = Patient(
        id="pat-101",
        full_name="Martha Jenkins",
        dob="1958-04-12",
        allergies=["Penicillin"],
        conditions=["Hypertension"],
    )
    rx = Prescription(
        id="rx-201",
        patient_id=patient.id,
        drug_name="Warfarin",
        dosage="5 mg",
        frequency="once daily",
        status="active",
    )
    article = RankedArticle(
        source_id="PMID:12345",
        title="Warfarin bleeding risk",
        abstract="Sample abstract.",
        journal="Clinical Medicine",
        pub_year=2024,
        score=0.89,
    )
    assert rx.patient_id == patient.id
    assert article.score > 0.5


def test_settings_fail_fast_when_required_env_vars_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in _REQUIRED_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)  # type: ignore[call-arg]

    missing_fields = {err["loc"][0] for err in exc_info.value.errors()}
    assert {
        "database_url",
        "aws_region",
        "bedrock_model_id",
        "bedrock_embed_model_id",
    }.issubset(missing_fields)

    with pytest.raises(ValidationError):
        Settings(  # type: ignore[call-arg]
            _env_file=None,
            database_url="   ",
            aws_region="eu-west-1",
            bedrock_model_id="example-model",
            bedrock_embed_model_id="example-embed",
        )


def test_get_settings_exports_non_empty_bearer_token_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for key in _REQUIRED_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "DATABASE_URL=postgresql://db.internal:5432/test_db",
                "AWS_REGION=eu-central-1",
                "BEDROCK_MODEL_ID=test-chat-model",
                "BEDROCK_EMBED_MODEL_ID=test-embed-model",
                "AWS_BEARER_TOKEN_BEDROCK=   ",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    get_settings.cache_clear()
    try:
        settings_blank = get_settings()
        assert settings_blank.prompt_version == "v1"
        assert settings_blank.rag_min_score == 0.35
        assert settings_blank.rag_top_k == 5
        assert "AWS_BEARER_TOKEN_BEDROCK" not in os.environ

        env_file.write_text(
            "\n".join(
                [
                    "DATABASE_URL=postgresql://db.internal:5432/test_db",
                    "AWS_REGION=eu-central-1",
                    "BEDROCK_MODEL_ID=test-chat-model",
                    "BEDROCK_EMBED_MODEL_ID=test-embed-model",
                    "AWS_BEARER_TOKEN_BEDROCK=  test-bedrock-token  ",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        get_settings.cache_clear()
        settings_with_token = get_settings()
        assert settings_with_token.aws_region == "eu-central-1"
        assert os.environ.get("AWS_BEARER_TOKEN_BEDROCK") == "test-bedrock-token"
    finally:
        get_settings.cache_clear()
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
