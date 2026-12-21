from __future__ import annotations

import os
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str
    aws_region: str
    bedrock_model_id: str
    bedrock_embed_model_id: str
    aws_bearer_token_bedrock: str | None = None
    prompt_version: str = "v1"
    rag_min_score: float = Field(default=0.35, ge=0.0, le=1.0)
    rag_top_k: int = Field(default=5, ge=1)

    @field_validator("database_url", "aws_region", "bedrock_model_id", "bedrock_embed_model_id")
    @classmethod
    def _require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty")
        return cleaned


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()  # type: ignore[call-arg]
    if settings.aws_bearer_token_bedrock:
        token = settings.aws_bearer_token_bedrock.strip()
        if token:
            os.environ.setdefault("AWS_BEARER_TOKEN_BEDROCK", token)
    return settings
