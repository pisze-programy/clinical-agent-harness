from __future__ import annotations

import json
from typing import Any

import boto3

from clinical_harness.config import Settings, get_settings


class BedrockEmbedder:
    """Create 1024-dimension text vectors with AWS Bedrock Titan Embed v2."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: Any = boto3.client(
            "bedrock-runtime",
            region_name=self._settings.aws_region,
        )

    def embed_text(self, text: str) -> list[float]:
        body = json.dumps(
            {
                "inputText": text[:4000],
                "dimensions": 1024,
                "normalize": True,
            }
        )
        response = self._client.invoke_model(
            modelId=self._settings.bedrock_embed_model_id,
            body=body,
            contentType="application/json",
            accept="application/json",
        )
        payload: dict[str, Any] = json.loads(response["body"].read())
        vector = payload["embedding"]
        return [float(value) for value in vector]
