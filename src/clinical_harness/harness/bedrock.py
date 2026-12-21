from __future__ import annotations

from typing import Any

import boto3

from clinical_harness.config import Settings, get_settings
from clinical_harness.harness.types import BedrockTurnResult


class BedrockClient:
    """Thin typed wrapper around AWS Bedrock Converse API."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client: Any = boto3.client(
            "bedrock-runtime",
            region_name=self._settings.aws_region,
        )

    def converse(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        tool_config: dict[str, Any] | None = None,
    ) -> BedrockTurnResult:
        kwargs: dict[str, Any] = {
            "modelId": self._settings.bedrock_model_id,
            "system": [{"text": system_prompt}],
            "messages": messages,
            "inferenceConfig": {"temperature": 0.1, "maxTokens": 1024},
        }
        if tool_config is not None:
            kwargs["toolConfig"] = tool_config

        response: dict[str, Any] = self._client.converse(**kwargs)
        assistant_msg: dict[str, Any] = response["output"]["message"]
        content_blocks: list[dict[str, Any]] = assistant_msg.get("content", [])

        text_parts: list[str] = []
        tool_uses: list[dict[str, Any]] = []
        for block in content_blocks:
            if "text" in block:
                text_parts.append(str(block["text"]))
            if "toolUse" in block:
                tool_uses.append(dict(block["toolUse"]))

        return BedrockTurnResult(
            stop_reason=str(response.get("stopReason", "end_turn")),
            text="\n".join(text_parts).strip(),
            assistant_message=assistant_msg,
            tool_uses=tool_uses,
        )
