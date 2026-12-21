from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI

from clinical_harness.harness.runner import AgentHarness
from clinical_harness.harness.types import ChatRequest, ChatResponse

app = FastAPI(title="Clinical Agent Harness", version="0.1.0")


@lru_cache(maxsize=1)
def get_harness() -> AgentHarness:
    return AgentHarness()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    return get_harness().run_turn(request)
