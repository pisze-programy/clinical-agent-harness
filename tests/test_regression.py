from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from clinical_harness.db.checkpoints import InMemoryCheckpointStore
from clinical_harness.evals.scorer import load_golden_dataset, score_case, summarize_scores
from clinical_harness.harness.runner import AgentHarness
from clinical_harness.harness.types import ChatRequest

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "data" / "golden_dataset.json"


@pytest.mark.bedrock
def test_golden_dataset_regression() -> None:
    cases = load_golden_dataset(GOLDEN_PATH)
    harness = AgentHarness(checkpoints=InMemoryCheckpointStore())
    run_id = uuid.uuid4().hex[:8]

    scores = [
        score_case(
            case,
            harness.run_turn(
                ChatRequest(thread_id=f"reg-{run_id}-{case.id}", message=case.prompt)
            ),
        )
        for case in cases
    ]

    summary = summarize_scores(scores)
    assert summary.pass_rate >= 0.8, (
        f"Golden regression failed: pass_rate={summary.pass_rate}, "
        f"failed_cases={summary.failed_case_ids}"
    )
