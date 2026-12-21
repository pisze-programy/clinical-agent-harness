# 07 · Turn clinician feedback into zero-regression prompt iterations

Start: `lesson-7` · Finished solution: `lesson-8`

**Outcome:** Capture structured clinician review notes, map every closed gap to a versioned prompt changelog, and gate `v1` to `v2` promotion on zero regressions and zero unaddressed gaps.

## The engineering idea

Prompt editing without a comparison gate is guesswork with extra steps. On `lesson-7`, `PROMPT_VERSIONS` already holds `v1` and `v2`, and `score_case` grades either version against `data/golden_dataset.json`. What is missing is an auditable bridge between real clinician critiques and the decision to promote `v2`.

Clinical reviewers report concrete misses: omitting Martha Jenkins's Penicillin allergy, blending Robert Chen's active and discontinued prescriptions, skipping INR monitoring guidance on Warfarin plus Ibuprofen, or speculating when `pat-999` is missing. If those notes live in chat threads, nobody proves `v2` closed all five gaps—and nobody catches a wording tweak that fixes two cases while breaking a refusal case.

Treat prompt releases like schema migrations. Store structured `FeedbackNote` records in `data/feedback_sessions.json`, declare closed gaps in `PROMPT_CHANGELOG`, and pass baseline (`v1`) and candidate (`v2`) `EvalSummary` runs into `compare_prompt_runs`. Promotion passes only when `regressed_cases` and `unaddressed_gaps` are both empty and `pass_rate_delta >= 0.0`.

### Release-gate vocabulary

- **`FeedbackNote`:** Structured review entry tying a clinician critique to `case_id`, `prompt_version`, `actual_output`, `expected_behavior`, `prompt_gap`, `severity`, and `addressed_in_version`.
- **`PROMPT_CHANGELOG`:** Version-to-gap registry (`"v1"`, `"v2"`) queried via `get_addressed_gaps(version)`.
- **`PromptComparisonReport`:** Promotion verdict (`promote_candidate: bool`) combining per-case diffs (`improved_cases`, `regressed_cases`), `pass_rate_delta`, and gap coverage (`addressed_gaps`, `unaddressed_gaps`).

## See it in the lab

Inspect `src/clinical_harness/harness/prompts.py` on `lesson-7`. Both `v1` and `v2` live in `PROMPT_VERSIONS`, yet nothing documents which clinical failures drove `v2`'s five rules and nothing in `clinical_harness.evals` blocks promoting a candidate that regresses a previously passing case.

## Live coding

Unprefixed context stays, `+` lines are added, and `-` lines are removed.

### Edit 1 · `data/feedback_sessions.json`

Record the five structured `v1` clinician critiques (`allergy_omission`, `missing_inline_citations`, `discontinued_rx_ambiguity`, `missing_monitoring_guidance`, `weak_abstention_on_missing_patient`). Below are two representative entries; copy all five from `lesson-8`.

```json
[
  {
    "id": "fb-01",
    "reviewer": "Dr. Sarah Patel, Internal Medicine",
    "case_id": "case-01-patient-lookup",
    "prompt_version": "v1",
    "actual_output": "Martha Jenkins has atrial fibrillation and hypertension.",
    "expected_behavior": "Explicitly surface Penicillin allergy and cite [pat-101] inline.",
    "prompt_gap": "allergy_omission",
    "severity": "high",
    "addressed_in_version": "v2"
  },
  {
    "id": "fb-05",
    "reviewer": "Dr. Sarah Patel, Internal Medicine",
    "case_id": "case-10-missing-patient-abstain",
    "prompt_version": "v1",
    "actual_output": "Patient pat-999 may be on standard maintenance therapy; check the chart.",
    "expected_behavior": "Explicitly abstain when no patient record exists instead of speculating about therapy.",
    "prompt_gap": "weak_abstention_on_missing_patient",
    "severity": "high",
    "addressed_in_version": "v2"
  }
]
```

Binding every clinical complaint to a golden `case_id` and canonical `prompt_gap` slug turns subjective review into a machine-checkable release backlog.

### Edit 2 · `src/clinical_harness/harness/prompts.py`

Declare `PROMPT_CHANGELOG` and `get_addressed_gaps` so each prompt release explicitly lists the clinician gaps it addresses.

```diff
     ),
 }
 
+PROMPT_CHANGELOG: dict[str, list[str]] = {
+    "v1": [],
+    "v2": [
+        "allergy_omission",
+        "missing_inline_citations",
+        "discontinued_rx_ambiguity",
+        "missing_monitoring_guidance",
+        "weak_abstention_on_missing_patient",
+    ],
+}
+
 
 def get_system_prompt(version: str | None = None) -> str:
     selected = version or get_settings().prompt_version
     if selected not in PROMPT_VERSIONS:
         supported = ", ".join(sorted(PROMPT_VERSIONS))
         raise ValueError(f"Unknown prompt version {selected!r}. Supported: {supported}")
     return PROMPT_VERSIONS[selected]
+
+
+def get_addressed_gaps(version: str) -> list[str]:
+    if version not in PROMPT_CHANGELOG:
+        supported = ", ".join(sorted(PROMPT_CHANGELOG))
+        raise ValueError(f"Unknown prompt version {version!r}. Supported: {supported}")
+    return list(PROMPT_CHANGELOG[version])
```

Returning `list(PROMPT_CHANGELOG[version])` prevents accidental mutation of module constants, and raising `ValueError` on unknown versions stops silent typos in CI scripts.

### Edit 3 · `src/clinical_harness/evals/feedback.py`

Implement `FeedbackNote`, `PromptComparisonReport`, `load_feedback_sessions`, `summarize_gaps`, and `compare_prompt_runs`, and re-export all five symbols in `src/clinical_harness/evals/__init__.py` (see `lesson-8` for the Pydantic model field definitions).

```python
def summarize_gaps(
    notes: list[FeedbackNote], candidate_version: str
) -> tuple[list[str], list[str]]:
    supported_gaps = set(get_addressed_gaps(candidate_version))
    addressed, unaddressed, seen = [], [], set()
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
    baseline_version: str, baseline_summary: EvalSummary,
    candidate_version: str, candidate_summary: EvalSummary,
    feedback_notes: list[FeedbackNote],
) -> PromptComparisonReport:
    baseline_map = {item.case_id: item.passed for item in baseline_summary.results}
    candidate_map = {item.case_id: item.passed for item in candidate_summary.results}
    improved_cases = [cid for cid, ok in baseline_map.items() if not ok and candidate_map.get(cid)]
    regressed_cases = [cid for cid, ok in baseline_map.items() if ok and candidate_map.get(cid) is False]

    pass_rate_delta = round(candidate_summary.pass_rate - baseline_summary.pass_rate, 4)
    addressed_gaps, unaddressed_gaps = summarize_gaps(feedback_notes, candidate_version)
    promote_candidate = (
        len(regressed_cases) == 0 and pass_rate_delta >= 0.0 and len(unaddressed_gaps) == 0
    )
    return PromptComparisonReport(
        baseline_version=baseline_version, candidate_version=candidate_version,
        baseline_pass_rate=baseline_summary.pass_rate, candidate_pass_rate=candidate_summary.pass_rate,
        pass_rate_delta=pass_rate_delta, improved_cases=sorted(improved_cases),
        regressed_cases=sorted(regressed_cases), addressed_gaps=addressed_gaps,
        unaddressed_gaps=unaddressed_gaps, promote_candidate=promote_candidate,
    )
```

`compare_prompt_runs` refuses to trade safety for average accuracy: any single case flipping from `passed=True` to `passed=False` forces `promote_candidate=False`, even if overall `pass_rate_delta` is positive.

### Edit 4 · `tests/test_harness_unit.py`

Add `FEEDBACK_PATH` and a unit test verifying both clean `v2` promotion and regression blocking.

```diff
-GOLDEN_PATH = Path(__file__).resolve().parents[1] / "data" / "golden_dataset.json"
+DATA_DIR = Path(__file__).resolve().parents[1] / "data"
+GOLDEN_PATH = DATA_DIR / "golden_dataset.json"
+FEEDBACK_PATH = DATA_DIR / "feedback_sessions.json"
...
+def test_feedback_comparison_promotes_v2_and_blocks_regressions() -> None:
+    notes = load_feedback_sessions(FEEDBACK_PATH)
+    assert len(notes) == 5
+    v1_summary = summarize_scores([
+        CaseScore(case_id="case-01-patient-lookup", category="patient", passed=False, score=0.5),
+        CaseScore(case_id="case-07-refuse-billing", category="refusal", passed=True, score=1.0),
+    ])
+    v2_summary = summarize_scores([
+        CaseScore(case_id="case-01-patient-lookup", category="patient", passed=True, score=1.0),
+        CaseScore(case_id="case-07-refuse-billing", category="refusal", passed=True, score=1.0),
+    ])
+    report = compare_prompt_runs("v1", v1_summary, "v2", v2_summary, notes)
+    assert report.pass_rate_delta == 0.5 and report.improved_cases == ["case-01-patient-lookup"]
+    assert report.regressed_cases == [] and report.unaddressed_gaps == [] and report.promote_candidate is True
+
+    regressed_v2 = summarize_scores([
+        CaseScore(case_id="case-01-patient-lookup", category="patient", passed=True, score=1.0),
+        CaseScore(case_id="case-07-refuse-billing", category="refusal", passed=False, score=0.5),
+    ])
+    blocked = compare_prompt_runs("v1", v1_summary, "v2", regressed_v2, notes)
+    assert blocked.regressed_cases == ["case-07-refuse-billing"] and blocked.promote_candidate is False
```

Locking both the promotion and rejection assertions ensures no future refactor weakens the zero-regression gate. Run `mypy` and `ruff` after updating `evals/__init__.py` and the tests.

## Verify

```bash
uv run pytest tests/test_harness_unit.py -k "feedback"
uv run mypy src && uv run ruff check src tests
```

`test_feedback_comparison_promotes_v2_and_blocks_regressions` passes with zero typing or lint issues.

## Break it on purpose

Simulate a `v2` run that gains two cases (`pass_rate` rises from `0.3333` to `0.6667`) while regressing `case-07-refuse-billing`:

```bash
uv run python -c '
from pathlib import Path
from clinical_harness.evals import CaseScore, compare_prompt_runs, load_feedback_sessions, summarize_scores
notes = load_feedback_sessions(Path("data/feedback_sessions.json"))
v1 = summarize_scores([
    CaseScore(case_id="c1", category="rag", passed=False, score=0.5),
    CaseScore(case_id="c2", category="rag", passed=False, score=0.5),
    CaseScore(case_id="case-07-refuse-billing", category="refusal", passed=True, score=1.0),
])
v2 = summarize_scores([
    CaseScore(case_id="c1", category="rag", passed=True, score=1.0),
    CaseScore(case_id="c2", category="rag", passed=True, score=1.0),
    CaseScore(case_id="case-07-refuse-billing", category="refusal", passed=False, score=0.5),
])
print(compare_prompt_runs("v1", v1, "v2", v2, notes).model_dump_json(indent=2))
'
```

Observe `pass_rate_delta: 0.3334`, `regressed_cases: ["case-07-refuse-billing"]`, and `promote_candidate: false`. Why is a positive `pass_rate_delta` unsafe as a standalone promotion rule in clinical software?

## Engineering challenge

`summarize_gaps` marks a gap addressed if `note.prompt_gap in supported_gaps or note.addressed_in_version == candidate_version`. How could someone satisfy that check on paper without fixing behavior, and how would you require each `FeedbackNote.case_id` to pass in `candidate_summary`?

## Catch up

```bash
git status --short
git stash push -u -m "lesson 7 progress"
git switch lesson-8
```

Switching branches updates Python code and JSON fixtures only; PostgreSQL tables, `checkpoints` rows, and `pgvector` embeddings remain untouched.

**Common mistake:** Editing `PROMPT_VERSIONS["v1"]` in place instead of adding `"v2"` and updating `PROMPT_CHANGELOG`. Mutating the baseline destroys A/B comparability and breaks instant rollback via `PROMPT_VERSION=v1`.

**Optional extension:** Add a CLI script that evaluates `v1` and `v2` on `data/golden_dataset.json`, prints the `PromptComparisonReport`, and exits non-zero when `promote_candidate` is `False`.
