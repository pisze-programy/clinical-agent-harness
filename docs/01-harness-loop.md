# 01 · Replace the one-shot call with a bounded harness

Start: `lesson-1` · Finished solution: `lesson-2`

**Outcome:** Replace the single-shot Bedrock wrapper with a bounded turn loop that routes every `stopReason`, continues truncated output cleanly, and records per-step `StepTrace` telemetry.

## The engineering idea

A raw LLM call is not an agent harness. On `lesson-1`, `AgentHarness.run_turn` sends one user message to `self._llm.converse` and returns whatever text comes back. That works for a demo prompt and fails in production the first time a response hits `maxTokens`, requests a tool, or returns empty text.

I want the harness, not the model, to enforce the loop budget. Prompt instructions like "be brief" or "never loop forever" are suggestions, not runtime guarantees. A real harness wraps the model in an explicit `for step in range(1, self._max_steps + 1)` state machine that inspects Bedrock's `stop_reason` on every step and decides whether to finish, continue, or stop.

Observability starts here too. Before you add tools, checkpoints, or guardrails, every step emits a `StepTrace` (`step`, `stop_reason`, `tool_names`, `text_length`). When an agent burns four steps or stops early next week, `traces` tells you why in one JSON payload.

### Harness loop boundaries

- **Step budget (`max_steps`):** Hard ceiling on model invocations inside a single `run_turn` call.
- **Stop-reason routing:** Explicit branches for `end_turn`, `max_tokens`, `tool_use`, and unexpected stop reasons.
- **Turn telemetry (`StepTrace`):** Append-only per-step record captured before any branch returns.

## See it in the lab

On `lesson-1`, start the server with `uv run uvicorn clinical_harness.api.app:app --reload` and hit `POST /chat` with `{"thread_id":"t-1","message":"Summarize warfarin INR monitoring in two bullets."}`. You get an answer back, but `traces` is `[]`, `truncated` is always `False`, and any `max_tokens` stop returns half a clinical sentence silently. That is the starter state, not a broken server.

## Live coding

Refactor `src/clinical_harness/harness/runner.py` in three focused edits.

Unprefixed context stays, `+` lines are added, and `-` lines are removed.

### Edit 1 · `src/clinical_harness/harness/runner.py`

Import `StepTrace`, define deterministic fallback constants, add `_to_assistant_message`, and give `AgentHarness` an explicit `max_steps` budget.

```diff
 from clinical_harness.harness.bedrock import BedrockClient
-from clinical_harness.harness.types import BedrockTurnResult, ChatRequest, ChatResponse
+from clinical_harness.harness.types import BedrockTurnResult, ChatRequest, ChatResponse, StepTrace
 
 DEFAULT_SYSTEM_PROMPT = (
     "You assist licensed U.S. healthcare providers with clinical decision support. "
     "Be concise, accurate, and never fabricate patient records or clinical guidelines."
 )
+EMPTY_RESPONSE_FALLBACK = (
+    "No clinical response was generated. Please clarify the patient or clinical question."
+)
+MAX_STEPS_FALLBACK = (
+    "Stopped after reaching the maximum reasoning step limit before a final answer."
+)
+CONTINUATION_PROMPT = "Continue concisely from where you stopped without repeating prior text."
...
+def _to_assistant_message(turn: BedrockTurnResult) -> dict[str, Any]:
+    if turn.assistant_message:
+        return turn.assistant_message
+    content: list[dict[str, Any]] = [{"text": turn.text}] if turn.text else []
+    return {"role": "assistant", "content": content}
+
+
 class AgentHarness:
-    """Naive single-shot chat wrapper (Lesson 1 starting point)."""
+    """Bounded turn loop and stop-reason state machine for clinical chat turns."""
 
     def __init__(
         self,
         llm: LLMClient | None = None,
         system_prompt: str = DEFAULT_SYSTEM_PROMPT,
+        max_steps: int = 6,
     ) -> None:
         self._llm: LLMClient = llm or BedrockClient()
         self._system_prompt = system_prompt
+        self._max_steps = max_steps
```

`_to_assistant_message` preserves `turn.assistant_message` verbatim whenever Bedrock returns it, so structured `toolUse` blocks survive into the next turn in Lesson 2. When a unit-test stub only populates `turn.text`, it still builds a valid Bedrock `assistant` payload. Putting `max_steps: int = 6` in `__init__` keeps the step ceiling configurable in code instead of prompt text.

### Edit 2 · `src/clinical_harness/harness/runner.py`

Replace the single-shot body of `run_turn` with the bounded loop, `StepTrace` recording, chunk accumulation, and the `end_turn` exit.

```diff
     def run_turn(self, request: ChatRequest) -> ChatResponse:
-        messages = [{"role": "user", "content": [{"text": request.message}]}]
-        result = self._llm.converse(messages=messages, system_prompt=self._system_prompt)
+        messages: list[dict[str, Any]] = [
+            {"role": "user", "content": [{"text": request.message}]}
+        ]
+        traces: list[StepTrace] = []
+        answer_chunks: list[str] = []
+        truncated = False
+
+        for step in range(1, self._max_steps + 1):
+            turn = self._llm.converse(messages=messages, system_prompt=self._system_prompt)
+            messages.append(_to_assistant_message(turn))
+            traces.append(
+                StepTrace(
+                    step=step,
+                    stop_reason=turn.stop_reason,
+                    tool_names=[str(u.get("name", "")) for u in turn.tool_uses],
+                    text_length=len(turn.text),
+                )
+            )
+            if turn.text:
+                answer_chunks.append(turn.text)
+
+            if turn.stop_reason == "end_turn":
+                answer = "\n".join(answer_chunks).strip() or EMPTY_RESPONSE_FALLBACK
+                return ChatResponse(
+                    thread_id=request.thread_id,
+                    answer=answer,
+                    stop_reason="end_turn",
+                    traces=traces,
+                    truncated=truncated,
+                )
```

Recording `StepTrace` *before* branching on `stop_reason` guarantees every model call leaves telemetry even when a branch stops early. Joining `answer_chunks` with `EMPTY_RESPONSE_FALLBACK` prevents silent empty replies if a model emits no text blocks.

### Edit 3 · `src/clinical_harness/harness/runner.py`

Handle `max_tokens` continuation, explicit `tool_use` termination (before Lesson 2 registers tools), unknown stop reasons, and the post-loop `max_steps` exit inside `run_turn`.

```diff
+            if turn.stop_reason == "max_tokens":
+                truncated = True
+                if step < self._max_steps:
+                    messages.append({"role": "user", "content": [{"text": CONTINUATION_PROMPT}]})
+                    continue
+                answer = "\n".join(answer_chunks).strip() or MAX_STEPS_FALLBACK
+                return ChatResponse(
+                    thread_id=request.thread_id, answer=answer,
+                    stop_reason="max_tokens", traces=traces, truncated=True,
+                )
+
+            if turn.stop_reason == "tool_use":
+                answer = (
+                    "\n".join(answer_chunks).strip()
+                    or "Model requested tool execution, which is not enabled in Lesson 1."
+                )
+                return ChatResponse(
+                    thread_id=request.thread_id, answer=answer,
+                    stop_reason="tool_use", traces=traces, truncated=truncated,
+                )
+
+            answer = "\n".join(answer_chunks).strip() or EMPTY_RESPONSE_FALLBACK
+            return ChatResponse(
+                thread_id=request.thread_id, answer=answer,
+                stop_reason=turn.stop_reason, traces=traces, truncated=truncated,
+            )
+
+        answer = "\n".join(answer_chunks).strip() or MAX_STEPS_FALLBACK
         return ChatResponse(
-            thread_id=request.thread_id,
-            answer=result.text,
-            stop_reason=result.stop_reason,
+            thread_id=request.thread_id, answer=answer,
+            stop_reason="max_steps", traces=traces, truncated=truncated,
         )
```

Returning truncated clinical text silently on `max_tokens` risks cutting off a contraindication mid-sentence. Instead, the harness sets `truncated = True`, appends `CONTINUATION_PROMPT` as a `user` message, and loops while `step < self._max_steps`. If the budget expires on `max_tokens`, it returns `stop_reason="max_tokens"` and `truncated=True` explicitly so callers see the answer is incomplete.

Save `src/clinical_harness/harness/runner.py` and run the checks below.

## Verify

Run static checks and exercise a two-step `max_tokens` -> `end_turn` continuation deterministically:

```bash
uv run ruff check src tests && uv run mypy src && uv run pytest tests/test_setup.py
uv run python -c '
from clinical_harness.harness.runner import AgentHarness
from clinical_harness.harness.types import BedrockTurnResult, ChatRequest
turns = iter([BedrockTurnResult(stop_reason="max_tokens", text="Part 1."), BedrockTurnResult(stop_reason="end_turn", text="Part 2.")])
llm = type("Stub", (), {"converse": lambda self, **_: next(turns)})()
res = AgentHarness(llm=llm, max_steps=4).run_turn(ChatRequest(thread_id="t-1", message="hi"))
print(res.stop_reason, res.truncated, len(res.traces), repr(res.answer))
'
```

The stub prints `end_turn True 2 'Part 1.\nPart 2.'`, and a live `POST /chat` call now returns a populated `traces` list. Live LLM verbosity and step counts vary across runs, so assert trace shape and stop-reason policy rather than exact text length.

## Break it on purpose

Replace `turns` with an endless `BedrockTurnResult(stop_reason="max_tokens", text="chunk")` stub and run `AgentHarness(llm=llm, max_steps=2)`. Confirm it halts at 2 traces with `stop_reason="max_tokens"` and `truncated=True`. Now ask: if a clinical UI ignores `truncated` and renders `answer` as complete, what failure mode reaches the clinician?

## Engineering challenge

`max_steps` bounds model calls, not wall-clock latency or total token spend. How would you enforce a per-turn token and time budget in `AgentHarness` without breaking the `LLMClient` protocol?

## Catch up

```bash
git status --short
git stash push -u -m "lesson 1 progress"
git switch lesson-2
```

Switching branches changes Python code only; your PostgreSQL tables, checkpoints, and `pgvector` rows remain intact.

**Common mistake:** Returning `turn.text` on `end_turn` instead of joining `answer_chunks`. If step 1 hit `max_tokens` and step 2 finished the reply, returning only `turn.text` silently drops the first half of the clinical answer.

**Optional extension:** Run the stub with `max_steps=1` and verify `len(res.traces) == 1` even when the model asks to continue forever.
