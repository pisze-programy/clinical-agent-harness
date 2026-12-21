# 02 · Give the agent typed tools that self-heal

Start: `lesson-2` · Finished solution: `lesson-3`

**Outcome:** Register Pydantic-validated patient and prescription tools, export Bedrock `toolSpec` schemas automatically, and convert bad tool calls into `{"error", "hint"}` payloads so the model self-corrects inside the loop.

## The engineering idea

On `lesson-2`, your harness loops cleanly and logs traces, but it has no hands. Ask it what prescriptions Martha Jenkins takes and it either declines or guesses because it cannot query PostgreSQL.

Hand-writing JSON Schema dicts for tools drifts from your Python types, and letting `ValidationError` bubble out of tool handlers crashes an entire turn over one missing field. I want every tool to share one source of truth—a Pydantic `BaseModel`—and I want invalid tool calls to return structured error dicts back to the model as a `toolResult` with `"status": "error"`. Instead of throwing HTTP 500 at a clinician, the harness feeds the exact schema error and a recovery hint into the next step so the model repairs its own call.

### Tool dispatch boundaries

- **Schema contract (`RegisteredTool`):** Pairs name, description, Pydantic `input_model`, and typed handler; `model_json_schema()` builds Bedrock's `toolSpec`.
- **Self-healing execution (`ToolRegistry.execute`):** Catches unknown tools, Pydantic `ValidationError`, and handler exceptions, returning `{"error", "hint"}` instead of raising.
- **Audit trail (`ToolCallRecord`):** Records every `tool_use_id`, tool name, input arguments, and output dict on `ChatResponse.tool_calls`.

## See it in the lab

On `lesson-2`, run `uv run uvicorn clinical_harness.api.app:app --reload` and hit `POST /chat` with `{"thread_id":"t-2","message":"List active prescriptions for Martha Jenkins (pat-101)."}`. Because `converse` sends no `toolConfig`, `tool_calls` is `[]` and the model cannot read PostgreSQL. That is the starter state, not a broken server.

## Live coding

Create `src/clinical_harness/harness/tools.py` in two focused edits, then wire it into `src/clinical_harness/harness/runner.py` in two diff hunks.

Unprefixed context stays, `+` lines are added, and `-` lines are removed.

### Edit 1 · `src/clinical_harness/harness/tools.py`

Create `src/clinical_harness/harness/tools.py` with the standard imports (`BaseModel`, `Field`, `ValidationError`, `model_validator`, `get_connection`, `fetch_patient_by_id`, `fetch_prescriptions`, `search_patients_by_name`), the two typed input schemas, `RegisteredTool`, and the PostgreSQL handlers.

```python
class PatientLookupInput(BaseModel):
    patient_id: str | None = Field(default=None, description="Patient ID such as pat-101.")
    full_name: str | None = Field(default=None, description="Partial or full patient name.")

    @model_validator(mode="after")
    def require_identifier(self) -> PatientLookupInput:
        if not self.patient_id and not self.full_name:
            raise ValueError("Provide at least one of patient_id or full_name.")
        return self


class PrescriptionLookupInput(BaseModel):
    patient_id: str = Field(min_length=1, description="Patient ID such as pat-101.")
    active_only: bool = Field(default=True, description="Return only active prescriptions.")


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[BaseModel], dict[str, Any]]


def _handle_patient_lookup(args: BaseModel) -> dict[str, Any]:
    parsed = PatientLookupInput.model_validate(args)
    with get_connection() as conn:
        if parsed.patient_id:
            patient = fetch_patient_by_id(conn, parsed.patient_id)
            return {"patients": [patient.model_dump()] if patient else []}
        matches = search_patients_by_name(conn, parsed.full_name or "")
        return {"patients": [item.model_dump() for item in matches]}


def _handle_prescription_lookup(args: BaseModel) -> dict[str, Any]:
    parsed = PrescriptionLookupInput.model_validate(args)
    with get_connection() as conn:
        items = fetch_prescriptions(conn, parsed.patient_id, active_only=parsed.active_only)
    return {"prescriptions": [item.model_dump() for item in items]}
```

`PatientLookupInput.require_identifier` enforces "at least one of `patient_id` or `full_name`" inside Pydantic instead of hoping prompt prose stops empty `{}` calls. Both handlers serialize domain models with `model_dump()` so Bedrock can embed them straight into `toolResult` JSON blocks.

### Edit 2 · `src/clinical_harness/harness/tools.py`

Add `ToolRegistry` to export Bedrock `toolSpec` definitions and self-heal invalid calls, followed by `build_default_registry()` registering `get_patient_record` and `get_patient_prescriptions`.

```python
class ToolRegistry:
    """Register typed tools, export Bedrock toolSpec schemas, and self-heal bad calls."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        self._tools[tool.name] = tool

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def build_tool_config(self) -> dict[str, Any] | None:
        if not self._tools:
            return None
        specs = [
            {
                "toolSpec": {
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": {"json": tool.input_model.model_json_schema()},
                }
            }
            for tool in self._tools.values()
        ]
        return {"tools": specs}

    def execute(self, name: str, raw_input: dict[str, Any]) -> dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"Unknown tool: {name}", "hint": f"Use one of: {', '.join(self.list_names())}"}
        try:
            validated = tool.input_model.model_validate(raw_input)
        except ValidationError as exc:
            return {
                "error": f"Invalid arguments for {name}: {exc.errors()}",
                "hint": "Check required fields and types in the tool schema and retry.",
            }
        try:
            return tool.handler(validated)
        except Exception as exc:
            return {
                "error": f"Tool {name} execution failed: {exc}",
                "hint": "Verify arguments or inform the clinician that the data source failed.",
            }
```

Returning `{"error", "hint"}` instead of raising turns a bad tool name or `ValidationError` into corrective context on the next loop iteration. Below `ToolRegistry`, add `build_default_registry()` registering `get_patient_record` (`PatientLookupInput`, `_handle_patient_lookup`) and `get_patient_prescriptions` (`PrescriptionLookupInput`, `_handle_prescription_lookup`) — check `git show lesson-3:src/clinical_harness/harness/tools.py` for the full 18-line factory.

### Edit 3 · `src/clinical_harness/harness/runner.py`

Inject `ToolRegistry` into `AgentHarness`, update `DEFAULT_SYSTEM_PROMPT`, and add `_execute_tool_uses` to pair every `toolUseId` with a Bedrock `toolResult` block.

```diff
 from clinical_harness.harness.bedrock import BedrockClient
+from clinical_harness.harness.tools import ToolRegistry, build_default_registry
 from clinical_harness.harness.types import (
     BedrockTurnResult, ChatRequest, ChatResponse, StepTrace,
+    ToolCallRecord,
 )
 
 DEFAULT_SYSTEM_PROMPT = (
     "You assist licensed U.S. healthcare providers with clinical decision support. "
-    "Be concise, accurate, and never fabricate patient records or clinical guidelines."
+    "Use the patient and prescription tools before answering patient-specific questions. "
+    "Never fabricate patient records or medications."
 )
...
     def __init__(
         self,
         llm: LLMClient | None = None,
+        tools: ToolRegistry | None = None,
         system_prompt: str = DEFAULT_SYSTEM_PROMPT,
         max_steps: int = 6,
     ) -> None:
         self._llm: LLMClient = llm or BedrockClient()
+        self._tools = tools if tools is not None else build_default_registry()
         self._system_prompt = system_prompt
         self._max_steps = max_steps
 
+    def _execute_tool_uses(
+        self, tool_uses: list[dict[str, Any]], tool_calls: list[ToolCallRecord]
+    ) -> dict[str, Any]:
+        result_blocks: list[dict[str, Any]] = []
+        for tool_use in tool_uses:
+            tool_use_id, name = str(tool_use.get("toolUseId", "")), str(tool_use.get("name", ""))
+            raw_input = tool_use.get("input")
+            arguments = dict(raw_input) if isinstance(raw_input, dict) else {}
+            output = self._tools.execute(name, arguments)
+            tool_calls.append(ToolCallRecord(tool_use_id=tool_use_id, name=name, arguments=arguments, output=output))
+            result_blocks.append({
+                "toolResult": {
+                    "toolUseId": tool_use_id,
+                    "content": [{"json": output}],
+                    "status": "error" if "error" in output else "success",
+                }
+            })
+        return {"role": "user", "content": result_blocks}
```

Bedrock requires every `toolUseId` from the assistant message to receive a matching `toolResult` inside the next `role: "user"` message. Marking `"status": "error"` whenever `"error" in output` tells the model explicitly that its previous call failed and needs correction.

### Edit 4 · `src/clinical_harness/harness/runner.py`

Pass `tool_config` into `converse`, loop on `tool_use`, remove the Lesson 1 `tool_use` early exit, and attach `tool_calls=tool_calls` to every `ChatResponse` return.

```diff
     def run_turn(self, request: ChatRequest) -> ChatResponse:
         messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": request.message}]}]
+        tool_calls: list[ToolCallRecord] = []
         traces: list[StepTrace] = []
         answer_chunks: list[str] = []
         truncated = False
+        tool_config = self._tools.build_tool_config()
 
         for step in range(1, self._max_steps + 1):
             turn = self._llm.converse(
                 messages=messages,
                 system_prompt=self._system_prompt,
+                tool_config=tool_config,
             )
...
+            if turn.stop_reason == "tool_use" and turn.tool_uses:
+                messages.append(self._execute_tool_uses(turn.tool_uses, tool_calls))
+                continue
+
             if turn.stop_reason == "end_turn":
```

Include `tool_calls=tool_calls` on all four `ChatResponse` returns (`end_turn`, `max_tokens`, fallback stop reason, and `max_steps`) so even a budget-exhausted turn exposes every query executed. Save both files and verify below.

## Verify

Run static analysis and query Martha Jenkins's active prescriptions via `POST /chat`:

```bash
uv run ruff check src tests && uv run mypy src && uv run pytest tests/test_setup.py
curl -s -X POST http://127.0.0.1:8000/chat -H 'content-type: application/json' \
  -d '{"thread_id":"t-2","message":"What active prescriptions does Martha Jenkins (pat-101) take?"}'
```

Confirm the response reports Warfarin (`5 mg`, `rx-201`) and Lisinopril (`10 mg`, `rx-202`), `traces` shows `tool_use` followed by `end_turn`, and `tool_calls` records the lookup output. Real LLMs vary their tool order (calling `get_patient_record` first or going straight to `get_patient_prescriptions`), so verify the retrieved data and `tool_calls` audit trail rather than a fixed sequence.

## Break it on purpose

Trigger self-healing directly without Bedrock:

```bash
uv run python -c '
from clinical_harness.harness.tools import build_default_registry
reg = build_default_registry()
print(reg.execute("get_patient_record", {}))
print(reg.execute("drop_table", {"patient_id": "pat-101"}))
'
```

Both return `{"error": ..., "hint": ...}` with zero raised exceptions. If a stubborn model repeats the exact same bad payload every step, what caps execution today, and what extra duplicate-call guard would fail faster?

## Engineering challenge

`ToolRegistry.execute` returns raw `str(exc)` when a handler fails. In a HIPAA-regulated clinical environment, why is surfacing raw database exceptions to an LLM unsafe, and how would you sanitize them while keeping operator logs actionable?

## Catch up

```bash
git status --short
git stash push -u -m "lesson 2 progress"
git switch lesson-3
```

Switching branches changes Python code only; your PostgreSQL tables, checkpoints, and `pgvector` rows remain intact.

**Common mistake:** Writing `tools or build_default_registry()` instead of `tools if tools is not None else build_default_registry()`. An empty `ToolRegistry()` can evaluate falsy if `__len__` is added later, silently injecting live DB tools into an isolated unit test.

**Optional extension:** Query Robert Chen (`pat-104`) with `active_only=False` to confirm discontinued Ibuprofen (`rx-207`) surfaces alongside active Amlodipine (`rx-206`).
