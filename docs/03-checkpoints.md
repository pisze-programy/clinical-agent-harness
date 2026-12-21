# 03 · Persist every step in PostgreSQL checkpoints

Start: `lesson-3` · Finished solution: `lesson-4`

**Outcome:** Persist conversation state by `(thread_id, step)` in PostgreSQL so threads survive restarts, fork from historical steps, and merge out-of-band context notes without breaking Bedrock role alternation.

## The engineering idea

On `lesson-3`, `AgentHarness` has amnesia. Every `POST /chat` starts `messages` from scratch with only the current `request.message`. Ask about Martha Jenkins on turn 1 and follow up with "What allergies does she have?" on turn 2, and the agent has no idea who "she" refers to.

An in-process Python dictionary fails the moment you restart `uvicorn`, run two API workers, or want to replay step 2 of a bad clinical turn. Treat agent state like durable transaction state: snapshot the full Bedrock `messages` array to PostgreSQL keyed by `(thread_id, step)` after every tool cycle and every turn completion.

One protocol rule trips up naive checkpoint stores on AWS Bedrock. Bedrock Converse enforces strict `user` / `assistant` role alternation. When an external call stream injects a context note (`append_context_note`) right before a user follow-up—or when `max_tokens` appends `CONTINUATION_PROMPT`—pushing a second consecutive `user` message causes a Bedrock `ValidationException`. We enforce alternation once in `append_user_text`.

### Checkpoint boundaries

- **Step snapshot (`(thread_id, step)`):** Upserted JSONB copy of `messages` at each persisted step; monotonically increments across turns on one thread.
- **Role-safe user append (`append_user_text`):** Deep-copies `messages` and appends a `{"text": ...}` block into the trailing `user` message if one is already open.
- **Time-travel fork (`fork_from_step`):** Copies `(source_thread_id, step)` into `new_thread_id` for replay or debugging without mutating production history.

## See it in the lab

On `lesson-3`, send two `POST /chat` requests on `thread_id: "t-3"`: first `"Check active prescriptions for Martha Jenkins (pat-101)."` and then `"What allergies does she have?"`. Turn 2 loses track of Martha Jenkins, and `psql "$DATABASE_URL" -c "SELECT count(*) FROM checkpoints;"` returns `0`. That is the starter state, not a broken server.

## Live coding

Create `src/clinical_harness/db/checkpoints.py` in three focused edits and wire checkpointing into `src/clinical_harness/harness/runner.py`.

Unprefixed context stays, `+` lines are added, and `-` lines are removed.

### Edit 1 · `src/clinical_harness/db/checkpoints.py`

Create `src/clinical_harness/db/checkpoints.py` with imports (`copy`, `json`, `Any`, `Protocol`, `BaseModel`, `Field`, `Settings`, `get_settings`, `get_connection`), the `Checkpoint` model, `CheckpointStore` protocol, and `append_user_text`.

```python
class Checkpoint(BaseModel):
    thread_id: str
    step: int
    messages: list[dict[str, Any]] = Field(default_factory=list)


class CheckpointStore(Protocol):
    def load_latest(self, thread_id: str) -> Checkpoint | None: ...
    def save(self, thread_id: str, step: int, messages: list[dict[str, Any]]) -> Checkpoint: ...
    def fork_from_step(self, source_thread_id: str, step: int, new_thread_id: str) -> Checkpoint: ...
    def append_context_note(self, thread_id: str, note: str) -> Checkpoint: ...


def append_user_text(messages: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Append user text while preserving Bedrock's alternating user/assistant role contract."""
    updated = copy.deepcopy(messages)
    if updated and updated[-1].get("role") == "user":
        content = updated[-1].setdefault("content", [])
        if isinstance(content, list):
            content.append({"text": text})
            return updated
    updated.append({"role": "user", "content": [{"text": text}]})
    return updated
```

`append_user_text` merges back-to-back user text into the existing trailing `user` message's `content` list so Bedrock never sees two adjacent `role: "user"` entries. Deep-copying `messages` first ensures callers never mutate earlier snapshots in place.

### Edit 2 · `src/clinical_harness/db/checkpoints.py`

Add `PostgresCheckpointStore` with `load_latest` and `save` backed by the `checkpoints` table.

```python
class PostgresCheckpointStore:
    """Persist, replay, and fork conversation state by (thread_id, step) in PostgreSQL."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def load_latest(self, thread_id: str) -> Checkpoint | None:
        with get_connection(self._settings, register_vec=False) as conn:
            row = conn.execute(
                """
                SELECT thread_id, step, messages_json
                FROM checkpoints WHERE thread_id = %s
                ORDER BY step DESC LIMIT 1
                """,
                (thread_id,),
            ).fetchone()
        if row is None:
            return None
        return Checkpoint(
            thread_id=str(row["thread_id"]),
            step=int(row["step"]),
            messages=list(row["messages_json"]),
        )

    def save(self, thread_id: str, step: int, messages: list[dict[str, Any]]) -> Checkpoint:
        snapshot = copy.deepcopy(messages)
        with get_connection(self._settings, register_vec=False) as conn:
            conn.execute(
                """
                INSERT INTO checkpoints (thread_id, step, messages_json)
                VALUES (%s, %s, %s::jsonb)
                ON CONFLICT (thread_id, step)
                DO UPDATE SET messages_json = EXCLUDED.messages_json
                """,
                (thread_id, step, json.dumps(snapshot)),
            )
        return Checkpoint(thread_id=thread_id, step=step, messages=snapshot)
```

Passing `register_vec=False` skips `pgvector` type registration on pure JSONB checkpoint traffic. Using `ON CONFLICT (thread_id, step) DO UPDATE` makes step saves idempotent when replaying or overwriting a checkpoint.

### Edit 3 · `src/clinical_harness/db/checkpoints.py`

Add `fork_from_step` and `append_context_note` to `PostgresCheckpointStore` (and keep the matching `InMemoryCheckpointStore` in the same file for offline unit tests—see `git show lesson-4:src/clinical_harness/db/checkpoints.py`).

```python
    def fork_from_step(
        self, source_thread_id: str, step: int, new_thread_id: str
    ) -> Checkpoint:
        with get_connection(self._settings, register_vec=False) as conn:
            row = conn.execute(
                "SELECT messages_json FROM checkpoints WHERE thread_id = %s AND step = %s",
                (source_thread_id, step),
            ).fetchone()
        if row is None:
            raise ValueError(f"Checkpoint not found for thread={source_thread_id!r}, step={step}")
        return self.save(new_thread_id, step, list(row["messages_json"]))

    def append_context_note(self, thread_id: str, note: str) -> Checkpoint:
        latest = self.load_latest(thread_id)
        prior_messages = latest.messages if latest else []
        next_step = (latest.step + 1) if latest else 1
        updated = append_user_text(prior_messages, f"[LIVE CALL CONTEXT] {note}")
        return self.save(thread_id, next_step, updated)
```

`append_context_note` prefixes live call updates with `[LIVE CALL CONTEXT]` and routes them through `append_user_text`, so back-to-back notes merge cleanly into one `user` turn instead of breaking Bedrock alternation. `InMemoryCheckpointStore` implements the exact same four methods over a `dict[(thread_id, step), messages]` so future tests and evals run offline.

### Edit 4 · `src/clinical_harness/harness/runner.py`

Wire `CheckpointStore` into `AgentHarness`, load thread history at the start of `run_turn`, and save after every tool step and assistant reply.

```diff
+from clinical_harness.db.checkpoints import (
+    CheckpointStore, PostgresCheckpointStore, append_user_text,
+)
...
     def __init__(
         self,
         llm: LLMClient | None = None,
         tools: ToolRegistry | None = None,
+        checkpoints: CheckpointStore | None = None,
         system_prompt: str = DEFAULT_SYSTEM_PROMPT,
         max_steps: int = 6,
     ) -> None:
         self._llm: LLMClient = llm or BedrockClient()
         self._tools = tools if tools is not None else build_default_registry()
+        self._checkpoints: CheckpointStore = checkpoints or PostgresCheckpointStore()
         self._system_prompt = system_prompt
         self._max_steps = max_steps
 
+    def _load_thread_state(self, request: ChatRequest) -> tuple[list[dict[str, Any]], int]:
+        latest = self._checkpoints.load_latest(request.thread_id)
+        prior_messages = latest.messages if latest else []
+        step = latest.step if latest else 0
+        return append_user_text(prior_messages, request.message), step
+
+    def _save_step(self, thread_id: str, step: int, messages: list[dict[str, Any]]) -> int:
+        next_step = step + 1
+        self._checkpoints.save(thread_id, next_step, messages)
+        return next_step
...
     def run_turn(self, request: ChatRequest) -> ChatResponse:
-        messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": request.message}]}]
+        messages, checkpoint_step = self._load_thread_state(request)
...
             if turn.stop_reason == "tool_use" and turn.tool_uses:
                 messages.append(self._execute_tool_uses(turn.tool_uses, tool_calls))
+                checkpoint_step = self._save_step(request.thread_id, checkpoint_step, messages)
                 continue
 
+            checkpoint_step = self._save_step(request.thread_id, checkpoint_step, messages)
             if turn.stop_reason == "max_tokens":
                 truncated = True
                 if step < self._max_steps:
-                    messages.append({"role": "user", "content": [{"text": CONTINUATION_PROMPT}]})
+                    messages = append_user_text(messages, CONTINUATION_PROMPT)
                     continue
```

Consolidate the `end_turn` and `max_tokens` terminal returns into the single `ChatResponse` return at the bottom of the loop (`stop_reason=turn.stop_reason`, `truncated=truncated`). Saving right after `_execute_tool_uses` ensures a crash mid-turn never loses executed tool results, and `checkpoint_step` keeps incrementing across turns on the same `thread_id`. Save both files and verify below.

## Verify

Run static checks, send a two-turn thread, and inspect PostgreSQL:

```bash
uv run ruff check src tests && uv run mypy src && uv run pytest tests/test_setup.py
curl -s -X POST http://127.0.0.1:8000/chat -H 'content-type: application/json' \
  -d '{"thread_id":"t-ckpt-1","message":"List active prescriptions for Martha Jenkins (pat-101)."}'
curl -s -X POST http://127.0.0.1:8000/chat -H 'content-type: application/json' \
  -d '{"thread_id":"t-ckpt-1","message":"What allergies does she have?"}'
psql "$DATABASE_URL" -c "SELECT thread_id, step, jsonb_array_length(messages_json) FROM checkpoints WHERE thread_id = 't-ckpt-1' ORDER BY step;"
```

Turn 2 resolves "she" to Martha Jenkins and reports her Penicillin allergy—even if you restart `uvicorn` between turns—and PostgreSQL shows incrementing `step` rows. Live LLMs may either reuse checkpointed patient data or call `get_patient_record` again, so verify the clinical answer and persisted `step` count rather than a fixed tool sequence.

## Break it on purpose

Inject two back-to-back live context notes on a fresh thread and inspect the stored roles:

```bash
uv run python -c '
from clinical_harness.db.checkpoints import PostgresCheckpointStore
s = PostgresCheckpointStore()
s.append_context_note("t-role-test", "Patient mentions knee pain.")
ckpt = s.append_context_note("t-role-test", "Considering OTC ibuprofen.")
print([(m["role"], len(m["content"])) for m in ckpt.messages])
'
```

You see `[('user', 2)]`—one `user` message with two text blocks. If you replaced `append_user_text` with `messages.append({"role": "user", ...})`, what error would Bedrock Converse return on the next turn?

## Engineering challenge

Storing the full `messages_json` array per step makes replay trivial, but grows quadratically ($O(N^2)$) on long threads with large RAG abstracts. How would you redesign checkpoint storage to bound database growth without losing deterministic `fork_from_step` replay?

## Catch up

```bash
git status --short
git stash push -u -m "lesson 3 progress"
git switch lesson-4
```

Switching branches changes Python code only; your PostgreSQL tables, checkpoints, and `pgvector` rows remain intact.

**Common mistake:** Saving checkpoints only once at the end of `run_turn` instead of after each tool step. If step 2 runs a tool and step 3 times out at Bedrock, a turn-end-only checkpoint loses the tool output and forces duplicate execution on retry.

**Optional extension:** Fork `"t-ckpt-1"` at step 1 into `"t-ckpt-fork"` with `PostgresCheckpointStore().fork_from_step("t-ckpt-1", 1, "t-ckpt-fork")` and ask a different follow-up question on the fork.
