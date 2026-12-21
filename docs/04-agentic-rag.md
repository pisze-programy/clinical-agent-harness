# 04 · Connect agentic RAG with strict relevance cutoffs

Start: `lesson-4` · Finished solution: `lesson-5`

**Outcome:** Expose the pre-built `pgvector` retriever as a typed `search_medical_literature` tool that returns explicit `evidence_status: "insufficient"` below `min_score` and extracts deduplicated `Citation` records from tool calls.

## The engineering idea

Static RAG runs vector search before the LLM ever sees the question. That wastes embeddings on simple chart lookups ("What is pat-101's date of birth?") and fails multi-hop questions where you only know *what* to search after reading the patient's chart ("Is ibuprofen safe for Martha Jenkins?" requires discovering she takes Warfarin first).

Agentic RAG turns retrieval into a normal typed tool in `ToolRegistry`. The model inspects the patient record and active prescriptions first, discovers Warfarin (`rx-201`), crafts a focused query (`"warfarin NSAID bleeding"`), and invokes `search_medical_literature`.

The hardest failure mode in vector search is quiet mediocrity: `ORDER BY distance LIMIT 3` always returns three rows, even when none of them match the query. Feeding weak abstracts into an LLM invites hallucinated confidence. Instead, our tool enforces a strict `min_score` cutoff and returns `{"articles": [], "evidence_status": "insufficient"}` when nothing qualifies—giving the model an explicit abstention signal instead of noisy filler.

### Agentic RAG boundaries

- **Retriever protocol (`Retriever`):** Narrow `search(query, top_k, min_score)` contract so production uses `MedicalLiteratureRetriever` while tests inject deterministic stubs.
- **Explicit abstention (`evidence_status`):** Tool output labels results `"sufficient"` or `"insufficient"` so the model never mistakes weak neighbors for proof.
- **Deterministic provenance (`extract_citations`):** Builds deduplicated `Citation` objects straight from `tool_calls`, never by parsing free-form prose.

## See it in the lab

On `lesson-4`, hit `POST /chat` with `{"thread_id":"t-4","message":"Martha Jenkins (pat-101) has knee pain. Is ibuprofen safe with her active prescriptions? Cite medical literature."}`. The agent checks her chart and spots Warfarin, but `search_medical_literature` is not registered yet—so it answers from parametric memory with `"citations": []` and zero retrieved abstracts. That is the starter state, not a broken server.

## Live coding

Add the literature tool to `src/clinical_harness/harness/tools.py` in two edits, then wire citation extraction and retriever injection into `src/clinical_harness/harness/runner.py` in two edits.

Unprefixed context stays, `+` lines are added, and `-` lines are removed.

### Edit 1 · `src/clinical_harness/harness/tools.py`

Import `Protocol`, `get_settings`, `RankedArticle`, and `MedicalLiteratureRetriever`, then define the `Retriever` protocol and `LiteratureSearchInput`.

```diff
+class Retriever(Protocol):
+    def search(
+        self,
+        query: str,
+        top_k: int | None = None,
+        min_score: float | None = None,
+    ) -> list[RankedArticle]: ...
...
 class PrescriptionLookupInput(BaseModel):
     patient_id: str = Field(min_length=1, description="Patient ID such as pat-101.")
     active_only: bool = Field(default=True, description="Return only active prescriptions.")
 
 
+class LiteratureSearchInput(BaseModel):
+    query: str = Field(min_length=3, description="Clinical literature search query.")
+    top_k: int = Field(default=3, ge=1, le=10, description="Maximum articles to return.")
+    min_score: float | None = Field(
+        default=None, ge=0.0, le=1.0,
+        description="Optional minimum cosine similarity score.",
+    )
```

Bounding `top_k` (`1..10`) and `query` (`min_length=3`) inside Pydantic stops a model from stuffing 50 abstracts into the context window or firing blank queries. Depending on the `Retriever` protocol decouples tool dispatch from Bedrock Titan and PostgreSQL during unit tests.

### Edit 2 · `src/clinical_harness/harness/tools.py`

Add `make_literature_handler` with strict `min_score` filtering and register `search_medical_literature` in `build_default_registry`.

```diff
+def make_literature_handler(
+    retriever: Retriever | None = None,
+) -> Callable[[BaseModel], dict[str, Any]]:
+    def _handle_literature_search(args: BaseModel) -> dict[str, Any]:
+        parsed = LiteratureSearchInput.model_validate(args)
+        threshold = parsed.min_score if parsed.min_score is not None else get_settings().rag_min_score
+        active_retriever = retriever or MedicalLiteratureRetriever()
+        results = active_retriever.search(query=parsed.query, top_k=parsed.top_k, min_score=threshold)
+        filtered = [art for art in results if art.score >= threshold]
+        if not filtered:
+            return {
+                "articles": [],
+                "evidence_status": "insufficient",
+                "message": "No medical literature met the minimum relevance threshold.",
+            }
+        return {"articles": [art.model_dump() for art in filtered], "evidence_status": "sufficient"}
+
+    return _handle_literature_search
...
-def build_default_registry() -> ToolRegistry:
+def build_default_registry(retriever: Retriever | None = None) -> ToolRegistry:
...
+    registry.register(
+        RegisteredTool(
+            name="search_medical_literature",
+            description="Search vector-indexed medical abstracts for clinical evidence.",
+            input_model=LiteratureSearchInput,
+            handler=make_literature_handler(retriever=retriever),
+        )
+    )
     return registry
```

Filtering `[art for art in results if art.score >= threshold]` inside the handler protects you even if a custom or stub retriever ignores `min_score`. Returning `evidence_status: "insufficient"` tells the model explicitly that no strong evidence matched rather than returning weak low-score hits.

### Edit 3 · `src/clinical_harness/harness/runner.py`

Import `Citation` and `Retriever`, update `DEFAULT_SYSTEM_PROMPT` to require bracketed source IDs, and add `extract_citations`.

```diff
 DEFAULT_SYSTEM_PROMPT = (
     "You assist licensed U.S. healthcare providers with clinical decision support. "
-    "Use the patient and prescription tools before answering patient-specific questions. "
-    "Never fabricate patient records or medications."
+    "Use patient, prescription, and medical literature tools before answering. "
+    "Cite retrieved source IDs such as [pat-101], [rx-201], and [PMID:...]."
 )
...
+def extract_citations(tool_calls: list[ToolCallRecord]) -> list[Citation]:
+    seen: set[str] = set()
+    citations: list[Citation] = []
+    for call in tool_calls:
+        for patient in call.output.get("patients", []):
+            source_id = str(patient.get("id", ""))
+            if source_id and source_id not in seen:
+                seen.add(source_id)
+                citations.append(Citation(source_type="patient", source_id=source_id, label=f"{patient.get('full_name', 'Patient')} ({source_id})"))
+        for rx in call.output.get("prescriptions", []):
+            source_id = str(rx.get("id", ""))
+            if source_id and source_id not in seen:
+                seen.add(source_id)
+                citations.append(Citation(source_type="prescription", source_id=source_id, label=f"{rx.get('drug_name', 'Rx')} {rx.get('dosage', '')} ({source_id})".strip()))
+        for article in call.output.get("articles", []):
+            source_id = str(article.get("source_id", ""))
+            if source_id and source_id not in seen:
+                seen.add(source_id)
+                citations.append(Citation(source_type="literature", source_id=source_id, label=f"{article.get('title', 'Article')} ({source_id})"))
+    return citations
```

`extract_citations` builds ground-truth provenance from `tool_calls` and deduplicates by `source_id`. In Lesson 5, `GroundingVerifier` compares bracketed IDs in the model's answer against this exact list to catch fabricated citations.

### Edit 4 · `src/clinical_harness/harness/runner.py`

Accept an optional `retriever` in `AgentHarness.__init__` and attach `citations=extract_citations(tool_calls)` to both `ChatResponse` returns in `run_turn`.

```diff
     def __init__(
         self,
         llm: LLMClient | None = None,
         tools: ToolRegistry | None = None,
         checkpoints: CheckpointStore | None = None,
+        retriever: Retriever | None = None,
         system_prompt: str = DEFAULT_SYSTEM_PROMPT,
         max_steps: int = 6,
     ) -> None:
         self._llm: LLMClient = llm or BedrockClient()
-        self._tools = tools if tools is not None else build_default_registry()
+        self._tools = tools if tools is not None else build_default_registry(retriever=retriever)
         self._checkpoints: CheckpointStore = checkpoints or PostgresCheckpointStore()
...
             return ChatResponse(
                 thread_id=request.thread_id, answer=answer,
                 stop_reason=turn.stop_reason, tool_calls=tool_calls,
+                citations=extract_citations(tool_calls),
                 traces=traces, truncated=truncated,
             )
```

Add `citations=extract_citations(tool_calls)` to the post-loop `max_steps` `ChatResponse` return as well so partial turns keep their source list. Save both files and verify below.

## Verify

Check static hygiene and run the multi-hop warfarin + ibuprofen question on a fresh thread:

```bash
uv run ruff check src tests && uv run mypy src && uv run pytest tests/test_setup.py
curl -s -X POST http://127.0.0.1:8000/chat -H 'content-type: application/json' \
  -d '{"thread_id":"t-rag-1","message":"Martha Jenkins (pat-101) has knee pain. Is ibuprofen safe with her active prescriptions? Cite medical literature."}'
```

Confirm `tool_calls` contains `search_medical_literature` with `"evidence_status": "sufficient"`, and `citations` lists `patient`, `prescription`, and `literature` (`PMID:...` or `KAGGLE:...`) entries. Real LLMs vary their query phrasing and tool call order, so verify that retrieval ran, citations populated, and the clinical warning reflects Warfarin + NSAID bleeding risk.

## Break it on purpose

Force an impossibly strict relevance threshold directly against the tool:

```bash
uv run python -c '
from clinical_harness.harness.tools import build_default_registry
print(build_default_registry().execute("search_medical_literature", {"query": "warfarin NSAID bleeding", "min_score": 0.99}))
'
```

Observe `{'articles': [], 'evidence_status': 'insufficient', 'message': 'No medical literature met the minimum relevance threshold.'}`. Now ask: if you removed `min_score` so `pgvector` always returned the top 3 nearest neighbors for a rare disease absent from your corpus, how would the LLM's answer degrade?

## Engineering challenge

`LiteratureSearchInput` lets the model pass an optional `min_score`. Could a prompt-injected or overly eager model pass `min_score=0.0` to bypass your relevance cutoff, and how would you enforce a hard server-side floor in `make_literature_handler`?

## Catch up

```bash
git status --short
git stash push -u -m "lesson 4 progress"
git switch lesson-5
```

Switching branches changes Python code only; your PostgreSQL tables, checkpoints, and `pgvector` rows remain intact.

**Common mistake:** Omitting `evidence_status` and returning an empty list `{"articles": []}` alone. Without an explicit `"insufficient"` signal, models frequently burn `max_steps` retrying rephrased queries or answer from ungrounded parametric memory.

**Optional extension:** Compare `min_score=0.10` vs `0.55` on an out-of-corpus query like `"pediatric Kawasaki IVIG"` to inspect the raw cosine scores returned by `medical_articles`.
