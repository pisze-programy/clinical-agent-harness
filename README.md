# Clinical Agent Harness

Build a production-shaped clinical decision support harness in Python 3.12 with AWS Bedrock and PostgreSQL (`pgvector`).

Models generate text and propose tool calls. They do not enforce step budgets, heal invalid arguments, persist multi-turn state, abstain on weak evidence, or block regressions. The harness does. In this workshop, you start from a working codebase and add one deterministic runtime layer per branch until the agent handles interactive chat, strict citations, regression evals, live call gating, and background audio processing.

## How the branches work

Every branch is runnable. There are zero `NotImplementedError` stubs waiting to crash on import.

- `lesson-0` is the lab setup base: PostgreSQL schema, four seeded patients (`pat-101` through `pat-104`), `GET /health`, and a pre-built `pgvector` retrieval layer (`BedrockEmbedder` + `MedicalLiteratureRetriever`).
- `lesson-N` (`lesson-1` through `lesson-8`) is the starting state for Lesson `N`, built with an intentional architectural limitation.
- `lesson-(N+1)` is the finished solution for Lesson `N` (and the starting state for Lesson `N+1`).
- `main` and `lesson-final` hold the complete system after Lesson 8.
- All 9 guides in `docs/` exist on every branch, so you can read ahead or jump anywhere without losing documentation.

## Curriculum

| Lesson | Start | Finished | Guide | What you build |
| :--- | :--- | :--- | :--- | :--- |
| 00 | `lesson-0` | `lesson-0` | [00-setup.md](docs/00-setup.md) | Environment, PostgreSQL + `pgvector`, Titan Embed v2 corpus ingest |
| 01 | `lesson-1` | `lesson-2` | [01-harness-loop.md](docs/01-harness-loop.md) | Bounded turn loop, `stopReason` state machine, `StepTrace` telemetry |
| 02 | `lesson-2` | `lesson-3` | [02-tool-calling.md](docs/02-tool-calling.md) | Pydantic `toolSpec` registry and self-healing `ValidationError` recovery |
| 03 | `lesson-3` | `lesson-4` | [03-checkpoints.md](docs/03-checkpoints.md) | PostgreSQL `(thread_id, step)` checkpoints, replay, fork, and context notes |
| 04 | `lesson-4` | `lesson-5` | [04-agentic-rag.md](docs/04-agentic-rag.md) | Agentic `search_medical_literature` tool, `min_score` abstention, `Citation` extraction |
| 05 | `lesson-5` | `lesson-6` | [05-guardrails.md](docs/05-guardrails.md) | Pre-turn `ScopeGuard` refusal and post-turn `GroundingVerifier` repair |
| 06 | `lesson-6` | `lesson-7` | [06-golden-evals.md](docs/06-golden-evals.md) | Golden dataset and deterministic regression scorer |
| 07 | `lesson-7` | `lesson-8` | [07-feedback-loop.md](docs/07-feedback-loop.md) | Clinician feedback sessions, `v1` -> `v2` prompt diff, zero-regression gate |
| 08 | `lesson-8` | `main` | [08-live-and-background-stt.md](docs/08-live-and-background-stt.md) | Live call `WAIT`/`INJECT_CONTEXT`/`ACT` gate and background STT worker |

## Start here

Switch to `lesson-0` and follow [docs/00-setup.md](docs/00-setup.md) to bootstrap PostgreSQL, seed patients, and ingest medical abstracts:

```bash
git switch lesson-0
```

When setup passes, switch to `lesson-1` and work through `docs/01-harness-loop.md`. To inspect the exact reference solution for any lesson `N`, diff the start and finish branches directly:

```bash
git diff lesson-1 lesson-2
# For Lesson 8:
git diff lesson-8 main
```

Switching Git branches changes Python code only. Your PostgreSQL tables, seeded patients, `pgvector` embeddings, and checkpoints stay intact across every branch switch.
