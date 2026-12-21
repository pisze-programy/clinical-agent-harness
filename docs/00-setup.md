# 00 · Set up the clinical lab

Start: `lesson-0` · Next: `lesson-1`

**Outcome:** Bootstrap PostgreSQL with `pgvector`, seed four clinical patients, ingest real medical abstracts with AWS Bedrock Titan Embed v2, and verify the FastAPI health check.

## Why the data and RAG layers already exist

I want you to spend this workshop engineering agent harness mechanics, not debugging SQL DDL or vector serialization boilerplate. On `lesson-0`, the storage and retrieval foundation is already built and tested.

`src/clinical_harness/db/schema.sql` creates all five tables upfront: `patients`, `prescriptions`, `medical_articles`, `checkpoints`, and `call_jobs`. The `medical_articles` table fixes `embedding vector(1024)` with an HNSW cosine index (`vector_cosine_ops`). `src/clinical_harness/rag/embedder.py` (`BedrockEmbedder`) calls Amazon Titan Embed v2 with `"dimensions": 1024` and `"normalize": True`, so cosine distance (`<=>`) matches inner-product ranking and stays bounded.

`src/clinical_harness/rag/retriever.py` (`MedicalLiteratureRetriever`) already embeds a query and runs `1 - (embedding <=> %s::vector) >= %s` in PostgreSQL to return typed `RankedArticle` rows. You do not touch it until Lesson 4, when you wrap it as a tool and force the harness to enforce relevance cutoffs.

### What lives on `lesson-0`

- **Database & seed data:** `scripts/init_db.py` applies `schema.sql` and upserts four patients (`pat-101` Martha Jenkins through `pat-104` Robert Chen) with prescriptions (`rx-201` through `rx-207`) from `data/seed_patients.json`.
- **Pre-built retrieval:** `BedrockEmbedder` and `MedicalLiteratureRetriever` talk to Bedrock Titan v2 and `pgvector`.
- **Minimal API:** `src/clinical_harness/api/app.py` exposes `GET /health` only. `POST /chat` arrives on `lesson-1`.

## Set up the environment

Make sure PostgreSQL (with the `pgvector` extension installed), Python 3.12 (`uv`), and AWS credentials (standard IAM credentials or a Bedrock API key via `AWS_BEARER_TOKEN_BEDROCK`) with Bedrock access are available locally.

```bash
git switch lesson-0
uv sync --python 3.12
cp .env.example .env
```

Open `.env` and confirm your values match your local PostgreSQL instance and AWS Bedrock model IDs. `src/clinical_harness/config.py` fails fast with a Pydantic `ValidationError` if `DATABASE_URL`, `AWS_REGION`, `BEDROCK_MODEL_ID`, or `BEDROCK_EMBED_MODEL_ID` are missing or blank—there are zero hardcoded infrastructure defaults. If you authenticate with a Bedrock API key, uncomment `AWS_BEARER_TOKEN_BEDROCK` in `.env` and `get_settings()` exports it for `boto3` automatically:

```dotenv
DATABASE_URL=postgresql://localhost:5432/clinical_harness
AWS_REGION=us-east-1
BEDROCK_MODEL_ID=us.anthropic.claude-3-5-haiku-20241022-v1:0
BEDROCK_EMBED_MODEL_ID=amazon.titan-embed-text-v2:0
# Optional: Bedrock API key (leave commented if using AWS CLI / IAM credentials)
# AWS_BEARER_TOKEN_BEDROCK=
PROMPT_VERSION=v1
RAG_MIN_SCORE=0.35
RAG_TOP_K=5
```

Create the database and seed the schema and patient records:

```bash
createdb clinical_harness
uv run python scripts/init_db.py
```

You should see `Database ready. Seeded 4 patients.` Notice that `init_db.py` creates the `vector` extension with `register_vec=False` first, then opens a vector-registered connection for seeding—`psycopg` fails if you call `register_vector` before `CREATE EXTENSION IF NOT EXISTS vector` commits.

## Ingest the medical literature corpus

Populate `medical_articles` with 25 real PubMed abstracts embedded via Titan Embed v2:

```bash
uv run python scripts/ingest_corpus.py --limit 25
```

If PubMed is unreachable or you prefer a local dataset, pass a Kaggle CSV or JSON file with `--input`:

```bash
uv run python scripts/ingest_corpus.py --input kaggle.csv --limit 25
```

Either path embeds `"<title>\n\n<abstract>"` into 1024-dimension normalized vectors and upserts them on `source_id`.

## Verify

Run the setup test suite, linter, and strict type check:

```bash
uv run pytest tests/test_setup.py
uv run ruff check src tests scripts && uv run mypy src tests scripts
```

Start the FastAPI server and confirm `/health` responds:

```bash
uv run uvicorn clinical_harness.api.app:app --reload
# In a second terminal:
curl -s http://127.0.0.1:8000/health
```

You should see `{"status":"ok"}`, `4 passed` from `pytest`, and zero errors from `ruff` and `mypy`.

## Next

Switch to `lesson-1`, which adds the naive single-shot `AgentHarness` and `POST /chat`, then open [01-harness-loop.md](01-harness-loop.md):

```bash
git switch lesson-1
```

Switching branches changes Python code only. Your PostgreSQL tables, seeded patients, and `pgvector` embeddings remain ready for every lesson that follows.

**Common mistake:** Creating the database without installing the `pgvector` extension package on your PostgreSQL server first. If `init_db.py` raises `extension "vector" is not available`, install `pgvector` for your PostgreSQL major version and rerun `uv run python scripts/init_db.py`.

**Optional extension:** Run `psql "$DATABASE_URL" -c "SELECT source_id, left(title, 60) FROM medical_articles LIMIT 5;"` to confirm your corpus indexed real `PMID:` or `KAGGLE:` records before starting Lesson 1.
