# EvidenceGraph

An evidence-grounded research assistant with adaptive retrieval and claim verification.

**Current milestone: Day 2 — paper ingestion and traceable passages.** The backend,
service health checks, and local ingestion pipeline are implemented. Embeddings,
search, agent workflow, and answer generation are planned.

## Local setup (Windows PowerShell)

Requires Python 3.12, Git, and Docker Desktop running with Linux containers.

```powershell
cd C:\projects\evidencegraph
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.lock
.\.venv\Scripts\python -m pip install --no-deps -e .
Copy-Item .env.example .env
docker compose up -d
.\.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8013
```

Copy `.env.example` only on first setup; preserve an existing `.env`.
The sample credentials are for local development. No LLM API key is needed for Day 1.
Services bind to localhost. PostgreSQL uses host port 5434 and Qdrant uses 6335 to
reduce collisions with other projects. If changing these ports, update `compose.yaml`
and `.env` together. Changing a password on an initialized PostgreSQL volume also
requires updating the database user's password.

## Verify

In another terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8013/health/live
Invoke-RestMethod http://127.0.0.1:8013/health
```

- `/health/live`: HTTP 200 if the API is alive, independent of databases.
- `/health`: HTTP 200 only when a PostgreSQL `SELECT 1` and Qdrant `/readyz` succeed.
  Returns HTTP 503 with individual service states otherwise. Probes run concurrently
  with configurable timeouts and sanitized failure details.
- API documentation: <http://127.0.0.1:8013/docs>.

Expected healthy response:

```json
{"status":"ready","services":{"postgres":{"status":"up","detail":null},"qdrant":{"status":"up","detail":null}}}
```

## Checks

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m ruff format --check .
```

Tests cover dependency failures, readiness status, real probe behavior through mocked
connections, timeout handling, and credential redaction. They do not require Docker.
An optional GitHub Actions template is in `docs/ci.yaml.example`. To enable it, authorize GitHub CLI with the `workflow` scope, copy the template to `.github/workflows/ci.yaml`, and push.

## Ingest the first 10 papers

```powershell
.\.venv\Scripts\python -m backend.ingestion --download
# Repeat using cached PDFs, without network access:
.\.venv\Scripts\python -m backend.ingestion
```

The versioned manifest in `corpus/seed.json` selects ReAct, Reflexion, RAG, DPR,
Fusion-in-Decoder, Self-RAG, CRAG, IRCoT, Lost in the Middle, and Toolformer. Downloads
are sequential and cached; the manifest pins paper versions and PDF checksums.

`data/processed/current.json` points to an immutable snapshot containing document
metadata, page text, passages, and an ingestion report. Each passage retains its paper
version, source URL, physical PDF page number, character offsets, and file checksum.
Repeating ingestion with the same inputs produces the same IDs and snapshot.
PDFs and extracted text stay local under ignored `data/`; metadata is committed.

See [the ingestion guide](docs/day-2-ingestion.md) for data contracts, inspection commands,
and extraction limitations. No LLM key, GPU, or running database is required for this step.

Stop local services with `docker compose stop`; named volumes preserve database data.
If Docker cannot connect, open Docker Desktop and wait for its engine to be ready.

## Roadmap

1. Week 1: document ingestion, hybrid retrieval, cited baseline RAG.
2. Week 2: bounded research workflow, evidence assessment, adaptive searches.
3. Week 3: claim verification and reviewed baseline-versus-agentic evaluation.
4. Week 4: React interface, reliability, reproducible results, demo.

The experiment measures answer correctness, citation support, abstention, latency,
tokens, and cost with the same corpus and model. No performance improvements are
claimed before evaluation.

## Layout

```text
backend/       FastAPI, settings, health probes, PDF ingestion
corpus/        Pinned source-paper manifest
tests/         Health, ingestion, provenance, and failure checks
compose.yaml   PostgreSQL and Qdrant with persistent volumes
docs/          Ingestion guide, metadata report, optional CI template
```

## Technical references

- [FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/)
- [Pydantic settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/)
- [Qdrant service API](https://api.qdrant.tech/api-reference/service/healthz)
