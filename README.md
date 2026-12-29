# EvidenceGraph

EvidenceGraph is a local, evidence-grounded research assistant for AI papers. It plans research, searches a pinned collection of 30 papers, follows up when evidence is missing, and returns cited claims with an inspectable action trace. Users can open the original passage behind a citation, see gaps in the evidence, and resume interrupted research sessions.

[Watch the 2-minute 38-second application demonstration](docs/evidencegraph-demo.webm) or see [how to reproduce the recording](docs/demo.md).

## What it does

- **Adaptive research** with typed LangGraph planning, semantic, BM25 and hybrid search, bounded follow-up queries, and paper-focused retrieval.
- **Evidence checking** with constrained excerpt selection, exact source and quote validation, attribution checks, and model-based claim support assessment.
- **Research workspace** built with React and TypeScript, with interactive source cards, search rounds, streamed progress and durable PostgreSQL sessions.
- **Reproducible evaluation** with a 100-question benchmark, pinned corpus and index, measured comparisons with single-search baselines, and failure analysis.

## Measured results

The matched three-architecture experiment attempted all 80 comparison questions per arm using the same corpus, index, local Qwen3.5 9B model, context budget and answer-checking path. Answer-completeness scores are model-graded.

| Measure | Fixed dense | Fixed hybrid | Adaptive |
| --- | ---: | ---: | ---: |
| Complete supported answers (74 answerable) | 13 | 35 | 43 |
| Correct abstentions (6 unanswerable) | 6 | 6 | 6 |
| Median response time (80 attempts) | 6.73 s | 8.50 s | 14.49 s |
| Mean searches (successful requests) | 1.00 | 1.00 | 3.85 |

A later attribution and question-scope correction produced the following results on the 100-question benchmark, compared with the previous paper-focused answers regraded in anonymous pairs.

| Measure | Prior focused | Corrected focused |
| --- | ---: | ---: |
| Complete supported answers (90 answerable) | 59 | 71 |
| Supported reference points (166) | 113 | 136 |
| Answerable cases with unsupported claims | 9 | 3 |
| Correct abstentions (10 unanswerable) | 9 | 9 |
| Returned citations passing exact validation | 610/610 | 624/624 |
| Median comparison latency | 18.58 s | 20.63 s |

The comparisons use a local model as generator and judge. The 80 comparison questions were exposed during iterative development, so the final scores describe this benchmark. The recorded experiments include a manual review sample and remaining errors. See the [benchmark report](docs/benchmark.md), [reproduction instructions](docs/benchmark-methodology.md) and [limitations](docs/limitations.md).

## Architecture

```mermaid
flowchart LR
    UI[React workspace] --> API[FastAPI]
    API --> Graph[LangGraph research workflow]
    API <--> PG[(PostgreSQL sessions)]
    Graph --> Tools[Typed retrieval tools]
    Tools <--> Q[(Qdrant dense and sparse index)]
    Graph --> LM[Local Ollama or configured OpenAI]
    PDF[Pinned PDF corpus] --> Ingest[Parse, chunk and embed]
    Ingest --> Q
    Ingest --> Files[Versioned source passages]
    Files --> Tools
    Files --> Graph
```

The workflow plans 1–3 subquestions, searches using typed tools, assesses provisional coverage and repeats within its budgets. It assembles excerpts, generates claims, verifies citation text and assesses claim support before returning an answer or explicit abstention. PostgreSQL stores the latest cumulative checkpoint and completed session result. See the detailed [architecture and execution flow](docs/architecture.md).

## Quick start (Windows PowerShell)

Requires Python 3.12, Git, Node.js 24 with npm, Docker Desktop with Linux containers, and internet access for first-time downloads. Ollama is required for the default local generation provider.

```powershell
git clone https://github.com/Kaaushikk/evidencegraph.git
cd evidencegraph
.\scripts\initialize.ps1
```

The initializer creates `.env` if needed, installs the locked dependencies, waits for PostgreSQL and Qdrant, validates and ingests the pinned PDFs, builds the CPU hybrid index and compiles the frontend. Existing credentials and named volumes are preserved. For cached inputs and alternate ports, see [local deployment](docs/local-deployment.md).

Install Ollama, then run these commands in the repository root:

```powershell
ollama pull qwen3.5:9b-q4_K_M
.\scripts\start-local-model.ps1 -WarmModel
.\.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8013
```

The generated `.env` defaults to Ollama. The optional OpenAI provider needs `EG_GENERATION_PROVIDER=openai`, a local `EG_OPENAI_API_KEY`, and available credit. See [model setup](docs/local-model-setup.md) for GPU placement checks. Keep credentials in the ignored `.env` file.

In a second terminal:

```powershell
cd frontend
npm run preview
```

Open <http://127.0.0.1:4173> and ask, for example, “How do ReAct and Reflexion differ in their use of feedback?” Select a citation to inspect the original passage. The Action trace view exposes the recorded searches, provisional coverage, stop reason and claim assessments. Refresh the page to reopen a saved session.

The backend health endpoints are <http://127.0.0.1:8013/health/live> and <http://127.0.0.1:8013/health>. API documentation is at <http://127.0.0.1:8013/docs>. Stop the backend and frontend with Ctrl+C, and stop the local databases with `docker compose stop`.

## API example

```powershell
$question = @{
    question = 'Compare the retrieval strategies of Adaptive-RAG and FLARE.'
    focus_papers = $true
    expand_parent = $true
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8013/research/answer -ContentType application/json -Body $question
```

| Endpoint | Purpose |
| --- | --- |
| `POST /search` | Dense, keyword or hybrid retrieval with provenance |
| `POST /ask` | Historical single-pass cited baseline |
| `POST /research/answer` | Complete synchronous research workflow, used by benchmark runners |
| `PUT /research/sessions/{id}` | Start a durable research run |
| `GET /research/sessions/{id}` | Read checkpoint progress and completed result |
| `GET /research/sessions/{id}/events` | Stream checkpoint-level progress |
| `POST /research/sessions/{id}/resume` | Resume from a persisted checkpoint |

See [research API](docs/research-api.md) for exact request options, session behavior and limits.

## Verify and evaluate

Run from the repository root with the local services and index initialized:

```powershell
$env:EG_TEST_POSTGRES = '1'
$env:EG_TEST_NETWORK = '1'
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m evaluations.run_acceptance --output work/install-acceptance.json
.\.venv\Scripts\python -m evaluations.verify_published_results
```

The first two commands cover backend behavior and real retrieval acceptance without answer generation. The last reconstructs aggregate model-grade and outcome counts from the published per-case reports. To also rerun the optional local GPU security tests, set `EG_LIVE_SECURITY_TEST=1` before pytest. To run browser tests, use `npm test` from `frontend` after installing Playwright Chromium (`npx playwright install chromium`), or set `PLAYWRIGHT_CHANNEL=msedge` on Windows. Set `EG_TEST_PREVIEW=1` to test the production bundle and `EG_LIVE_TEST=1` to include a real generated answer.

Follow the [benchmark methodology](docs/benchmark-methodology.md) for label validation, retrieval evaluation, full matched answer experiments and grading. Those commands use new audit paths so the measured historical results are preserved.

## Scope and documentation

This is a local, single-user system over a curated corpus. It uses bounded local search, has no automatic internet browsing, and relies on model judgments for semantic support. See [limitations](docs/limitations.md) and [reliability and security](docs/reliability-and-security.md) for the operational boundary and safeguards.

| Area | Location |
| --- | --- |
| Application and research workflow | `backend/`, `frontend/` |
| Pinned paper manifest and ingestion | `corpus/`, [ingestion guide](docs/ingestion.md) |
| Retrieval | [dense retrieval](docs/dense-retrieval.md), [hybrid retrieval](docs/hybrid-retrieval.md) |
| Benchmark datasets and runners | `evaluations/`, [benchmark results](docs/benchmark.md) |
| Detailed experiments | [failure analysis](docs/three-way-failure-analysis.md), [paper-focused retrieval](docs/paper-focused-retrieval.md) |
| OCR experiments | [OCR recovery, retrieval and answer evaluation](docs/ocr-recovery.md) |
| Deployment and service checks | [deployment guide](docs/local-deployment.md), `compose.yaml`, `scripts/` |
| Tests | `tests/`, `frontend/tests/` |

The original baseline and experimental reports remain available under `docs/`. Downloaded PDFs, processed text, model caches, raw run audits and credentials remain local under ignored paths.
