# Local deployment and reproducibility

EvidenceGraph uses a host Python API, a React frontend and Docker Compose for
PostgreSQL and Qdrant. Ollama runs on the host so it can use the available GPU.
The pinned Compose images and Python/Node dependency locks reproduce the same
service and application versions. The corpus manifest pins each paper by version
and SHA-256 checksum, and the CPU encoder is pinned to a model revision.

## Fresh installation (Windows PowerShell)

Install Python 3.12, Git, Node.js 24 (including npm), and Docker Desktop with
Linux containers. For local answer generation, install Ollama as well.
Confirm the prerequisites from PowerShell:

```powershell
py -3.12 --version
git --version
node --version
npm --version
docker compose version
docker info --format '{{.ServerVersion}}'
```

Clone the repository and initialize it:

```powershell
git clone https://github.com/Kaaushikk/evidencegraph.git
cd evidencegraph
.\scripts\initialize.ps1
```

This installs the locked Python packages in `.venv`, runs `pip check`, starts
isolated database containers, waits for their health checks, downloads and
validates all pinned PDFs, rebuilds the corpus and index, runs `npm ci`, and
compiles the production frontend. It creates `.env` from the example only on
first use. No GPU or paid model credentials are required for initialization.
Internet access is needed for dependencies, source PDFs and the encoder on a
first installation. If cached originals and encoder files are available, the
following variant copies only those inputs and rebuilds all derived artifacts:

```powershell
.\scripts\initialize.ps1 -CachedInputs 'C:\path\to\evidencegraph\data'
```

The source directory must contain `raw` and `models`. Cached PDFs are still
checked against the manifest. The encoder is loaded offline in this mode.
Dependencies may still require network access. Existing destination input
directories are preserved.

## Start and verify

Confirm database health and start the API in a terminal at the repository root.

```powershell
docker compose ps
.\.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8013
```

In a second terminal at the repository root:

```powershell
Invoke-RestMethod http://127.0.0.1:8013/health/live
Invoke-RestMethod http://127.0.0.1:8013/health
.\.venv\Scripts\python -m evaluations.run_acceptance --output work/install-acceptance.json
```

`/health` must report both databases up. The acceptance runner checks real
retrieval modes, source passage provenance and a no-evidence response without
generating text. For local generation, pull the configured model using Ollama
and start it as described in [Local model setup](local-model-setup.md). The
default `.env.example` selects Ollama. Restart the API after configuration changes.

In a third terminal:

```powershell
cd frontend
npm run preview
```

Open http://127.0.0.1:4173 and submit a research question. Inspect the answer,
evidence and trace, and refresh to confirm the saved session loads. The
production preview proxies API requests to port 8013. The developer server
(`npm run dev`) uses port 5173. For automated browser acceptance, install
Playwright Chromium, or set `PLAYWRIGHT_CHANNEL=msedge` on Windows, then run:

```powershell
$env:EG_TEST_PREVIEW = '1'
$env:EG_LIVE_TEST = '1'
npm test
```

## Parallel isolated installations

To run a fresh installation alongside an existing instance, use a separate
checkout and unique Compose project name. Create its `.env` from `.env.example`
first. Set `EG_POSTGRES_PORT=15434` and `EG_QDRANT_PORT=16335`, and change the
host ports in `EG_POSTGRES_DSN` and `EG_QDRANT_URL` to match. Use a fresh
Compose project for new database volumes:

```powershell
$env:COMPOSE_PROJECT_NAME = 'evidencegraph-install-check'
.\scripts\initialize.ps1
.\.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8014
```

Use the same Compose project name in other terminals when managing these
containers. In the frontend terminal set the alternate API URL and web port:

```powershell
$env:EG_API_URL = 'http://127.0.0.1:8014'
$env:EG_WEB_PORT = '4174'
cd frontend
npm run preview
```

The browser test runner respects `EG_WEB_PORT` as well. Use API port 8014 in
the health checks for this instance. Never reuse a production volume for a
clean-install check.

## Stop or restart

Stop the host API and frontend with Ctrl+C. Stop the databases with
`docker compose stop`. Restart them with `docker compose up -d --wait`.
Database volumes and saved research sessions survive these operations. If you
rebuild the index, restart the API to reload its index metadata. Docker Compose
`down -v` deletes that project's database volumes and is only appropriate for
disposable data. Preserve `.env` locally and keep the app on loopback as described
in [Reliability and security](reliability-and-security.md).

## Verified clean-install results

The setup was exercised on a separate Windows checkout with Python 3.12.10,
Node 24.19.0, npm 11.17.0, Docker Engine 29.7.2 and Compose 5.4.0. The fresh
virtual environment installed the complete lockfile and passed `pip check`.
Both pinned containers reached healthy status on the isolated loopback ports.
The original PDF and encoder caches were copied using `-CachedInputs` to avoid
repeated downloads. The database volumes, corpus snapshot, embedding cache,
index and frontend build were created from scratch.

A separate first-download check used empty input directories. All 30 PDFs
downloaded and passed their pinned SHA-256 checksums, and ingestion reproduced
the same corpus metadata. The encoder downloaded at its pinned revision into
an empty cache and matched the cached model's 384-dimensional query vector
within an absolute tolerance of 1e-6.

| Verification | Result |
| --- | --- |
| Papers, pages, passages | 30, 571, 2,309 |
| Quarantined pages | 19 |
| Newly computed embedding windows | 3,755 cache misses |
| Qdrant points | 3,755 |
| Corpus and index metadata | Identical to the original installation |
| Real retrieval acceptance | 7/7 checks, including 10/10 source-paper hits at five for each mode |
| Model-independent backend tests | 231 passed, two optional live security tests skipped |
| Production browser tests | 8/8 passed, including live generation and refresh recovery |
| Live local research question | Four claims, ten exact citations, four searches, 46.3 seconds |
| Compose stop/start | Saved research result and index retained exactly |
| Initializer rerun | Existing `.env`, saved result and 3,755 points preserved, zero embedding cache misses |

The live run used Qwen3.5 9B on the RTX 4080 Laptop GPU. The isolated fresh
database initially contained zero sessions, and a new session was saved and
reopened in the browser. These are installation and functional checks alongside
the separate [answer quality benchmarks](benchmark.md). The
[retrieval acceptance report](clean-install-acceptance.json) retains the
individual checks and source-paper measurements.
