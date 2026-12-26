# EvidenceGraph

EvidenceGraph is a research assistant for AI papers. It searches a collection of
30 papers and lets you trace results back to the source page and passage.

The research workflow breaks complex questions into smaller ones, runs
follow-up searches when evidence is missing, and records why it stopped.
A separate baseline answers questions with citations using a single search.

## Local setup (Windows PowerShell)

Requires Python 3.12, Git, Node.js 24 with npm, and Docker Desktop running with
Linux containers. Install Ollama separately if you want local answer generation.
From a fresh checkout, run the initializer to install the pinned Python and Node
dependencies, start both databases and wait for readiness, retrieve and ingest
the pinned PDFs, build the hybrid index and compile the frontend.

```powershell
git clone https://github.com/Kaaushikk/evidencegraph.git
cd evidencegraph
.\scripts\initialize.ps1
.\.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8013
```

The initializer creates `.env` only if it is absent. It preserves existing
credentials and Docker volumes. A failed initialization can be rerun after
resolving the reported error.
The sample credentials are for local development. The health and retrieval endpoints work without an LLM API key.
Services bind to localhost. PostgreSQL uses host port 5434 and Qdrant uses 6335 to
reduce collisions with other projects. If changing these ports, update
`EG_POSTGRES_PORT`, `EG_QDRANT_PORT`, `EG_POSTGRES_DSN` and `EG_QDRANT_URL` in `.env`.
Changing a password on an initialized PostgreSQL volume also
requires updating the database user's password.

See [Local deployment](docs/local-deployment.md) for prerequisite checks, cached
input initialization, parallel isolated installations and cleanup guidance.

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

## Research web interface

The React and TypeScript workspace submits research questions, displays request
status and elapsed time, and renders cited answers, evidence gaps, and search
and model-call counts. The interface uses the paper-focused research workflow
with expanded passages.

The **Evidence** view distinguishes cited passages from other context supplied
to the answer model. Selecting an inline citation opens the matching card with
its exact quotation, associated answer claim, PDF page, passage offsets, and
original text. The **Action trace** view shows the research plan, provisional
coverage assessment, recorded search rounds, tool arguments, returned passages,
tool failures, retrieval stopping decision, and claim support assessment.
Both views are available for completed runs, including abstentions.

Research submitted through the web workspace is saved as a PostgreSQL-backed
session. The recent research list restores previous answers and their evidence
and trace after a refresh or backend restart. During a run, the workspace
receives the recorded checkpoint progress through server-sent events. If the
backend stops unexpectedly, resume the saved session to continue from its last
checkpoint and remaining budget. Completed searches and the pending search round
are retained. A model or search call interrupted before its checkpoint may need
to run again. Model attempts are reserved against the budget before dispatch.

See [Reliability and security](docs/reliability-and-security.md) for execution
limits, local HTTP protections, session recovery, secret handling and reproducible
failure and malicious-source tests.

Start the backend and complete the corpus ingestion and indexing steps below.
For local generation, start Ollama and use the local provider in the PowerShell
session running the backend:

```powershell
.\scripts\start-local-model.ps1 -WarmModel
$env:EG_GENERATION_PROVIDER = 'ollama'
.\.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8013
```

In another terminal, with Node.js 24 installed:

```powershell
cd frontend
npm ci
npm run dev
```

Open <http://127.0.0.1:5173>. Vite forwards `/api` to the local FastAPI service
on port 8013. The frontend requires no model credentials of its own.

Build and test the interface:

```powershell
npm run build
npx playwright install chromium
npm test
# With the backend, index and model running:
$env:EG_LIVE_TEST = '1'
npm test
```

On Windows, set `$env:PLAYWRIGHT_CHANNEL = 'msedge'` to use an installed Microsoft
Edge browser for the tests. For a local production-build preview, run
`npm run preview` and open <http://127.0.0.1:4173>.
Set `$env:EG_TEST_PREVIEW = '1'` after building to run the browser suite against
that production bundle.

## Checks

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m ruff format --check .
```

Tests cover dependency failures, readiness status, real probe behavior through mocked
connections, timeout handling, and credential redaction. They do not require Docker.
An optional GitHub Actions template is in `docs/ci.yaml.example`. To enable it, authorize GitHub CLI with the `workflow` scope, copy the template to `.github/workflows/ci.yaml`, and push.

## Ingest the 30-paper corpus

```powershell
.\.venv\Scripts\python -m backend.ingestion --download
# Repeat using cached PDFs, without network access:
.\.venv\Scripts\python -m backend.ingestion
```

The default manifest `corpus/expanded.json` pins 30 paper versions and PDF checksums.
The original ten-paper `corpus/seed.json` is retained for historical reproduction
with `--manifest corpus/seed.json`. Downloads are sequential and cached. See
[the expansion report](docs/corpus-and-planning.md) for scope and quality limits.

`data/processed/current.json` points to an immutable snapshot containing document
metadata, page text, passages, and an ingestion report. Each passage retains its paper
version, source URL, physical PDF page number, character offsets, and file checksum.
Repeating ingestion with the same inputs produces the same IDs and snapshot.
PDFs and extracted text stay local under ignored `data/`; metadata is committed.

See [the ingestion guide](docs/ingestion.md) for data contracts, inspection commands,
and extraction limitations. No LLM key, GPU, or running database is required for this step.

## Build and query semantic search

With Qdrant running and ingestion complete:

```powershell
.\.venv\Scripts\python -m backend.retrieval index
.\.venv\Scripts\python -m backend.retrieval search "How do agents use feedback to improve across attempts?" --top-k 5
```

The first indexing run downloads a pinned `all-MiniLM-L6-v2` model and uses the CPU.
Later runs reuse cached embeddings. Long passages are split into token-safe search
windows without changing the original corpus. Results include matching text, page
links, original passage IDs, and exact character offsets.

Restart the API after building or changing the index. Search loads the cached model
on its first request; normal queries do not download a model or call an LLM API.

```powershell
$body = @{ query = "How do agents use feedback to improve across attempts?"; top_k = 5 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8013/search -ContentType application/json -Body $body
# Initial development smoke check (not a held-out benchmark):
.\.venv\Scripts\python -m evaluations.run_dense
```

See [the dense retrieval guide](docs/dense-retrieval.md) for filtering, caching,
index versioning, evaluation limitations, and troubleshooting.

## Keyword and hybrid search

When upgrading a dense-only index, rebuild it once, then restart the API:

```powershell
.\.venv\Scripts\python -m backend.retrieval index
.\.venv\Scripts\python -m backend.retrieval search "ALFWorld" --mode keyword
.\.venv\Scripts\python -m backend.retrieval search "How do agents learn from feedback?" --mode hybrid
.\.venv\Scripts\python -m evaluations.run_hybrid
```

`POST /search` accepts `"mode": "dense"`, `"keyword"`, or `"hybrid"`. The default remains
`dense` for compatibility. Keyword retrieval uses corpus-fitted BM25 sparse vectors;
hybrid uses Qdrant reciprocal rank fusion. Both vector types share the same 3,755
source windows. Paper filters and parent-passage deduplication apply to every mode.
Keyword requests do not load or call the embedding model. Responses label similarity,
BM25, and fusion scores separately; these scores are not interchangeable confidence values.

See [the hybrid guide](docs/hybrid-retrieval.md) and the measured comparison in
`docs/hybrid-dev-results.json`. This is a development source-paper check, not an
answer-accuracy benchmark.

## Ask a question with citations

The local setup uses Ollama with `qwen3.5:9b-q4_K_M`. Install Ollama, pull the model, set
`EG_GENERATION_PROVIDER=ollama` in `.env`, and restart the API. See the
[local model setup](docs/local-model-setup.md) for commands and GPU verification.
An optional OpenAI provider remains available through `EG_GENERATION_PROVIDER=openai`,
a locally configured `EG_OPENAI_API_KEY`, and available API credit. Keep credentials
out of Git. Providers never silently fall back to each other.

```powershell
$body = @{ question = "How do ReAct and Reflexion differ in their use of feedback?"; mode = "hybrid"; top_k = 8 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8013/ask -ContentType application/json -Body $body
```

`/ask` retrieves once and makes at most one model request. Answers include short claims,
`[S1]` source labels, verbatim supporting quotes, source/page links and passages, corpus
and index IDs, prompt/model versions, and token usage. Invalid references or non-matching
quotes fail closed rather than appearing as a successful answer. Reference/quote checks
do not establish that a claim is entailed by its evidence; that is a later evaluation step.

With no usable passages, the endpoint abstains without calling the model. The model can
also abstain when retrieved text cannot answer the question. A missing key returns 503;
exhausted API credit/quota returns 429; timeout returns 504. Search remains usable without
generation credits. Local model/server failures are reported separately. See
[local setup](docs/local-model-setup.md) and the historical [answer guide](docs/grounded-answers.md).

Stop local services with `docker compose stop`; named volumes preserve database data.
If Docker cannot connect, open Docker Desktop and wait for its engine to be ready.

## Evaluation

The [benchmark guide](docs/benchmark.md) records the completed comparisons of
fixed dense, fixed hybrid and adaptive retrieval, including answer correctness,
citation support, abstention, latency, and token usage.

## Layout

```text
backend/       FastAPI, health probes, PDF ingestion, dense retrieval
corpus/        Pinned source-paper manifest
evaluations/   Development retrieval questions and runner
tests/         Health, ingestion, retrieval, provenance, and failure checks
compose.yaml   PostgreSQL and Qdrant with persistent volumes
docs/          Guides, measured reports, optional CI template
```

## Technical references

- [FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/)
- [Pydantic settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/)
- [Qdrant service API](https://api.qdrant.tech/api-reference/service/healthz)

## Development evidence evaluation

```powershell
.\.venv\Scripts\python -m evaluations.run_development
.\.venv\Scripts\python -m evaluations.run_development --inspect dev-11
```

The 20-question development set contains 10 single-paper, 6 multi-paper, and 4
unanswerable cases. Its 24 positive evidence groups use source/page character spans.
Evaluation checks that returned windows contain those spans, including when the
same span appears in overlapping parent passages. The original labels were
assistant-reviewed and seeded by filtered hybrid search. On December 10, the user
completed a human batch review against supplied excerpts: 13 supported, 4 appropriate
abstentions, and 3 partly supported cases needing revision or fuller evidence
(dev-11, dev-14, dev-15). Verdicts and caveats are in `evaluations/development-review.csv`
and `evaluations/development-review.json`. This does not establish full-corpus absence,
exhaustive evidence alternatives, or approval of all labels. Historical datasets/reports
retain their original metadata; the current review sidecar is bound to the unchanged
expanded dataset by SHA-256.

The current 30-paper top-five comparison covers 3/24 annotated groups with dense search and
8/24 with keyword or hybrid search. This measures known-span coverage, not answer
accuracy or exhaustive relevance recall. Unanswerable cases are reserved for answer
evaluation and do not enter retrieval-coverage denominators. The runner makes no
paid model requests. Local answer verification uses a separate acceptance report.

See [the evaluation guide](docs/development-evaluation.md), `evaluations/development-expanded.json`,
and `docs/expanded-development-results.json`. The original ten-paper dataset and
reports remain unchanged. The 20 questions still focus on the original papers;
this expansion checks additional distractors, not coverage of 20 new research topics.

## Optional parent-passage context

Add `"expand_parent": true` to a `/search` or `/ask` request to include the complete
original passage around a matching search window. Matching IDs, scores, and rankings
are preserved; the extra context is returned separately in `context_passage`.
For answers, supporting quotes are checked against the context actually supplied.
The existing character budget applies, and the default remains window-only.

```powershell
.\.venv\Scripts\python -m evaluations.run_context_ablation
```

With frozen expanded-corpus rankings, parent context covers 5/24 known groups for
dense, 10/24 for keyword, and 9/24 for hybrid search, compared with 3/24, 8/24, and
8/24 respectively. It also adds context characters. These are incomplete development
annotations, and this retrieval experiment does not establish answer quality. See the
[Parent context review](docs/parent-context-review.md) and `docs/expanded-context-ablation.json`.
The original baseline and context reports retain their original ten-paper corpus and index identities.

## Plan research and inspect state

```powershell
$body = @{ question = "How do ReAct and Reflexion use feedback?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8013/research/plan -ContentType application/json -Body $body
# Explicit zero-model mode for inspecting graph state without credits:
$body = @{ question = "How does ReAct work?"; planner_mode = "single_question" } | ConvertTo-Json
$run = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8013/research/plan -ContentType application/json -Body $body
Invoke-RestMethod "http://127.0.0.1:8013/research/runs/$($run.run_id)"
```

The `/research/plan` endpoint runs initialization and planning. Model mode uses the selected
provider for at most one structured generation call, returns 1–3 subquestions with search strategies, and
rejects invalid or repeated queries and excess planned searches. Provider failures
produce an inspectable blocked state with the corresponding HTTP error status.
`single_question` preserves the question as one hybrid query; it performs no model
decomposition and is never a silent fallback. The older plan endpoint keeps snapshots
in RAM for the most recent 100 runs per API process. Full adaptive research is available
through `/research/answer` and the persistent `/research/sessions` API.

```powershell
# Real services, all search modes, parent contexts, no-evidence abstention, graph API:
.\.venv\Scripts\python -m evaluations.run_acceptance
# Real model inference (local Ollama or configured OpenAI), at most four calls:
.\.venv\Scripts\python -m evaluations.run_acceptance --live --output docs/local-model-acceptance.json
```

Local checks do not establish live generation quality. The live command checks a
cited comparison, an unanswerable question, a focused plan, and a comparison plan.
Full responses stay in ignored `data/acceptance/` for human semantic review.
See [Planner implementation and limitations](docs/corpus-and-planning.md).

The December 9 local run passed all four structural/behavior smoke checks using
Qwen3.5 9B on the RTX 4080 Laptop GPU. These are development checks, not an answer
accuracy benchmark or independent semantic review. The assistant's sample review
still flagged an attribution/generalization issue in the comparison. See
`docs/local-model-acceptance.json`, `docs/local-runtime-report.json`, and
[local setup and findings](docs/local-model-setup.md).

## Review follow-up and attribution checks

The user approved the three revised development answers on December 10 after
reviewing both reports and the stronger dev-15 source excerpts. The active reviewed
set is `evaluations/development-expanded-v2.json`; the retrieval evaluator defaults
to it and writes `docs/reviewed-development-results.json`. Approval and caveats are
recorded in `evaluations/review-followup.json`. Original labels, candidate and historical
results remain preserved. This is excerpt-based human review, not full-paper or
held-out answer-accuracy verification. The context-ablation command retains its
historical v1 defaults; pass matching v2 dataset, baseline and a new output path to
run a new ablation.

`POST /ask/verified` accepts the same body as `/ask` and adds a limited, deterministic
citation-attribution guard. It withholds claims about named methods without own-paper
or explicit quoted-name anchors and exposes original claims and per-claim decisions
in `claim_verification`. It makes no additional model calls. `/ask` remains the fixed
baseline. Despite the route name, this is **not** semantic entailment verification:
anchored claims can still be wrong, and valid but ambiguously cited claims can be
withheld. On the reviewed sample it withholds the known bad claim 4 and also supported
claim 5. See [the implementation, experiments and limits](docs/attribution-fix.md).

`POST /ask/evidence-checked` adds an experimental model assessment of every claim
that passes the attribution guard. It keeps only claims judged supported and reports
the original claim indices, cited source IDs and verdicts in `evidence_support`.
See [claim support checks](docs/claim-support.md) for usage and limitations.

`POST /research/answer` connects adaptive retrieval to exact citations and
claim checking. See the [research answer API](docs/research-api.md).

## Research retrieval tools

An existing planned run can execute `semantic_search`, `keyword_search`, `hybrid_search`
and `fetch_passage` through `POST /research/runs/{run_id}/tools`. Tool inputs and outputs
are typed; source IDs, input arguments, results/errors and counters are saved in the
run's inspectable RAM history. Tools never generate answers or call a hosted LLM.

```powershell
$body = @{ question = "How do agents use feedback?"; planner_mode = "single_question" } | ConvertTo-Json
$run = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8013/research/plan -ContentType application/json -Body $body
$body = @{ tool = "hybrid_search"; arguments = @{ query = "Reflexion feedback memory"; top_k = 5 } } | ConvertTo-Json -Depth 3
$result = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8013/research/runs/$($run.run_id)/tools" -ContentType application/json -Body $body
$body = @{ tool = "fetch_passage"; arguments = @{ passage_id = $result.search_result.hits[0].passage_id } } | ConvertTo-Json -Depth 3
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8013/research/runs/$($run.run_id)/tools" -ContentType application/json -Body $body
Invoke-RestMethod "http://127.0.0.1:8013/research/runs/$($run.run_id)"
.\.venv\Scripts\python -m evaluations.run_tools
```

This is manual tool execution over a planned state, not autonomous execution of the
research plan. See [the retrieval tools guide](docs/retrieval-tools.md) for budgets,
logging, error semantics and the measured local-service smoke check.
