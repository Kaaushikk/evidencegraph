# EvidenceGraph

An evidence-grounded research assistant with adaptive retrieval and claim verification.

**Current milestone: Day 13 — retrieval integration checks.** The active
corpus contains 30 papers, 571 pages, 2,309 passages and 3,755 search windows. Ingestion,
dense/keyword/hybrid retrieval, cited baseline answers, and the planning API are implemented.
Local generation is available through Ollama/Qwen3.5 9B without API credit.
The research API can run the retrieval tools automatically, retry gaps with new
queries, and record its stopping decision. See the [Day 12 guide](docs/day-12-retrieval-routing.md).
The [Day 13 results](docs/day-13-integration-results.json) show the API trace for
multi-paper coverage, recovery after a failed search, and an unresolved evidence gap.
See the [date-wise completion record](docs/progress-through-day-9.md).
See the [Day 11 guide](docs/day-11-evidence-coverage.md) for assessment behavior.

Run the Day 13 checks with the local index running:

```powershell
.\.venv\Scripts\python -m evaluations.run_retrieval_integration
```

The checks use fixed plans and the real retrieval API, with one simulated search
outage. They require no generation model. Coverage is provisional under the Day 11 rule.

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

## Ingest the 30-paper corpus

```powershell
.\.venv\Scripts\python -m backend.ingestion --download
# Repeat using cached PDFs, without network access:
.\.venv\Scripts\python -m backend.ingestion
```

The default manifest `corpus/expanded.json` pins 30 paper versions and PDF checksums.
The original ten-paper `corpus/seed.json` is retained for historical reproduction
with `--manifest corpus/seed.json`. Downloads are sequential and cached. See
[the expansion report](docs/day-9-corpus-and-planning.md) for scope and quality limits.

`data/processed/current.json` points to an immutable snapshot containing document
metadata, page text, passages, and an ingestion report. Each passage retains its paper
version, source URL, physical PDF page number, character offsets, and file checksum.
Repeating ingestion with the same inputs produces the same IDs and snapshot.
PDFs and extracted text stay local under ignored `data/`; metadata is committed.

See [the ingestion guide](docs/day-2-ingestion.md) for data contracts, inspection commands,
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

See [the dense retrieval guide](docs/day-3-dense-retrieval.md) for filtering, caching,
index versioning, evaluation limitations, and troubleshooting.

## Keyword and hybrid search

Rebuild once after upgrading from Day 3, then restart the API:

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

See [the hybrid guide](docs/day-4-hybrid-retrieval.md) and the measured comparison in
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
[local setup](docs/local-model-setup.md) and the historical [answer guide](docs/day-5-grounded-answers.md).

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

See [the evaluation guide](docs/day-6-evaluation.md), `evaluations/development-expanded.json`,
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
[Day 7 review](docs/day-7-context-review.md) and `docs/expanded-context-ablation.json`.
The older Day 6/7 reports retain their original ten-paper corpus and index identities.

## Plan research and inspect state

```powershell
$body = @{ question = "How do ReAct and Reflexion use feedback?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8013/research/plan -ContentType application/json -Body $body
# Explicit zero-model mode for inspecting graph state without credits:
$body = @{ question = "How does ReAct work?"; planner_mode = "single_question" } | ConvertTo-Json
$run = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8013/research/plan -ContentType application/json -Body $body
Invoke-RestMethod "http://127.0.0.1:8013/research/runs/$($run.run_id)"
```

The graph currently runs initialization and planning only. Model mode uses the selected
provider for at most one structured generation call, returns 1–3 subquestions with search strategies, and
rejects invalid or repeated queries and excess planned searches. Provider failures
produce an inspectable blocked state with the corresponding HTTP error status.
`single_question` preserves the question as one hybrid query; it performs no model
decomposition and is never a silent fallback. Snapshots are held in RAM for the most
recent 100 runs, per API process; durable persistence is a later milestone.

```powershell
# Real services, all search modes, parent contexts, no-evidence abstention, graph API:
.\.venv\Scripts\python -m evaluations.run_acceptance
# Real model inference (local Ollama or configured OpenAI), at most four calls:
.\.venv\Scripts\python -m evaluations.run_acceptance --live --output docs/local-model-acceptance.json
```

Local checks do not establish live generation quality. The live command checks a
cited comparison, an unanswerable question, a focused plan, and a comparison plan.
Full responses stay in ignored `data/acceptance/` for human semantic review.
See [Day 8–9 implementation and limitations](docs/day-9-corpus-and-planning.md).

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
research plan. See [the Day 10 guide](docs/day-10-retrieval-tools.md) for budgets,
logging, error semantics and the measured local-service smoke check.
