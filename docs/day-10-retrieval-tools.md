# Day 10 — December 10, 2026: typed retrieval tools

## Implemented and verified

Four read-only tools are exposed through one allowlisted, discriminated request schema:

| Tool | Arguments | Result |
|---|---|---|
| `semantic_search` | query, top_k, optional document_id | Dense cosine search windows and source/page provenance |
| `keyword_search` | same | BM25 results; no dense encoder is loaded |
| `hybrid_search` | same | Dense/BM25 reciprocal-rank fusion results |
| `fetch_passage` | canonical passage_id | Full original parent passage and pinned corpus/index IDs |

Search arguments allow queries up to 1,000 characters and top_k from 1 to 10.
The existing dense encoder's token limit also applies. Tool names fix retrieval mode;
callers cannot override it through extra arguments. Fetch accepts only
`passage-` followed by 64 lowercase hexadecimal characters. It does not accept a path,
URL, shell command or external resource. Unknown IDs return a typed 404 error.
Passages are returned as data; tool wrappers do not execute their text as instructions.

The implementation reuses the existing index and fixed embedding model. No new model
API, inference engine or dependency was added. Dense/hybrid tools use CPU embeddings;
the local GPU generation blocker does not prevent this milestone's checks.

## API and state

1. Create a plan with `POST /research/plan`. Explicit `single_question` mode creates
   a zero-model-call plan suitable for testing the tools.
2. Send a typed call to `POST /research/runs/{run_id}/tools`, for example:

```json
{"tool":"hybrid_search","arguments":{"query":"Reflexion feedback memory","top_k":5}}
```

3. Use an actual returned passage ID in a `fetch_passage` call.
4. Read `GET /research/runs/{run_id}` to inspect snapshots and source IDs.

Each admitted call creates a UUID audit record with typed input, result or sanitized
error, execution duration and `generation_calls=0`. A state snapshot appends the record,
adds a trace event, updates search/tool counters, records search history and deduplicates
retrieved parent IDs. A successful first call pins corpus and index identities; later
calls cannot mix another index into the same run. Errors are recorded and exposed with
their appropriate HTTP status. Backend exception bodies and credentials are not echoed.
Schema-invalid HTTP bodies are rejected with 422 before tool execution and do not
consume run budget or create tool records. Missing/blocked runs likewise do not execute.

Fetch loads the checksum-validated immutable corpus snapshot and requires its identity
to match the index. Cached parent records and returned snapshots/results are isolated
through copies. The cache is process-local and pins the validated snapshot; restart
the service when changing the active corpus/index rather than modifying snapshot files.

History remains in RAM for the latest 100 runs, not PostgreSQL. Tool calls are serialized
within a planning-service instance so concurrent requests cannot overspend a run's budget.
This prototype does not coordinate workers or provide durable resume/streaming.

## Limits and stopping semantics

`RunLimits` now includes `max_tool_calls` (default/max 16) in addition to the existing
eight search attempts. Fetches consume total tool calls, not search calls. Failed search
attempts consume search budget. A search-budget refusal is recorded and consumes total
tool budget; fetch can still proceed while total budget remains. Once total budget is
exhausted, further calls are refused with 429 without growing the audit history.

Tool execution time is deducted from the run's remaining execution-time allowance;
idle time between manual HTTP calls is not counted. The check prevents subsequent calls
after exhaustion but does not interrupt an in-flight CPU embedding operation. It is
not a hard end-to-end wall-clock deadline. Real interruptible stopping/routing remains
later work. Retrieval-round counters are unchanged until that routing is implemented.

No automatic plan execution, evidence sufficiency judgment, retries, replanning or
synthesis has been added to the graph. Successful tool use sets status `researching`;
it does not declare the research question answered or the project complete.

## Validation

The full suite passes **185 tests** after this change. New cases exercise all four tools
against an in-memory Qdrant index, search/fetch provenance, missing passages, checksum
failure, index pinning, sanitized startup/runtime errors, request allowlisting, run
traces, budgets, concurrent-call accounting and API schema validation.
The planner also limits proposed searches by the smaller of the search and total-tool budgets.

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m ruff format --check .
.\.venv\Scripts\python -m evaluations.run_tools
```

The real-service smoke report is `docs/day-10-tools-results.json`. All eight checks
passed using the active 30-paper corpus: readiness, three search modes, exact fetch
round-trip provenance/text, logged missing passage, rejected unknown tool, and run
history/counters. The sample run ends with five recorded calls, three searches, and
zero generation calls. No raw paper text is committed in the report.

These checks verify tool behavior and provenance, not retrieval quality or answer
accuracy. The prior three answer-key revisions still await human confirmation. The
earlier attribution-mode GPU blocker was subsequently cleared: the December 10 real
HTTP retry passed with the model fully on GPU. Semantic limitations remain documented
in the separate attribution report.
Next scheduled milestone: Day 11 evidence coverage and gap assessment.
