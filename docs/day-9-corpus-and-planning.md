# Catch-up through December 9, 2026

## Expanded corpus

The original ten-paper snapshot and all its reports are preserved. The active manifest
is now `corpus/expanded.json`: 30 pinned PDFs, 571 physical PDF pages, 2,309 usable
passages and 3,755 token-bounded windows. Nineteen pages are quarantined by the existing
control-character quality check; no quality threshold was weakened to reach 30 papers.
There are no blank or low-text pages in the extraction report. Extraction is not OCR,
layout reconstruction or comprehensive mathematical/table transcription. pypdf emitted
optional fontTools warnings for some fonts; this does not establish all other pages
are perfect. Spot-review source PDFs when interpreting evidence.

Added topics include reasoning search, active/adaptive retrieval, hierarchical retrieval,
dense and late-interaction retrieval, citation generation and factuality evaluation.
Titles were checked against the pinned arXiv metadata before downloading PDFs; hashes
were frozen after download. Full PDFs and extracted texts remain local and ignored.

- Corpus: `10f64ccac63037d47b182f54a174aa378847d1a44b5543380ce692eda5d86b18`.
- Index: `d6c522bc6d3d08312f5209922b2fcc9ad829076b82730d7bbbf5136b5c0039d9`.
- Reports: `expanded-ingestion-report.json`, `expanded-index-report.json`.

`development-expanded.json` copies the original 20 questions and 24 evidence groups
onto the expanded corpus. The original source IDs and character anchors are unchanged;
the runner validates them against the new snapshot and indexed windows. These questions
cover the original ten papers. They do not measure new-topic coverage or held-out quality.

| Mode | Ten-paper window coverage | 30-paper window coverage | 30-paper parent coverage |
|---|---:|---:|---:|
| Dense | 4/24 | 3/24 | 5/24 |
| BM25 | 8/24 | 8/24 | 10/24 |
| Hybrid | 8/24 | 8/24 | 9/24 |

These are coverage of known positive spans, with incomplete assistant-reviewed labels.
They are not exhaustive relevance recall or answer accuracy. The four unanswerable
cases are excluded from retrieval denominators. Added distractors can hurt dense search;
expansion alone is not an improvement. Parent context adds characters and remains optional.

The default evaluation commands now use the expanded dataset and separate report paths.
Historical reports are retained unchanged. To reproduce a historical evaluation, restore
the original corpus and index together and pass its original dataset/baseline/output paths
explicitly. Do not compare reports without checking corpus, index and dataset identities.

## Day 8: typed graph state

`backend/agents/models.py` defines request, plan, searches, evidence assessment,
limits, remaining budget, errors, answer/citations and metrics. Pydantic rejects unknown
fields and validates schema boundaries. `PlanningService` runs a real LangGraph
`START -> initialize -> plan -> END`. Initial state and each node's output can be read
through `GET /research/runs/{run_id}`. Snapshots are copied to prevent consumer mutation.
The last 100 completed or blocked planning runs are held in RAM per service instance.
They do not survive a restart, support resumption, or coordinate across API workers.

## Day 9: structured planner

`POST /research/plan` accepts a question, planner mode and limits. Model mode selects
local Ollama or the optional official OpenAI Responses client, with the `ResearchPlan`
schema, zero automatic retries and no tools. The OpenAI branch uses `store=false`.
The system prompt asks for one subquestion on focused tasks
and 2–3 only for distinct evidence needs. Each subquestion has 1–2 queries and a dense,
keyword or hybrid strategy. The model does not retrieve, answer or verify evidence yet.

The service rejects repeated IDs, questions and normalized queries; more than three
subquestions; more planned searches than allowed; and late or over-token-budget results.
It bounds the provider timeout by the remaining planning wall time and caps requested
output tokens. Unknown failed-call output usage reserves the full requested output cap
conservatively. These are request/model-call/output-token safeguards, not measured dollar
cost accounting or an input-token cap. Retrieval-round/search-call counters are typed
placeholders until Days 10–12 implement execution and stopping rules.

Malformed plans, quota failures and missing credentials produce a blocked state, not a
successful plan or automatic fallback. Action traces expose node outcomes, not private
chain-of-thought. The question is passed as untrusted JSON data. `single_question` is an
explicit no-model mode that preserves the question as a single hybrid query; it does
not demonstrate intelligent decomposition.

Tests cover real graph transitions, snapshot isolation, 1/2/3-subquestion structured
outputs using mocks, invalid/repeated plans, provider failures, budget boundaries,
HTTP routes, and official SDK schema parsing through mocked HTTP. Those tests verify
implementation behavior, not live planning quality or resistance to all prompt injection.

## Remaining acceptance gates

Later December 9 update: local Ollama with Qwen3.5 9B Q4_K_M now passes the four real
model smoke checks without API credit. The earlier OpenAI credit failure below is a
historical result, not a blocker for local use. See `local-model-acceptance.json` and
`local-runtime-report.json`. An assistant sample review still flags an attribution
issue, so neither semantic accuracy nor independent review is marked complete.

On December 9, the real comparison-generation retry returned HTTP 429 with
`credit_balance_exhausted`; see `day-9-live-check.json`. The configured key is present.
Model-planner live behavior is also unverified because it uses that same account.
Do not count either acceptance gate as passed based on mocks or offline mode.

When API credit is available, run:

```powershell
.\.venv\Scripts\python -m evaluations.run_acceptance --live --output docs/day-9-live-acceptance.json
```

This makes at most four model calls and stops at the first failing gate. Review the
local full responses in `data/acceptance/` to judge actual answer support, completeness
and usefulness of decomposition; matching quotations alone does not prove entailment.

`evaluations/development-review.csv` contains 20 blank reviewer rows. An independent
reader should inspect each case with `python -m evaluations.run_development --inspect dev-01`,
open the corresponding pinned PDF, check reference support and answerability, and add
missing alternatives or corrections. Record reviewer/date/verdict before changing the
annotation-review status. Preparing this packet does not complete independent review.

The next scheduled development task is Day 10, December 10: typed search/fetch tools
and logged tool results. Autonomous re-search and semantic claim verification remain
future planned work.
