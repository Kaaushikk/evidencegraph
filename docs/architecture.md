# EvidenceGraph architecture

EvidenceGraph separates document preparation, interactive research and evaluation.
The application runs on a host Python process with a React frontend. PostgreSQL
and Qdrant run in dedicated Docker containers. Ollama is a local model server;
the optional OpenAI provider uses the same structured-generation interface.

## Data preparation

```mermaid
flowchart TD
    A[Versioned manifest and PDF SHA-256] --> B[Download or validate cached originals]
    B --> C[Page extraction and quarantine checks]
    C --> D[Page-local overlapping passages]
    D --> E[Immutable corpus snapshot]
    E --> F[Token-safe overlapping windows]
    F --> G[CPU MiniLM embeddings]
    F --> H[Corpus-fitted BM25 sparse vectors]
    G --> I[(Qdrant hybrid collection)]
    H --> I
    F --> J[Source, page and offset metadata]
    J --> I
```

`backend/ingestion` validates each versioned PDF and extracts physical PDF pages.
Passages retain stable IDs, document and URL provenance, file hashes and original
character offsets. Pages that fail extraction-quality checks are quarantined.
The expanded corpus contains 30 papers, 571 pages and 2,309 passages with 19
quarantined pages. `backend/retrieval` creates 3,755 windows respecting the
256-token encoder limit and stores normalized 384-dimensional dense embeddings
and BM25 sparse vectors in a single versioned Qdrant collection. The embedding
model is `sentence-transformers/all-MiniLM-L6-v2` at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The local SQLite vector cache is
keyed by encoder signature and text. Hybrid retrieval combines rankings using
reciprocal rank fusion with k=60. The index and corpus IDs identify immutable
inputs and retrieval configuration, and requests validate those identities.

## Research execution

```mermaid
flowchart TD
    A[User question and run limits] --> B[Validate typed state]
    B --> C[Structured research plan]
    C --> D[Choose next bounded searches]
    D --> E[Execute allowlisted tools]
    E --> F[Assess provisional coverage and gaps]
    F --> G{Continue within limits?}
    G -->|Yes| D
    G -->|Stop| H[Select and validate source context]
    H --> I{Usable excerpts?}
    I -->|Yes| J[Generate claims using allowed excerpt IDs]
    J --> K[Materialize quotes and validate citations]
    K --> L[Attribution and claim support checks]
    L --> M{Supported answer available?}
    M -->|Yes| N[Cited answer and trace]
    M -->|No| O[Explicit abstention and trace]
    I -->|No| O
```

`backend/agents/service.py` implements LangGraph initialization, planning, and
retrieval routing. `ResearchState` and the tool contracts are Pydantic models.
The planner produces one to three subquestions with distinct search queries.
The default router checks lexical coverage of the subquestions and chooses
unused queries from the plan or compact keyword variants. Tool failures are
recorded in state. The focused policy used by the web interface searches named
papers using hybrid retrieval across the paper and its first two pages, and
keyword retrieval across the paper. A collection-wide fallback allows retrieval
for additional topics. Each path stops on coverage, lack of unused queries or
the configured round, search, tool or wall-time budget. Focused search can
continue past provisional lexical coverage while its allowed variants remain.

`backend/agents/workflow.py` orchestrates the retrieval graph and synthesis.
It deduplicates and balances selected passages, optionally validates and expands
parent passages, and can rerank paper-focused candidates with a bounded model
call. The answer model sees the original question and constrained excerpt IDs.
The server materializes each selected excerpt as the exact source quotation,
validates its source identity and applies named-method attribution and semantic
claim support checks. With expanded context, one bounded repair of an invalid
support decision is available. Claims flagged or unassessed by the pipeline
are withheld. The resulting answer retains source IDs, paper/page links,
character offsets, limitations and the coverage/verification summaries.

| Component | Implementation |
| --- | --- |
| API and admission | `backend/main.py`, `backend/http_limits.py` |
| State, graph and routing | `backend/agents/models.py`, `service.py`, `routing.py`, `assessment.py` |
| Synthesis, passage selection | `backend/agents/workflow.py`, `passage_selection.py` |
| Allowed tool calls | `backend/tools/models.py`, `service.py` |
| Exact citations and verification | `backend/answers/excerpt_citations.py`, `service.py`, `verification.py`, `support.py` |
| Model transports | `backend/answers/provider.py`, `ollama.py` |
| Persistence | `backend/agents/sessions.py` |
| UI | `frontend/src/App.tsx`, `api.ts`, `ActionTrace.tsx`, evidence components |

## Sessions and progress

The synchronous `/research/answer` endpoint and benchmark runners use the same
workflow, with process-local inspection history. The browser uses an asynchronous
durable session API and supplies a UUID. PostgreSQL stores a request, status,
revision, cumulative checkpoint and completed response. A per-session advisory
lock prevents duplicate workers, and repeated creation with an identical ID and
request is idempotent. A checkpoint persists after planning, round allocation,
completed tool calls and model budget updates. The answer and final checkpoint
commit together. The event stream sends revisions and recorded action summaries.
When the browser refreshes, it reads the saved session and resumes observing it.
An interrupted worker releases its lock and the user can resume with the remaining
budget. Previously completed searches are retained. See [session API details](research-api.md).

Run limits are at most three retrieval rounds, eight search calls, sixteen tool
calls, six model calls and 12,000 output tokens. The default API wall budget is
120 seconds, the workspace uses 180 seconds, and requests may choose up to 300
seconds. There are two shared expensive-operation slots per API process. The
trace contains decisions, tool arguments, results, errors and counts. It does
not require the model's private reasoning. See [reliability and security](reliability-and-security.md)
for local HTTP and credential protections.

The [baseline](grounded-answers.md) exposes `/ask` for fixed retrieval and a
single generation call. The controlled comparison uses the shared research
answer path with fixed one-search arms so generation and claim checking are
matched across the experimental conditions.
