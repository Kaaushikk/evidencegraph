# Research answer API

`POST /research/answer` accepts a question and the same optional planning
mode and limits as `POST /research/plan`. It plans and searches, retries gaps,
assembles exact citation excerpts, and checks each generated claim against its
cited passages. The response includes the answer or an explicit abstention,
source records, and the run trace. A comparison with multiple named papers
requires retained citations from all those papers. Use the run ID to inspect
snapshots at `GET /research/runs/{run_id}`.

The optional `expand_parent` request flag (default `false`) uses the full
original passage around each selected search window for answer evidence. The
server verifies the corpus, parent identity and exact matching text before
expansion. It retains the matching window and rank metadata, reapplies both
existing context caps, and uses the actual supplied parent for excerpt
selection, quote validation and claim checks. The response records the context
policy. A missing or mismatched parent produces an explicit abstention without
generation. Expansion makes no additional search or model calls by itself.
For expanded contexts only, an invalid set of claim-support decisions can
trigger one repair request within the existing model, token and wall-time
budgets. Its schema requires a separate field for every eligible claim.
The repair receives the same evidence and retains claims only when the
complete decision set is valid and marks them supported. The support report
records `repair_attempted`. Missing or invalid repair results continue to
withhold the unassessed claims.

The optional `focus_papers` flag selects a paper-focused retrieval strategy for
model-planned questions. Recognized paper names in the original question and
research plan determine document filters. The workflow searches each paper using
hybrid retrieval over the full paper, hybrid retrieval over its opening two
pages, and keyword retrieval over the full paper, subject to the existing run
limits. It also searches the collection for topics outside the named papers.
Candidate passages are deduplicated and interleaved. Expanded parent passages
can be reranked by the model before up to ten are supplied to answer generation.
The synthesis prompt uses the original question so additional planner coverage
targets cannot make the model demand unrequested facts. When the
draft reports evidence gaps, a bounded answerability check evaluates whether its
claims provide the requested result. Citation and evidence-support validation
still apply. All model calls share the existing output and wall-time budgets.
For focused answers, a paper's own explicitly stated result and generic RAG
references can be retained for the semantic verifier. A named method can also
be addressed by a cited result reported in another named comparison paper when
the quotation explicitly identifies that method. Generic RAG framework mentions
do not automatically require citations to the original RAG research paper.

The separate optional `review_answer` flag requests a full draft revision using
the same supplied excerpts. Development results showed a quality tradeoff, so
this flag remains experimental and defaults to false.

```json
{"question":"Compare the retrieval strategies of Adaptive-RAG and FLARE.","focus_papers":true,"expand_parent":true}
```

The request returns HTTP 504 when its wall-time allowance expires. The scheduler
does not start another search or model call after the deadline. A synchronous
operation already dispatched can finish in the background, and late answers are
discarded. At most two full research requests can occupy workers at once.
Model calls and output tokens share the run budget across planning, generation,
and verification.

The [live acceptance report](research-acceptance-results.json) records a
multi-paper Reflexion/IRCoT run with follow-up searches and checked citations
from both papers. The automated tests also cover an explicit evidence gap
without invoking the model, the HTTP deadline during an in-flight search,
and a retrieved passage containing instructions. That last test uses a mock
model to check that source instructions stay in the evidence payload and
that the answer schema rejects a citation ID outside the supplied excerpts.

```powershell
.\.venv\Scripts\python -m evaluations.run_research_acceptance
```
