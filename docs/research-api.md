# Research answer API

`POST /research/answer` accepts a question and the same optional planning
mode and limits as `POST /research/plan`. It plans and searches, retries gaps,
assembles exact citation excerpts, and checks each generated claim against its
cited passages. The response includes the answer or an explicit abstention,
source records, and the run trace. A comparison with multiple named papers
requires retained citations from all those papers. Use the run ID to inspect
snapshots at `GET /research/runs/{run_id}`.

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
