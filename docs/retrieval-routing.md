# Bounded retrieval routing

Create a run with `POST /research/plan`, then send
`POST /research/runs/{run_id}/retrieve` with no request body. The LangGraph loop
selects at most one search per uncovered subquestion in a round. It tries the
planner's queries first, then forms shorter keyword queries from the subquestion's
own terms. Search results and tool errors retain the subquestion ID. The coverage
assessment can therefore use successful follow-up searches even when their
queries were absent from the original plan.

The loop skips previously attempted search terms across modes and subquestions.
It records each round, tool result, and the final `retrieval_stop_reason` in the
run history. It stops on provisional coverage, exhausted round/search/tool/time
budget, or lack of a distinct query. Repeating the route request returns the
recorded final snapshot without additional searches. Manual tool calls are still
available within the run budget and update the assessment.

The round, search and tool caps are enforced before dispatch. The time budget
prevents new work after the deadline. An individual synchronous search already
in progress can overrun the deadline. Retry planning uses deterministic query
rewrites and makes zero additional generation calls. The [exact-term coverage rule](evidence-coverage.md)
still applies, and a retrieval stop returns gaps and candidates for later
answer generation.

The [real-index report](retrieval-routing-results.json) records a covered question
that stopped after one round and a deliberately missing-evidence question that
retried before stopping with an open gap. The test suite also exercises
retry-to-coverage, request replay, deduplication and the configured caps.

An API regression test indexes a passage with a synthetic search instruction and
confirms that the passage is returned as data. The follow-up query still comes
from the original question, the plan and limits stay intact, and the trace records
the remaining evidence gap and stop reason. This check covers retrieval routing.
Answer generation uses a separate path.
