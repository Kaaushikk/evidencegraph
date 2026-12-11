# Day 11 — December 11, 2026

The plan response initializes evidence coverage for each subquestion.
`GET /research/runs/{run_id}` exposes the updated assessment in each snapshot
after a retrieval tool call. Each row shows its subquestion ID, matching search
call IDs, candidate source spans and one of five statuses.

| Status | Meaning |
|---|---|
| `not_searched` | No recorded search matches a query in the plan for this subquestion |
| `search_failed` | All matching searches failed |
| `no_hits` | A matching search succeeded, and none returned hits |
| `weak_match` | Hits exist, but none passes the coverage rule |
| `candidate_found` | At least one source span passes the coverage rule |

The rule requires every non-stopword question term to appear in a single search
window or its explicitly fetched parent. Query matching ignores case and
whitespace. The assessment retains candidate passage IDs, document IDs, pages,
and offsets. A fetch alone cannot cover a subquestion because it needs a matching
planned search to establish provenance. All subquestions need a candidate for
`sufficient` to be true under this policy. Individual gaps are still visible
when another subquestion has candidates.

Exact terms may miss paraphrases or accept a passage that merely mentions the
right words. The output exposes `semantic_support_checked: false` and
`contradictions_checked: false`. Coverage takes no model calls. The API still
uses manually initiated retrieval. Day 12 will turn gaps into bounded follow-up
searches.

The [real-index report](day-11-coverage-results.json) records three successful
API checks on the active corpus: a candidate match, retrieved passages with a
missing term, and an empty result. The automated tests also cover failed and
unrelated searches and a partially covered multi-question plan.
