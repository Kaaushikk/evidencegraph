# Date-wise progress through December 9, 2026

Dates below distinguish the planned day from the actual implementation date. Tests
and saved local reports do not replace a funded live model acceptance check.

| Plan day/date | Deliverable | Actual implementation date | Status as of December 9 |
|---|---|---|---|
| 1 — Dec 1 | Repository, configuration, FastAPI, Compose and health | Dec 1 | Implemented; real service checks rerun Dec 9 |
| 2 — Dec 2 | Traceable ingestion, initial ten papers, expand toward 30–50 | Dec 2; expansion Dec 9 | 30 papers ingested; 19 pages quarantined |
| 3 — Dec 3 | Token-bounded embeddings and dense retrieval | Dec 2; new index Dec 9 | Implemented and evaluated |
| 4 — Dec 4 | BM25 and hybrid retrieval | Dec 3; new index Dec 9 | Implemented and evaluated |
| 5 — Dec 5 | Grounded `/ask`, inspectable citations and comparison acceptance | Dec 4; local acceptance Dec 9 | Local comparison smoke passed; semantic review still open |
| 6 — Dec 6 | Twenty development cases and evidence-span evaluation | Dec 5; expanded rerun Dec 9 | Saved results; assistant-reviewed labels still need human review |
| 7 — Dec 7 | Evidence-gap review, context experiment and baseline tag | Dec 7; tag catch-up Dec 9 | Reports saved; historical code baseline tagged with live-check limitation |
| 8 — Dec 8 | Typed graph state, inspect after each node | Dec 9 | Implemented and tested; RAM snapshots, no durable persistence yet |
| 9 — Dec 9 | Structured 1–3-subquestion planner | Dec 9 | Implemented; real local focused/comparison planning smoke passed |

The Day 1–9 implementation backlog is caught up. A later December 9 switch to local
Ollama/Qwen3.5 9B removed the API-credit dependency. All four local real-model smoke
checks passed; that does not establish semantic correctness. Independent evidence review
and a semantic attribution issue remain open. The review worksheet is prepared,
with no independent-review claim. Week 2 retrieval tools/loops and later evaluation,
persistence/UI/deployment work are not due by December 9 and are not marked complete.

December 9 verification after local-provider integration: 147 automated tests passed;
Ruff lint/format and Git whitespace
checks passed. Real PostgreSQL/Qdrant readiness, all three search modes with parent
contexts, no-evidence abstention without generation, planning API and node snapshot
checks passed (`day-9-acceptance.json`). The source-paper smoke check is a heuristic;
evidence-span coverage is reported separately and remains low.

Historical baseline: `v0.1` points to the December 7 ten-paper implementation and its
saved evaluation/context reports. It is a code/retrieval baseline; live model acceptance
was unavailable. The expanded 30-paper reports have separate filenames and identities.

The four-week target remains December 28. Completion requires the project acceptance
criteria, not reaching that date. Reminder stopping and the one-day-ahead planning
notice should continue to follow the agreed project plan and verified completion.

## December 10 human-review follow-up

The user completed review of all six claims in the sample generated comparison:
five supported with retained caveats, one contradicted (claim 4). The attribution
error remains a generation issue; documenting its correction does not fix future output.

The user also completed the 20-question expected-answer review against supplied
excerpts, consulting two external AI review tables and personally confirming the
combined assessment. Outcomes: 13 supported, 4 appropriate abstentions and 3 partly
supported cases requiring revision or fuller context (dev-11, dev-14, dev-15).
See `evaluations/development-review.csv` and `evaluations/development-review.json`.
The human review pass is complete; approval of every label and full-corpus absence
verification are not claimed. The original dataset and measured reports remain frozen;
the sidecar records the current review and identifies its dataset by checksum.

### December 10 proposed corrections

Revised expected answers for dev-11/14/15 are prepared in a separate v2 candidate,
including a validated new ReAct page-1 information-gathering anchor. They await the
user's confirmation; the original partial-support verdicts remain unchanged.

A limited citation-attribution guard is implemented at `/ask/verified`. In the frozen
human-reviewed sample it withholds contradicted claim 4 and also supported claim 5
whose quote uses an ambiguous baseline alias. It does not establish general semantic
accuracy. A fresh local generation check timed out after Ollama reverted to CPU-only;
that failed check is saved rather than marked passed. Full model-independent semantic
verification and Day 10's typed retrieval tools are not claimed by this correction work.

### December 10 scheduled milestone: retrieval tools

Day 10's four typed tools are now implemented: semantic, keyword, hybrid search and
fetch_passage. Inputs, results/errors, source identities and budget counters are logged
in inspectable run snapshots. All eight real local-service smoke checks passed without
generation, and the full suite passes 185 tests. See `day-10-retrieval-tools.md` and
`day-10-tools-results.json`. This supersedes the earlier note that tools were unfinished.

The tools are manually callable over a planned run; automatic graph routing, gap
assessment and re-search are still upcoming. The GPU-dependent generation retry and
human confirmation of the three revised answer keys remain separate open items.

### December 10 GPU/live-check follow-up

The RTX 4080 became available again. After restarting and preloading Ollama, the model
reported full GPU placement and the real `/ask/verified` HTTP retry passed. The guard
withheld claims 4 and 5, retained four claims, and made no extra generation calls.
The earlier CPU timeout is preserved separately. This clears the GPU-dependent smoke
check blocker; it does not establish semantic accuracy. Human review of the three
revised expected answers remains pending.


## December 10: human review follow-up completed

The user approved the dev-11, dev-14 and dev-15 follow-up reports. The approved development-expanded-v2 set incorporates the wording caveats and direct IRCoT/ReAct method excerpts. Review provenance and scope are recorded in evaluations/review-followup.json; v1 and candidate results remain historical. Together with the successful GPU-backed live check, this closes the two presence-dependent items from this session. Broader agent implementation, semantic verification and project completion remain pending.
