# Day 7: review evidence gaps and test parent-passage context

## Finding

Some retrieved windows select a useful original passage but omit its annotated
supporting sentence. This is a context-delivery issue rather than evidence that the
paper is absent from the corpus. Many other misses remain ambiguous: an unlabeled
alternative could be valid, or ranking could have selected the wrong part of a paper.
The Day 6 labels are unchanged and still need independent human review.

## Optional baseline improvement

`expand_parent=true` adds the full original ingestion passage to each selected hit.
The matching window's ID, text, offsets, score, and order remain intact. The extra
record is explicit in `context_passage`, with its own text and page offsets.

```json
{"query":"What decisions do Self-RAG reflection tokens represent?","mode":"hybrid","expand_parent":true}
```

The option works in `POST /search` and `POST /ask`; the latter uses `question` instead
of `query`. For the CLI:

```powershell
.\.venv\Scripts\python -m backend.retrieval search "Self-RAG reflection tokens" --mode hybrid --expand-parent
.\.venv\Scripts\python -m evaluations.run_context_ablation
```

The default remains window-only. Expanded context is experimental: it can provide
missing details, but also supplies more irrelevant text and may increase generation
cost or distract the model. It does not add an agent loop, replan a query, re-embed
text, reindex documents, or change the ranking.

Parent data is loaded lazily from the checksum-validated corpus. Corpus identity must
match the index, and the window's document, page, PDF checksum, offsets, and exact
text must agree with its parent. A mismatch fails closed. An expanded response uses
a copy of the parent so consumers cannot mutate the cached source record.

## Answer and citation behavior

When expanded, the model receives `source.context_passage.text`. Otherwise it receives
`source.text`, the original matching window. Quote checks use exactly that supplied
context. A quotation outside the matching window is accepted only when it is present
in the explicitly expanded parent that was supplied to the model.

The context builder still enforces the configured serialized-payload character budget.
An oversized parent is skipped as a whole, rather than silently truncated. Sources
retain both the matching window and the optional parent context for inspection.
Responses record `context_policy` as `matched_window` or `parent_passage`. The prompt
template remains `grounded-baseline-v1`; comparisons must also record the context policy.
Similarity scores describe matching windows, not the extra parent text.

## Frozen-ranking development comparison

The runner reuses Day 6's stored top-five hits instead of running new searches.
It checks the dataset hash, corpus/index identity, and indexed window metadata.
Both policies go through the same 18,000-character answer-context budget. It then
scores only the context actually selected by the context builder.

| Mode | Matching-window groups | Parent-context groups | Mean payload characters, window / parent |
|---|---|---|---|
| Dense | 4 / 24 | 6 / 24 | 4,747 / 6,282 |
| Keyword | 8 / 24 | 10 / 24 | 5,712 / 6,339 |
| Hybrid | 8 / 24 | 9 / 24 | 5,397 / 6,290 |

Means include all 20 development cases. Coverage includes the 24 annotated groups
across 16 answerable cases; the four unanswerable cases are not scored for abstention.
`docs/context-ablation-results.json` includes per-case recovered groups and remaining
gaps. For example, parent context recovers the Self-RAG anchor in `dev-06` for keyword
and hybrid search. Dense context also recovers Reflexion anchors in `dev-02` and `dev-11`.

This is a small, assistant-reviewed development ablation, not an independently
validated answer-quality result. It uses more context characters, and does not match
input-token budgets between policies. No generation or paid API calls are involved.
Remaining misses require alternative-evidence review before changing annotations or
claiming the retrieval is wrong. The low overall coverage is not solved by expansion.

## Validation and next steps

Tests cover exact parent provenance, missing/wrong corpus handling, preserved ranking,
budget limits, quote validation against supplied context, source-cache isolation, and
one-stage retrieval/generation behavior. Existing defaults remain covered by the suite.

Live generated-answer verification remains pending the earlier API-credit blocker;
no live quality result is inferred from this context experiment. Next, inspect valid
alternative evidence and implement the planned typed, bounded research workflow.
