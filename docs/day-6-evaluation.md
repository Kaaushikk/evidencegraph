# Day 6: evidence-based development evaluation

## Scope

The original ten-question checks only asked whether the expected paper appeared among
the first five results. This milestone adds a 20-question development set with explicit
reference points and supporting spans in the pinned, locally extracted corpus:

- 10 single-document questions.
- 6 multi-document questions.
- 4 questions expected to require abstention.
- 24 evidence groups across the 16 answerable questions.

Labels were prepared and reviewed by the assistant using paper-filtered hybrid search
to seed candidate passages. They are **not independently human-reviewed**, exhaustive,
or held out. This candidate-selection process can favor hybrid retrieval. A human
review and independently authored held-out set are still required before using these
results as evidence that one architecture is better.

The questions and anchors were fixed before measuring this development comparison.
Source references store IDs and physical page/character offsets rather than copies
of copyrighted passages. Reference answer points are short paraphrases. Related
questions reuse evidence families; keep those families together in any future split
to avoid leakage. Do not move these development questions into the final held-out set.

## Run and review

```powershell
.\.venv\Scripts\python -m evaluations.run_development
.\.venv\Scripts\python -m evaluations.run_development --inspect dev-11
```

The evaluation is retrieval-only and makes no paid model requests. Inspect mode
prints the labeled evidence directly from the local corpus without searching.
The normal runner saves `docs/development-retrieval-results.json`; use `--output`
for another report and `--top-k` to choose 1-20 results. The default is 5.

The runner validates the corpus checksum, every evidence reference, and the feasibility
of retrieving each anchor within at least one indexed window. A label that points to
another corpus, a quarantined/missing passage, an invalid offset, or an anchor crossing
all available windows fails validation instead of silently lowering the score.

## Metrics

An evidence group represents one required part of an answer. Each group contains
one or more annotated alternatives. A group counts as covered only when a returned
window matches the document and page and contains the entire annotated absolute page
span. The stored passage ID locates the annotation's origin; an overlapping passage
containing the same span also counts. Retrieving another part of the right paper is
not enough.

The report includes:

- Annotated evidence groups covered / total, and micro coverage across groups.
- Answerable questions with all annotated evidence groups covered.
- Mean source-paper coverage, to expose the gap between finding a paper and evidence.
- Per-question missing groups and result IDs, page numbers, offsets, and scores.
- Dataset hash, corpus/index identifiers, annotation status, and top-k.

These are **coverage of known annotated spans**, not complete relevance Recall@5,
precision, answer correctness, semantic citation support, or a hiring-quality benchmark.
An unlabeled alternative passage may be just as useful, so a missed anchor is a review
candidate rather than proof the result is irrelevant. Evidence span length and the
windowing strategy also influence coverage. Timings are diagnostic only because model
warmup and query-cache state differ between modes.

Unanswerable cases are returned in the report but excluded from retrieval-coverage
denominators. A search engine returning hits does not tell us whether answer generation
will abstain. That requires a live model evaluation, which remains separately tracked.

## Day 5 continuation

The resumed live comparison again returned `credit_balance_exhausted`. No successful
live generation was claimed. This does not block retrieval evaluation. The existing
answer smoke report is preserved, and model output quality remains pending credit.

## Recorded development results (top 5)

| Mode | Annotated groups covered | Questions covering all groups | Mean expected-paper coverage |
|---|---|---|---|
| Dense | 4 / 24 | 2 / 16 | 81.25% |
| Keyword | 8 / 24 | 5 / 16 | 93.75% |
| Hybrid | 8 / 24 | 5 / 16 | 93.75% |

The comparison exposes a large gap between finding expected papers and retrieving
the particular labeled spans. It does not establish that all unmatched results lack
support: alternatives are incomplete, and candidate selection was seeded by hybrid
retrieval. Before treating a missed group as a retrieval defect, inspect the returned
text for an equally valid alternative. Do not tune labels just to raise a score.
Any later additions should get a new dataset version and a separate report.

The metric was tested to count overlapping parent passages when they contain the
same absolute page span. It does not require the same ingestion passage ID as the
annotation, which would incorrectly penalize overlapping chunks.

Next, review missed groups and propose additional valid annotations without treating
them as held-out labels. Then expand the reviewed development cases and implement the
bounded planning/retrieval workflow. Reserve new, independently authored questions for
the later final comparison, including genuine conflicting-evidence cases.
