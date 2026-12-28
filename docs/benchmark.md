# Research question benchmark

For a fresh evaluation, use the [reproduction guide](benchmark-methodology.md).
It includes setup checks, new audit paths, metric definitions and a command to
verify the published per-case totals without generation.

The benchmark contains 20 [development questions](../evaluations/development-expanded-v2.json)
for tuning and 80 [comparison questions](../evaluations/benchmark-held-out-v9.json).
Across both splits the benchmark has 40 single-paper questions, 30 multi-paper
questions, 20 conflicting-evidence questions, and 10 expected abstentions.
The comparison set's 16 source papers are separate
from the development annotations and the claim-check diagnostic. The original
[52-question set](../evaluations/benchmark-held-out.json) remains the input to
the recorded comparisons below.

The latest [paper-focused retrieval and contextual attribution evaluation](paper-focused-retrieval.md#contextual-attribution-and-question-scope-correction)
produced 71/90 complete supported answers, 9/10 correct abstentions, and 624
exactly validated returned citations on all 100 questions. The report includes
paired control scores, previous experiments, and remaining errors.

Each answerable question has reference answer points and one or more evidence
groups pinned to paper, page, and character offsets. Both source groups are
needed for a multi-paper answer. The expected abstentions cover missing inputs,
unavailable measurements, and unsupported generalizations. Some questions reuse
evidence across a single-paper question and a comparison. Use paper families
when interpreting the results.

The conflicting-evidence questions require two pinned source spans and an
explanation of how the findings fit together. The set covers competing results,
differences in experimental scope, and apparently incompatible claims. The
labels are assistant-authored. The [review record](../evaluations/benchmark-review.json)
tracks user review of all 80 comparison cases, including approved evidence and
wording corrections. The user checked answerable cases against pinned excerpts
and reviewed expected abstentions within the scope of their questions.

The [JSONL export](../evaluations/benchmark.jsonl) adds pinned PDF identifiers
and hashes, plus a field for prior evaluation exposure. It marks the 12
multi-paper questions used repeatedly for answer development as diagnostics.
Twenty other retained questions have already been measured for retrieval.
The 48 questions marked `not_yet_evaluated` had no recorded evaluation runs
before the finalized retrieval comparison.

```powershell
.\.venv\Scripts\python -m evaluations.export_benchmark
```

Validate the labels and recreate their search windows using the cached CPU
encoder:

```powershell
.\.venv\Scripts\python -m evaluations.run_development --dataset evaluations/benchmark-held-out-v9.json --validate-only
```

## Finalized retrieval comparison

The [finalized retrieval results](finalized-benchmark-retrieval-results.json)
score all 80 comparison questions on the pinned index. Exact evidence coverage
requires a returned window to contain the full annotated span. The six expected
abstentions are excluded from these retrieval metrics.

| Mode | Evidence groups at 5 | Evidence groups at 10 | Fully covered at 10 | Fully covered among 48 previously unmeasured questions at 10 |
|---|---:|---:|---:|---:|
| Dense | 10 / 118 | 19 / 118 | 9 / 74 | 5 / 48 |
| Keyword | 38 / 118 | 53 / 118 | 27 / 74 | 18 / 48 |
| Hybrid | 25 / 118 | 34 / 118 | 20 / 74 | 13 / 48 |

Evidence-group Recall@5 and Recall@10 divide the covered groups in the
table by all 118 pinned groups. Mean reciprocal rank uses the first result
covering any pinned group and assigns zero if none qualifies.

| Mode | MRR@5 | MRR@10 |
|---|---:|---:|
| Dense | 0.061 | 0.076 |
| Keyword | 0.288 | 0.309 |
| Hybrid | 0.148 | 0.153 |

Keyword search covered the most pinned evidence overall. At ten hits, hybrid
fully covered 2 of 24 multi-paper questions, compared with 1 for keyword and 0
for dense. The retrieval results measure evidence coverage and leave answer
quality and abstention to the separate answer benchmark.

```powershell
foreach ($k in 5, 10) {
    .\.venv\Scripts\python -m evaluations.run_development --dataset evaluations/benchmark-held-out-v9.json --top-k $k --output "work/finalized-v9-retrieval-top-$k.json"
}
```

Run the paired answer evaluation using the local Ollama model and the same
index. The one-search arm uses the full question and one retrieval round.
The adaptive arm uses model planning and can issue follow-up searches. Both
use the same answer endpoint and citation checks. The local audit records
latency, returned answers, citations, and support checks for each arm and
resumes from completed arms.

```powershell
.\.venv\Scripts\python -m evaluations.run_finalized_answers
.\.venv\Scripts\python -m evaluations.run_finalized_answers --summary-only
.\.venv\Scripts\python -m evaluations.grade_finalized_answers
```

The grader reviews each answer against the reference points and its quoted
evidence. It sees anonymous answers in alternating order. The same local
model generates and grades the answers, so these completeness scores are
provisional. The summary's abstention and exact citation checks are mechanical.

### Finalized answer results

The [paired answer results](finalized-benchmark-answer-results.json) cover all
80 comparison questions with Qwen3.5 9B on an RTX 4080 Laptop GPU. Both arms
completed all requests. The model-graded rows use 74 answerable questions
and 139 reference points per arm.

| Measure | One search | Adaptive |
|---|---:|---:|
| Answers with validated citation references and quotes | 65 / 74 | 69 / 74 |
| Questions with all pinned evidence available in the answer sources | 13 / 74 | 24 / 74 |
| Expected abstentions returned | 6 / 6 | 6 / 6 |
| Supported reference points, model-graded | 66 / 139 | 91 / 139 |
| Complete answers without unsupported claims, model-graded | 29 / 74 | 42 / 74 |
| Median end-to-end latency over 80 requests | 9.0 s | 14.2 s |

On multi-paper questions, the judge marked 9 of 24 adaptive answers complete
and supported, compared with 2 of 24 for one search. On conflicting-evidence
questions, the counts were 11 of 20 and 6 of 20. The comparison measures the
combined effect of model planning and extra searches. It uses one run per arm
and includes previously evaluated questions.

The [manual sample review](finalized-answer-manual-review.md) records seven
paired cases and the user-approved verdicts on four disputed claims.

### Matched three-architecture ablation

The three-arm runner evaluates the same finalized 80 questions afresh. Both
fixed arms use the whole question and one search (dense or hybrid). The
adaptive arm uses the existing planner and bounded router, which can select
dense, BM25 and hybrid tools and issue additional searches. All three arms
share the research answer path, exact excerpt selection, context limits,
attribution and support checking, and local model settings. Each fixed-arm
attempt checks the recorded retrieval mode and search count. The request order
rotates across questions. The judge sees anonymous answers in rotating order
and scores against each question's reference points and quoted evidence.

```powershell
.\.venv\Scripts\python -m evaluations.run_finalized_answers --three-way
.\.venv\Scripts\python -m evaluations.grade_finalized_answers --audit work/three-way-v9-answer-audit.json --report docs/three-way-answer-results.json
```

The new audit paths preserve the earlier paired run. Model scores remain
provisional same-model judgments. The scope of the adaptive workflow includes
planning and tool choice as well as extra retrieval. Median and nearest-rank
P95 latency include the entire user request. Output-budget charges include
reservations on unsuccessful model calls and can exceed actual generated
token counts. Per-stage reported usage is kept in the audit. The fixed dense
and fixed hybrid arms isolate the retrieval mode difference within the shared
answer path.

The [measured ablation](three-way-answer-results.json) used Qwen3.5 9B with
the RTX 4080 Laptop GPU and the same corpus and index as the previous run.
All 240 requests were attempted. All successful fixed-arm requests made
exactly one search of their configured mode. The adaptive workflow made
144 hybrid and 160 keyword searches; it made no dense-only searches in this
run. One adaptive request returned HTTP 502 during planning (eval-030).
The original failed outcome is included in the denominator.

| Measure | Fixed dense | Fixed hybrid | Adaptive |
|---|---:|---:|---:|
| Answers with checked citations (74 answerable) | 46 | 64 | 66 |
| Full annotated source coverage (74) | 4 | 13 | 23 |
| Correct abstentions (6) | 6 | 6 | 6 |
| Supported reference points (139), model-graded | 42 | 78 | 101 |
| Complete supported answers (74), model-graded | 13 | 35 | 43 |
| Answers with unsupported claims, model-graded | 18 | 16 | 11 |
| Complete multi-paper answers (24), model-graded | 2 | 8 | 11 |
| Complete conflicting-evidence answers (20), model-graded | 2 | 7 | 9 |
| Median response time over 80 attempts | 6.73 s | 8.50 s | 14.49 s |
| P95 response time over 80 attempts | 17.56 s | 15.15 s | 21.14 s |
| Mean searches per successful HTTP request | 1.00 | 1.00 | 3.85 |
| Mean model calls per successful HTTP request | 1.59 | 1.81 | 2.87 |
| Reported input tokens across successful HTTP requests | 208,316 | 257,786 | 490,023 |
| Reported output tokens across successful HTTP requests | 28,121 | 34,217 | 56,584 |

| Additional support and completion measures | Fixed dense | Fixed hybrid | Adaptive |
|---|---:|---:|---:|
| Returned citations passing exact source and quote checks | 209 / 209 | 305 / 305 | 418 / 418 |
| Draft claims marked supported by the attribution/support pipeline | 139 / 161 | 191 / 222 | 227 / 259 |
| Returned answerable answers with no unsupported claim flagged by the model grader | 28 / 46 | 48 / 64 | 55 / 66 |
| Benchmark tasks completed (complete supported answers plus correct abstentions) | 19 / 80 | 41 / 80 | 49 / 80 |

Draft claim counts include claims the attribution guard flagged and those
the model could not assess. They measure the internal support decisions
before final answer filtering. The returned-citation check is mechanical;
the grader's flag is a separate answer-level faithfulness measurement. An
exact quote can still be insufficient evidence for its claim, as the manual
review found. The task-completion denominator includes all 80 attempts,
including the planning failure.

The single-search hybrid arm recovered more annotated evidence and produced
more complete answers than fixed dense. Adaptive improved complete-answer
counts further, including multi-paper and conflicting-evidence questions,
while increasing time, model usage and searches. Reported tokens sum available
provider usage records from the 80, 80 and 79 successful HTTP requests,
respectively. They exclude missing provider usage, the failed adaptive plan,
and the separate grading pass. Local model calls incurred no hosted-model API
charge; electricity and hardware costs were not measured. These are one-run
results on the same finalized sample, and the [manual review](finalized-answer-manual-review.md)
from the earlier paired run demonstrates that the model judge can miss claims
with overbroad scope.

The [failure analysis](three-way-failure-analysis.md) breaks these results down
by answer outcome, paired gains and losses, retrieval budgets and a generation-free
parent-context replay. It records the rationale for the next context experiment.

### Research parent-passage comparison

The research endpoint now accepts `expand_parent`. Both arms below use the
same adaptive planner, router, answer prompt and claim checks. The parent arm
hydrates the selected windows from the pinned corpus before applying the same
context budgets. Each request independently runs the route rather than reusing
an earlier completed answer. We rotate arm order and use the same local model
for anonymous answer grading. Compare the development set separately from
the previously evaluated comparison set, which is an exposed regression
diagnostic. Coverage in the parent arm scores the actual supplied context;
window-based scores use the original offsets.

```powershell
.\.venv\Scripts\python -m evaluations.run_finalized_answers --context-comparison --dataset evaluations/development-expanded-v2.json --output work/context-development-answer-audit.json
.\.venv\Scripts\python -m evaluations.grade_finalized_answers --dataset evaluations/development-expanded-v2.json --audit work/context-development-answer-audit.json --output work/context-development-answer-grades.json --report docs/research-parent-development-results.json
.\.venv\Scripts\python -m evaluations.run_finalized_answers --context-comparison
.\.venv\Scripts\python -m evaluations.grade_finalized_answers --audit work/context-v9-answer-audit.json --report docs/research-parent-comparison-results.json
```

The [development results](research-parent-development-results.json) and
[comparison results](research-parent-comparison-results.json) record all
200 requests on Qwen3.5 9B, with the same corpus/index, 18,000-character
context cap, and 16,384-token model context. Both reports retain per-question
answers' status, coverage, grading, tool usage and latency. There were no
HTTP errors in either run. The reference-point totals are 27 and 139.

| Development (20 questions, 16 answerable) | Matched windows | Parent passages |
|---|---:|---:|
| Pinned evidence groups covered (25) | 8 | 10 |
| Fully covered answerable questions (16) | 5 | 6 |
| Complete supported answers (16), model-graded | 14 | 14 |
| Supported reference points (27), model-graded | 23 | 25 |
| Correct expected abstentions (4) | 4 | 3 |
| Completed tasks (20) | 18 | 17 |
| Exact citations validated | 120 / 120 | 136 / 136 |
| Median latency | 15.29 s | 16.98 s |

The development set's one additional returned answer in the parent arm on
an expected abstention, dev-20, discussed supporting results of individual
methods and stated in its limitations that no universal guarantee was
established. Its answer status still failed the expected-abstention contract.
The same 14 answerable questions were complete in both arms.

| Exposed comparison (80 questions, 74 answerable) | Matched windows | Parent passages |
|---|---:|---:|
| Pinned evidence groups covered (118) | 43 | 49 |
| Fully covered answerable questions (74) | 24 | 28 |
| Returned answers on answerable cases (74) | 69 | 65 |
| Complete supported answers (74), model-graded | 42 | 42 |
| Supported reference points (139), model-graded | 90 | 87 |
| Complete multi-paper answers (24), model-graded | 11 | 13 |
| Complete conflicting-evidence answers (20), model-graded | 8 | 7 |
| Correct expected abstentions (6) | 6 | 6 |
| Returned answers with unsupported claims flagged | 15 | 13 |
| Completed tasks (80) | 48 | 48 |
| Exact citations validated | 439 / 439 | 415 / 415 |
| Median latency | 14.29 s | 15.36 s |
| P95 latency | 20.89 s | 21.82 s |
| Mean searches | 3.84 | 3.84 |
| Reported input tokens | 497,713 | 598,432 |
| Reported output tokens | 56,019 | 58,049 |

Parent expansion gained nine complete answers and lost nine, with 33 complete
in both and 23 incomplete in both. Four parent-arm support-check responses
were invalid (eval-021, eval-036, eval-063 and eval-073), leaving 16 claims
unassessed and withheld by the existing verifier. No such invalid support
response occurred in the matching-window arm. This identifies a reliability
tradeoff for further investigation without assigning a cause to the larger
context from these observations alone.

Parent expansion improves delivery of pinned evidence at the same search
count and character cap, with higher reported input tokens and median time.
It did not improve the aggregate complete-answer count in either set and
reduced completed development tasks by one. Keep it opt-in while using the
matched-window default for normal requests. Both modes passed exact citation
checks. The answer scores are same-model judgments and the comparison set
has been evaluated previously, so the results characterize this regression
experiment rather than independent estimates of generalization.

### Repair of invalid expanded-context verification responses

The expanded-context failures included four invalid decision sets that
caused 16 eligible claims to be withheld. Expanded-context requests now
make at most one repair attempt within their existing budgets when the
initial decision set is invalid. The repair schema requires `claim_N`
properties for exactly the supplied eligible claim indices. It uses the
same claims and evidence and withholds unassessed claims if the repair
fails. The ordinary matched-window support path is unchanged.

```powershell
.\.venv\Scripts\python -m evaluations.run_finalized_answers --context-comparison --case-ids eval-021 eval-036 eval-063 eval-073 --output work/parent-repair-answer-audit.json
.\.venv\Scripts\python -m evaluations.grade_finalized_answers --audit work/parent-repair-answer-audit.json --output work/parent-repair-answer-grades.json --report docs/parent-repair-diagnostic-results.json
```

The [targeted rerun](parent-repair-diagnostic-results.json) deliberately
selected the four previous invalid-verdict cases. All four previously
abstaining expanded-context requests returned answers. The invalid result
recurred for eval-021, eval-036 and eval-073; all three repairs completed.
Eval-063 completed without repair. The matched-window arm yielded 2/4
complete supported answers; repaired parent context yielded 3/4. The model
grader still flagged an unsupported claim in eval-036. Both arms had four
successful HTTP requests and all final citation references and quotations
validated (23 in the matched-window arm, 18 in the parent arm). This tests
recovery of invalid outputs on selected diagnostics. It leaves the original
100-question paired results frozen and does not estimate a population-wide
improvement. The expanded context remains opt-in.

### Full rerun with verifier repair

After the targeted diagnostic, both context policies were rerun on all 20
development and 80 comparison questions (200 fresh answer attempts). The
model, corpus/index, context and answer budgets, and grading prompt match the
earlier parent-context comparison. The fresh matched-window arm controls for
run-to-run variation, while prior results remain frozen. These comparison
questions have already been evaluated and are exposed diagnostics.

```powershell
.\.venv\Scripts\python -m evaluations.run_finalized_answers --context-comparison --dataset evaluations/development-expanded-v2.json --output work/parent-repair-full-development-audit.json
.\.venv\Scripts\python -m evaluations.grade_finalized_answers --dataset evaluations/development-expanded-v2.json --audit work/parent-repair-full-development-audit.json --output work/parent-repair-full-development-grades.json --report docs/parent-repair-development-results.json
.\.venv\Scripts\python -m evaluations.run_finalized_answers --context-comparison --output work/parent-repair-full-comparison-audit.json
.\.venv\Scripts\python -m evaluations.grade_finalized_answers --audit work/parent-repair-full-comparison-audit.json --output work/parent-repair-full-comparison-grades.json --report docs/parent-repair-comparison-results.json
```

Both new measurement files are available for [development](parent-repair-development-results.json)
and [comparison](parent-repair-comparison-results.json). The complete-answer
and supported-reference-point counts are provisional same-model grades.

| Measure | Earlier windows | Earlier parents | Fresh windows | Repaired parents |
|---|---:|---:|---:|---:|
| Complete development answers (16) | 14 | 14 | 13 | 12 |
| Complete comparison answers (74) | 42 | 42 | 38 | 44 |
| Complete answers across both sets (90) | 56 | 56 | 51 | 56 |
| Supported reference points across both sets (166) | 113 | 112 | 105 | 113 |
| Correct abstentions across both sets (10) | 10 | 9 | 10 | 8 |
| Completed tasks across both sets (100) | 66 | 65 | 61 | 64 |

The exposed comparison set increased complete parent answers from 42 to 44,
while the unchanged window arm varied from 42 to 38 on the fresh run. The
development parent result decreased from 14 to 12. Across both sets the
parent improvement in completion was zero, with one additional supported
reference point and one fewer correct abstention in the new run. The newly
returned answer on eval-046 described limitations of the published comparisons
but failed the expected-abstention status. The adverse development abstention
case dev-20 also recurred.

| Fresh comparison reliability and efficiency (80 pairs) | Matched windows | Repaired parents |
|---|---:|---:|
| Full pinned evidence coverage (74) | 24 | 28 |
| Pinned groups covered (118) | 43 | 49 |
| Returned answerable answers (74) | 67 | 68 |
| Complete supported multi-paper answers (24) | 10 | 15 |
| Complete supported conflicting-evidence answers (20) | 6 | 5 |
| Invalid terminal verifier results | 1 | 0 |
| Repair attempts with complete verifier decisions | 0 | 5 / 5 |
| Exact citations validated | 420 / 420 | 438 / 438 |
| Median latency | 13.82 s | 15.04 s |
| Mean searches | 3.84 | 3.84 |
| Reported input tokens | 497,108 | 611,342 |
| Reported output tokens | 56,976 | 58,759 |

All five repair attempts completed their verifier decision set. Four returned
an answer; three of those were judged complete and one was flagged for
unsupported claims. Eval-034 still abstained because the retained claims did
not cover every named paper. No repairs were needed on the development set.
The comparison repair eliminates the terminal invalid verifier outputs in
this run (four in the earlier parent run) while preserving the guardrails.
All 200 fresh HTTP requests completed and every returned citation passed
exact validation. The fresh comparison has better parent answer completeness
than the window control, particularly on multi-paper cases, but aggregate
completion across both sets is unchanged from the previous parent run.
The additional input context, higher latency, and abstention regressions
support keeping expanded passages opt-in. This is a demonstrated reliability
improvement and a mixed answer-quality result, with no claim of a stable
population-wide accuracy increase.

## Earlier experiments

For these comparisons, use the pinned index and the same questions for each
retrieval mode. Keep the held-out results out of tuning decisions.

With Qdrant running, run the comparison separately at each cutoff:

```powershell
foreach ($k in 5, 10) {
    .\.venv\Scripts\python -m evaluations.run_development --dataset evaluations/benchmark-held-out.json --top-k $k --output "work/held-out-retrieval-top-$k.json"
}
```

The [measured results](benchmark-retrieval-results.json) score 44 answerable
questions against 56 annotated evidence groups. A question counts as fully
covered when its results cover every annotated group. Mean reciprocal rank
uses the first hit that covers any annotated group, with zero for a miss.
The eight expected abstentions are reserved for answer evaluation.

| Mode | Evidence groups at 5 | Evidence groups at 10 | Fully covered at 10 | Multi-paper fully covered at 10 |
|---|---:|---:|---:|---:|
| Dense | 10 / 56 | 15 / 56 | 11 / 44 | 0 / 12 |
| Keyword | 25 / 56 | 29 / 56 | 23 / 44 | 1 / 12 |
| Hybrid | 15 / 56 | 21 / 56 | 18 / 44 | 2 / 12 |

Keyword search had the strongest evidence coverage overall. Hybrid covered both
sources on two multi-paper questions at ten hits, the highest count in that
subset. The low multi-paper coverage gives the adaptive search workflow a
specific problem to test in the end-to-end comparison.

For the multi-paper subset, the [follow-up results](followup-retrieval-results.json)
compare one hybrid search for the whole question, one round with two fixed
subquestions, and the full routed run starting with those same subquestions.
Each first-round subquestion gets five hybrid hits. Follow-up rounds can use
shorter keyword queries. The comparison scores the union of returned windows
and uses fixed decompositions derived from the questions. It measures retrieval
only and makes no model calls.

| Workflow | Evidence groups found | Questions fully covered | Search calls |
|---|---:|---:|---:|
| One hybrid search | 5 / 24 | 2 / 12 | 12 |
| First round using subquestions | 6 / 24 | 2 / 12 | 24 |
| Same first round plus follow-ups | 14 / 24 | 3 / 12 | 50 |

Follow-ups added evidence on seven questions and fully covered one more question.
They used 26 extra searches and collected a larger pool of passages. Nine questions
still missed at least one required evidence group. The result measures this routing
strategy and its extra search budget together.

```powershell
.\.venv\Scripts\python -m evaluations.run_followup_comparison
```

The paired answer benchmark uses the same 12 questions and the same initial
subquestions. It generates one answer from the first round and one from the
full routed run. Both arms use reciprocal rank fusion over their search results,
up to ten windows, the same context budget, and the same generation prompt.
Each answer must pass the existing exact citation checks to count.

The scoring prompt sees the questions, reference points, claims and cited text.
It receives the answers as A and B with alternating order and no arm labels.
The same model generates and scores the answers, so the scores are provisional.
The local audit keeps both drafts and the reasons for each judgment for review.

```powershell
$env:EG_GENERATION_PROVIDER = 'ollama'
$env:EG_GENERATION_TIMEOUT_SECONDS = '120'
$env:EG_ANSWER_MAX_OUTPUT_TOKENS = '2048'
.\.venv\Scripts\python -m evaluations.run_followup_answers --summary docs/followup-answer-results.json
```

The [paired result](followup-answer-results.json) used Qwen3.5 9B on an RTX
4080 Laptop GPU. It compared 12 pairs with 24 reference points per arm.

| Measure | First round | With follow-ups |
|---|---:|---:|
| Questions with both annotated evidence groups in the final prompt | 2 / 12 | 0 / 12 |
| Supported reference points | 14 / 24 | 3 / 24 |
| Complete answers with all claims judged supported | 7 / 12 | 1 / 12 |
| Drafts rejected by validation | 2 / 12 | 9 / 12 |

Follow-up retrieval increased the evidence in the untrimmed pool, but ranking
and the context cap did not preserve that gain at the question level. It also
led to more rejected drafts in this run. A repeat of the Atlas/REALM follow-up
case failed because a generated quote did not match its cited source exactly.
The experiment compares the current ranking and generation pipeline with and
without follow-up results. The counts come from one local model and one run
per arm, with assistant-authored reference points.

The balanced selector reserves an initial result per subquestion before
adding a second candidate per subquestion and filling the remainder by rank
fusion. Within a subquestion it prioritizes results from a paper named in the
question, then prefers windows that cover more search terms. It deduplicates
by parent passage so overlapping windows do not occupy multiple slots.
The selector does not read benchmark labels or fetch sources the run did
not retrieve.

To compare balanced follow-up selection with the original first-round arm,
keep the same model settings and use a new audit path:

```powershell
.\.venv\Scripts\python -m evaluations.run_followup_answers --balance-followups --output work/followup-answer-balanced-audit.json --summary docs/balanced-followup-answer-results.json
```

The [balanced rerun](balanced-followup-answer-results.json) used the same
12 questions, answer prompt, model, and context budget. The first-round arm
was generated again because model outputs can vary between runs.

| Measure | First round, rerun | Original follow-ups | Balanced follow-ups |
|---|---:|---:|---:|
| Annotated evidence groups in the final prompt | 6 / 24 | 7 / 24 | 9 / 24 |
| Prompts with both annotated evidence groups | 2 / 12 | 0 / 12 | 1 / 12 |
| Supported reference points | 15 / 24 | 3 / 24 | 10 / 24 |
| Complete answers with all claims judged supported | 7 / 12 | 1 / 12 | 5 / 12 |
| Drafts rejected by validation | 2 / 12 | 9 / 12 | 6 / 12 |

Balancing improved the follow-up arm in this rerun. The first-round arm still
produced more complete answers, and eleven balanced prompts still missed at
least one annotated evidence group. The same model scored the answers without
arm labels.

Paper-scoped selection searches within the paper named in each subquestion,
using hybrid and keyword search. It reads full parent passages so a relevant
sentence near a search-window boundary stays in context. A structured model
call ranks candidates by their support for each subquestion. The selector
validates candidate IDs against the corresponding paper's list and interleaves
the selected passages before filling the remaining slots. Ambiguous paper
names and failed selection use ranked retrieval candidates.

The paper-scoped arm runs up to two additional searches per named subquestion
and one extra model call per answer for passage selection. It keeps the same
ten-passage limit and context budget for answer generation. The setup uses
paper names from the fixed subquestions and no reference labels for selection.

```powershell
.\.venv\Scripts\python -m evaluations.run_followup_answers --rerank-followups --output work/followup-answer-reranked-audit.json --summary docs/reranked-followup-answer-results.json
```

The [paper-scoped rerun](reranked-followup-answer-results.json) used the RTX
4080 and the same Qwen3.5 9B generation and grading setup. All 12 selection
calls completed. The scoped arm issued 46 additional searches.

| Measure | First round, same run | Balanced follow-ups, prior run | Paper-scoped follow-ups |
|---|---:|---:|---:|
| Annotated evidence groups in the prompt | 6 / 24 | 9 / 24 | 13 / 24 |
| Prompts with both annotated evidence groups | 2 / 12 | 1 / 12 | 3 / 12 |
| Supported answer points | 8 / 24 | 10 / 24 | 12 / 24 |
| Complete answers with all claims judged supported | 4 / 12 | 5 / 12 | 6 / 12 |
| Drafts rejected by validation | 5 / 12 | 6 / 12 | 6 / 12 |

Paper-scoped selection improved annotated passage coverage and won on supported
reference points on four questions in the paired run. The first round won two,
and six tied. First-round answer quality varied between runs despite identical
evidence-group coverage. These previously inspected cases provide a regression
comparison. A new set and repeated runs are needed to estimate the gain.

The exact-excerpt experiment changes answer generation in both arms. The
model selects an excerpt ID from a schema restricted to the IDs in that prompt.
The server copies the original source text into the citation and runs the
existing validation. The citation format preserves the text exactly,
including PDF ligatures and spacing. Whether that excerpt supports the claim
is scored separately.

```powershell
.\.venv\Scripts\python -m evaluations.run_followup_answers --rerank-followups --excerpt-citations --diagnose-previous docs/reranked-followup-answer-results.json --output work/followup-answer-excerpt-audit.json --summary docs/excerpt-citation-followup-results.json
```

The diagnostic replays the previous six rejected questions with the original
quotation prompt and the newly assembled sources. Selected excerpt answers
use the same source pool and the same character budget. These are fresh
generations, so the diagnostic can reproduce the kind of failure without
recovering the discarded drafts from an earlier run.

The [citation rerun](excerpt-citation-followup-results.json) reproduced
rejection on all six legacy replays. Nine quotation strings did not occur in
their cited passages even after whitespace and Unicode normalization. Two
more matched only after normalization. The constrained excerpt picker
eliminated validation rejections in the paired rerun.

| Measure | Prior paper-scoped follow-ups | Excerpt IDs, first round | Excerpt IDs, paper-scoped follow-ups |
|---|---:|---:|---:|
| Drafts rejected by validation | 6 / 12 | 0 / 12 | 0 / 12 |
| Supported answer points | 12 / 24 | 22 / 24 | 24 / 24 |
| Complete answers with all claims judged supported | 6 / 12 | 10 / 12 | 12 / 12 |

The new draft prompt and output format both changed to support excerpt
selection. Qwen3.5 9B generated and judged the answers in this repeated
development comparison. The validation counts are mechanical. The answer
scores are model judgments on these 12 questions.
