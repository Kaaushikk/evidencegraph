# Three-architecture failure analysis

This report analyzes the saved [matched comparison](three-way-answer-results.json):
80 comparison questions, 240 requests, and 74 questions with reference-answer
grades. The dataset, raw answer audit and grading audit are checksum-linked.
No new search or generation was used for this analysis.

```powershell
.\.venv\Scripts\python -m evaluations.analyze_three_way
```

The [case-level analysis](three-way-failure-analysis.json) is reproducible with
the original audit and grades under `work/` and the pinned local corpus.

## Answer outcomes

Categories below are mutually exclusive. A flagged claim takes precedence over
partial reference coverage. Abstentions on answerable questions count as misses;
HTTP failures count separately. Answer correctness and unsupported-claim flags
are same-model grades and remain provisional.

| Outcome | Fixed dense | Fixed hybrid | Adaptive |
|---|---:|---:|---:|
| Complete and supported | 13 | 35 | 43 |
| Partial, no flagged claim | 14 | 13 | 12 |
| One or more unsupported claims flagged | 18 | 16 | 11 |
| Returned answer with no reference point covered, no flag | 1 | 0 | 0 |
| Abstained on an answerable question | 28 | 10 | 7 |
| Correct expected abstention | 6 | 6 | 6 |
| HTTP failure | 0 | 0 | 1 |

Compared case by case with fixed hybrid, adaptive gained complete supported
answers on 16 cases and lost them on eight. Both were complete on 27 cases;
neither was complete on 23. Reference-point counts increased on 21, tied on 43,
and fell on ten of 74 answerable cases. These results illustrate both gains
and regressions from model planning and extra retrieval.

### Evidence retrieval and claim failures

Of 73 answerable adaptive requests that completed at the HTTP level, 23 had
all pinned groups in the supplied sources and 50 lacked at least one. The
grader marked 21 of 23 fully covered cases complete, and 22 of 50 incompletely
covered cases complete. Thus 52 of 73 had incomplete coverage or did not
produce a complete supported answer. Pinned spans are finite annotations;
an unlabeled alternative can also support an answer. Conversely, fully covered
context does not ensure that the model uses its evidence correctly.

| Example | Observed failure or limitation |
|---|---|
| eval-030 | Adaptive returned HTTP 502 before retrieval. The local model server failed during planning; the recorded response cannot establish the underlying server cause. |
| eval-024 | The supplied sources included the pinned RAGAS evidence group, but the attribution guard withheld ambiguous claims. The audit alone does not establish that the withheld claims were correct. |
| eval-034 | Neither pinned group reached the final sources. The answer was withheld after the support check. |
| eval-069 and eval-072 | The returned limitations state that checked claims did not cover every named paper. Neither question had full pinned source coverage. |
| eval-084 | The model grader flagged an unsupported claim despite all three reference points being credited. The answer includes broad labeling statements of the same kinds identified in the earlier manual review. |
| eval-090 | The adaptive workflow abstained while missing the pinned comparison evidence. |

Draft support decisions and exact quotation checks in the original measured
report distinguish mechanics from semantic support. The adaptive pipeline
marked 227 of 259 draft claims supported, while the grader still flagged 11
of its 66 returned answerable answers. The earlier manual review provides a
separate user-confirmed example of a model grader missing overbroad claims.

## Searches, latency and compute tradeoffs

All 79 adaptive requests that completed at the HTTP level stopped on the
three-round limit. Fifty-five used three searches, two four, one five and 21
six. The current assessor's exact-term coverage rule is conservative: every
content term must appear together in one candidate passage. The stop counts
show why the rule deserves investigation. They do not prove that every later
search could have been skipped safely.

For the 73 answerable successful adaptive requests, there were 213 additional
searches relative to the same questions' fixed-hybrid runs. On 52 cases with
no reference-point gain, there were 151 additional searches. On 53 cases with
no new annotated group in the final sources, there were 154 additional
searches. These are **observations of no measured gain**, not a reconstruction
of each individual search's marginal utility. The saved matched audit records
the final source set and search counts/modes, but lacks per-round hit lists and
pre-selection scores. Alternate relevant text and model response variation
can also explain a tie. A later stopping-policy experiment should retain the
per-round evidence and compare outcomes under equivalent generation settings.

Adaptive's median latency was 14.49 seconds versus 8.50 for fixed hybrid
(about 1.70 times), and P95 was 21.14 versus 15.15 seconds. Its average search
count was 3.85 versus 1.00 among successful HTTP requests. Reported input
tokens were 490,023 versus 257,786, and reported output tokens were 56,584
versus 34,217. These totals exclude missing provider usage, the failed adaptive
plan and grading. The local run incurred no hosted API charge. Electricity
consumption and hardware costs were not measured.

## Evidence-driven candidate: expand selected parent passages

Prior development experiments found that recovering a full original passage
around a matching search window could recover missing pinned evidence. The
current research-answer route uses the selected matching windows. The
existing parent-context helper verifies document, page, checksum, text and
offset identity before expanding a hit. It preserves the original match.

An offline replay uses exactly the successful adaptive requests' saved
supplied windows in their saved order. It attaches the original parent text
and reapplies the same serialized answer and excerpt context caps recorded in
the audit (18,000 characters). It scores the parent text that survives those
caps. No ranking changes, new searches, label-driven source selection, model
calls or extra context budget are involved. The replay cannot recover hits
omitted from the saved final source set.

| Evidence delivery on 73 answerable requests | Matching windows | Expanded parents |
|---|---:|---:|
| Pinned groups present (117) | 42 | 48 |
| All pinned groups present | 23 | 27 |
| Cases gaining a group relative to original | — | 6 |
| Cases losing a group | — | 0 |

New groups were recovered for eval-023 (RAGAS evaluation), eval-058 (BGE M3
input length), eval-077 (ALCE citation support), eval-084 (RAGAS evaluation),
eval-086 (Atlas size motivation), and eval-100 (Adaptive-RAG labels). Some
original answers already conveyed the expected fact using alternative sources;
more pinned evidence does not directly translate to an answer-quality gain.

**Selected improvement:** provide an optional parent-passage context policy
for the research-answer route using the existing validated expansion and
the same context cap. Keep its matched-window behavior available for
comparison. Evaluate the delivery and generated-answer tradeoffs under the
same model. Use development cases to exercise the implementation, keep the
reviewed comparison results frozen and label any rerun on those cases as an
exposed diagnostic. Check exact citation validation, coverage, abstention,
supported points, latency and reported tokens. Parent expansion is the
narrowest change supported by an actual evidence-delivery replay. It may add
irrelevant text, and its effect on answer quality still needs measurement.
