# Manual review of benchmark answers

This review examined seven deliberately selected cases from the [finalized paired
answer run](finalized-benchmark-answer-results.json). The sample includes correct
abstentions, missed answers, off-target answers and multi-paper attribution
issues. The two workflows were masked as Answer A and Answer B during review.
Two model reports informed the review, and the user approved the reconciled
verdicts on the four disputed claims. The published model-graded scores still
describe the full 80-case run.

| Case | One search | Adaptive | Review finding |
|---|---|---|---|
| eval-052 | Correct abstention | Correct abstention | Both identified the missing inputs for an ARES confidence interval. |
| eval-058 | Missed answer | Correct content with a citation-location issue | The 8,192-token limit is correct. The answer cited the introduction for a statement attributed to the abstract. |
| eval-069 | Partly supported | Missed answer | One search described the Adaptive-RAG classifier but omitted RETRO's use of preceding tokens. |
| eval-079 | Missed answer | Partly supported | Adaptive distinguished the evaluation settings but omitted REALM's 4–16 percentage-point margin and RETRO's headline 25× parameter comparison. |
| eval-084 | Partly supported | Partly supported | Both answers overextended evidence about label requirements. |
| eval-089 | Off target | Off target | Both described TruthfulQA scoring without giving the requested percentages or contrasting them with the ELI5 preference result. |
| eval-095 | Missed answer | Partly supported | Adaptive described Atlas and Contriever but left the conclusion about a universal supervision requirement unstated. |

## User-approved claim verdicts

| Case and masked answer | Verdict | Reason |
|---|---|---|
| eval-084 A, claim 3 | Partly supported | The ARES quote supports the description of RAGAS's judge and prompts. The inference about needing no human-labeled set requires separate evidence and narrower wording. |
| eval-084 B, claim 4 | Partly supported | The RAGAS excerpts support reference-free evaluation. The more precise claim is that RAGAS can evaluate without ground-truth human annotations. |
| eval-084 B, claim 5 | Partly supported | The ARES quote explains why the authors skipped faithfulness evaluation on KILT and SuperGLUE. It does not establish a general requirement for every dataset. |
| eval-058 A, claim 1 | Partly supported | Page 2 supports the token limit. Page 1 is the correct citation for what the abstract states. |

The model grader marked both eval-084 answers complete and supported. The sample
review found overgeneralizations in both, showing why quote validation and
model-grading results need to be interpreted alongside claim-level checks. This
targeted sample does not estimate the frequency of grading errors.
