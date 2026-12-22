# Paper-focused retrieval and answerability experiments

The preceding parent-context evaluation recovered more annotated evidence without
increasing overall complete supported answers. The next experiments target the
two remaining failure modes: missing passages from the paper or topic requested
by the question, and answers that contain related information but omit the
requested result.

## Development experiments

All rows use the versioned 20-question development set, including 16 answerable
and four unanswerable questions. Each answer is scored against the approved
reference points and its actual quotations. The same local Qwen3.5 9B model
generates and grades answers. The original grader is unchanged.

| Experiment | Complete supported answers | Supported reference points | Answers with unsupported claims | Correct abstentions | Full annotated source coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent-passage control, first development rerun | 12/16 | 23/27 | 2 | 3/4 | 6/16 |
| Paper-filtered hybrid search and overview search | 12/16 | 22/27 | 0 | 3/4 | 10/16 |
| Paper-focused retrieval and full draft rewrite | 11/16 | 21/27 | 1 | 3/4 | 10/16 |
| Three query variants and an answerability check | 10/16 | 18/27 | 1 | 3/4 | 10/16 |
| Mixed scope search and passage reranking | 11/16 | 20/27 | 0 | 3/4 | 13/16 |
| Final variant with global fallback and consistent abstention decisions | 12/16 | 23/27 | 1 | 3/4 | 13/16 |

The complete reports are available for the [initial scope experiment](focus-development-results.json),
[draft rewrite](review-development-results.json), [query variants](focus-v2-development-results.json),
[reranking](focus-v3-development-results.json), and [final development run](focus-v5-development-results.json).

The frozen first parent-passage control received 9–13 complete supported answers
when the same saved answers were regraded in different pairings. This illustrates
the variability of the local model judge even when answer text is unchanged.
Treat small score differences as inconclusive. The retrieved evidence groups and
exact citation checks are deterministic given a saved run.

Two problems were found during the experiments. A named-paper filter alone can
exclude evidence about an additional topic in the question when its source is
unnamed. The final workflow retains a collection-wide search to correct that
restriction. An answerability response can also be internally inconsistent,
indicating that a direct answer is present while selecting an abstention status;
the final workflow only accepts a consistent negative decision. The full draft
rewrite is experimental because its development score declined.

## Full benchmark comparison

The final focused variant ran on all 100 questions using the pinned corpus, index,
Qwen3.5 9B model and the same existing run limits. The parent-passage control
answers were copied from the prior full audit after validating the dataset hash,
model and context configuration. The paired answers were anonymized and regraded
together. The prior published parent answers received 56 complete scores in their
original grading and 55 in this regrading.

| Metric | Parent control, regraded | Focused variant |
| --- | ---: | ---: |
| Complete development answers | 12/16 | 12/16 |
| Complete comparison answers | 43/74 | 45/74 |
| Overall complete supported answers | 55/90 | 57/90 |
| Supported reference points | 113/166 | 114/166 |
| Answerable cases with unsupported claims | 14 | 7 |
| Correct abstentions | 8/10 | 9/10 |
| Full annotated evidence coverage | 34/90 | 56/90 |
| Terminal invalid support assessments | 0 | 0 |
| Exact returned citations validated | 574/574 | 610/610 |

All requests completed successfully. The median comparison response time increased
from 15.04 to 18.58 seconds. Full evidence coverage increased by 22 cases, while
complete supported answers increased by two against the regraded control. The
focused variant has a substantive retrieval gain and fewer unsupported answers;
completeness still needs work. The measured reports are
[development](focus-v5-development-results.json) and [comparison](focus-v5-comparison-results.json).
