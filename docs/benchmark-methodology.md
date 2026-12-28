# Reproduce the benchmark

The published results include the matched comparison of fixed dense, fixed
hybrid and adaptive research, and later experiments aimed at improving the
production paper-focused workflow. These are separate experiments with different
conditions. Use the historical reports for the measured values and fresh audit
paths when repeating a test.

## Inputs and configuration

Follow [local deployment](local-deployment.md) to create the pinned corpus and
hybrid index. The dataset files are
[development-expanded-v2.json](../evaluations/development-expanded-v2.json)
and [benchmark-held-out-v9.json](../evaluations/benchmark-held-out-v9.json).
Their combined [JSONL export](../evaluations/benchmark.jsonl) contains 100
questions, the split, category, reference points, source evidence groups and
prior evaluation exposure. The review record captures accepted edits and
annotation caveats. Development contains 20 questions and comparison contains
80. The full benchmark has 40 factual, 30 multi-document, 20 conflicting-evidence
and 10 unanswerable cases. A later experiment on comparison questions is an
exposed regression evaluation, because the same questions were used in tuning.

The measured corpus ID is
`10f64ccac63037d47b182f54a174aa378847d1a44b5543380ce692eda5d86b18`.
The measured index ID is
`d6c522bc6d3d08312f5209922b2fcc9ad829076b82730d7bbbf5136b5c0039d9`.
The model was `qwen3.5:9b-q4_K_M` on an RTX 4080 Laptop GPU with a 16,384-token
context, thinking disabled, a 4,096-token cap per model call, 18,000 context
characters and 180-second request wall budget. All arms share the corpus/index,
model, answer path and claim checks. The generation transport uses temperature
zero and seed 42. Save the local model digest to identify the installed weights.
The runners save the dataset hash, model configuration and per-case outcomes.
The [local runtime report](local-runtime-report.json) records the installed
Qwen3.5 model digest as
`56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90`.
The historical benchmark audits record the tag and generation settings.

Run from the repository root. The following preflight does not run an answer model:

```powershell
New-Item -ItemType Directory -Path work -Force | Out-Null
.\.venv\Scripts\python -m evaluations.export_benchmark --output work/reproduced-benchmark.jsonl
.\.venv\Scripts\python -m evaluations.run_development --dataset evaluations/development-expanded-v2.json --validate-only
.\.venv\Scripts\python -m evaluations.run_development --dataset evaluations/benchmark-held-out-v9.json --validate-only
.\.venv\Scripts\python -m evaluations.verify_published_results
```

The last command reaggregates the published per-case model grades, statuses,
abstentions, task completion and latency without generation. It verifies the
dataset hash and reference-point IDs. The compact reports retain the measured
citation-count totals. The full local answer audits contain the actual quotes
and sources used to check them, which are required for an independent quote
revalidation or regrading of those exact historical answers.

Using the retained local audits and grades, the three-way and both final
attribution reports were reconstructed exactly, and each returned citation
was revalidated against its recorded source text. The three-way failure
analysis also reproduced byte-for-byte. No generation or grading calls were
needed for this replay.

## Retrieval-only evaluation

With Qdrant and the CPU model cache available, run the same 80 comparison
questions over all three search modes at both cutoffs:

```powershell
foreach ($k in 5, 10) {
    .\.venv\Scripts\python -m evaluations.run_development --dataset evaluations/benchmark-held-out-v9.json --top-k $k --output "work/reproduce-retrieval-top-$k.json"
}
```

Evidence-group recall counts annotated groups covered by the returned windows
divided by the annotated groups for answerable questions. A group is covered
when a returned window fully contains a pinned span for any of its alternatives.
Full question coverage requires every evidence group. MRR uses the reciprocal
rank of the first covering result and zero for no covering result. The six
unanswerable comparison cases are excluded from retrieval-score denominators.
These are annotated-span coverage measurements, rather than exhaustive relevance
judgments. Compare to the [published retrieval measurements](benchmark.md#finalized-retrieval-comparison).

### Reproduction check

The label export reproduced all 100 records byte-for-byte with canonical LF
line endings, enforced by `.gitattributes` for fresh checkouts. Both splits passed
validation against rebuilt search windows. Retesting the 80 comparison questions
on the same index reproduced every dense and keyword ranking at both cutoffs.
The hybrid results varied slightly across runs:

| Hybrid measurement | Published | Reproduction | Second top-five run |
| --- | ---: | ---: | ---: |
| Evidence groups at five (of 118) | 25 | 24 | 25 |
| Full coverage at five (of 74) | 13 | 13 | 13 |
| MRR at five | 0.14775 | 0.14730 | 0.14662 |
| Evidence groups at ten (of 118) | 34 | 34 | |
| Full coverage at ten (of 74) | 20 | 20 | |
| MRR at ten | 0.15273 | 0.15367 | |

For `eval-074`, a different fifth-ranked passage received the same fusion score
of 0.016666668, changing the covered group at the cutoff. The index metadata
was identical. The second top-five run changed 21 of 80 hybrid rankings from the
first repeat and recovered the same total group coverage as the published run.
Preserve the reported historical measurements and expect small ranking variation
around tied native Qdrant fusion scores.

## Fresh matched answer experiments

Start Ollama, pull the configured model and confirm its placement with `ollama ps`.
The runners instantiate the API in process, so they do not require a separate
Uvicorn server. All retrieved evidence comes from the initialized index. The
runner forces the local Ollama provider. Ensure the existing `.env` has the
settings in [local model setup](local-model-setup.md). Use unique output names
for fresh experiments to keep prior audits intact.

```powershell
.\.venv\Scripts\python -m evaluations.run_finalized_answers --three-way --output work/reproduce-three-way-audit.json
.\.venv\Scripts\python -m evaluations.grade_finalized_answers --audit work/reproduce-three-way-audit.json --output work/reproduce-three-way-grades.json --report work/reproduce-three-way-report.json
.\.venv\Scripts\python -m evaluations.analyze_three_way --audit work/reproduce-three-way-audit.json --grades work/reproduce-three-way-grades.json --output work/reproduce-three-way-analysis.json
```

This attempts 240 requests, 80 per arm. Both fixed arms use the original question
as a single search, dense or hybrid. The adaptive arm plans and may search more
than once, with the same downstream answer path. Request order rotates per
question. The grader anonymizes outputs and rotates their presentation order,
then scores reference points and flags unsupported claims using only the
submitted quotations. It is a same-model judge. A small smoke run can use
`--case-ids eval-019 eval-033 eval-052` with a separate audit and grade path.
Repeat the same command to resume an interrupted run; recorded attempts are
retained, including failure responses. Full reports require all matched attempts.

To evaluate the current paper-focused workflow on the full development and
comparison sets against adaptive parent-context retrieval, run:

```powershell
foreach ($split in 'development-expanded-v2', 'benchmark-held-out-v9') {
    $dataset = "evaluations/$split.json"
    $prefix = "work/reproduce-current-focus-$split"
    .\.venv\Scripts\python -m evaluations.run_finalized_answers --focus-comparison --dataset $dataset --output "$prefix-audit.json"
    .\.venv\Scripts\python -m evaluations.grade_finalized_answers --dataset $dataset --audit "$prefix-audit.json" --output "$prefix-grades.json" --report "$prefix-report.json"
}
```

The `paper_focused` arm uses `planner_mode=model`, `expand_parent=true` and
`focus_papers=true`, matching the workspace. This fresh comparison uses current
code for both arms. The published historical three-way evaluation was recorded
at the revision associated with `91f528e`. The prior focused experiment used
`5afb080`, and the corrected contextual-attribution experiment used `4efdd4e`.
The historical attribution comparison used a frozen prior-focused audit with
`--attribution-comparison --reference-audit <matching-prior-audit.json>` and
validated the dataset/configuration hashes before generating the corrected arm.
The raw historical audits are local artifacts. A new developer can generate a
fresh control from the prior revision in a separate checkout and pass its audit
to the current runner. A fresh inference run can vary, even with the same settings.
The version-controlled reports retain the original measured outcomes.

## Metric definitions and interpretation

| Metric | Definition |
| --- | --- |
| Complete supported answer | All annotated answer points judged supported and no unsupported claim flagged by the grader |
| Supported reference points | Count of graded reference points supported by the answer and its quoted evidence |
| Correct abstention | Expected unanswerable case returned status `insufficient_evidence` |
| Benchmark task completion | Complete supported answer or correct abstention, divided by all attempted questions |
| Exact citation validation | Returned evidence references exist and each quote is an exact substring of its declared source |
| Full annotated source coverage | All annotated evidence groups available in supplied answer context |
| Latency | Wall-clock time for the full request, median and nearest-rank P95 over attempts |
| Model/tool usage | Actual recorded calls and available provider token counts; the budget also charges reserved tokens on failures |

HTTP errors and incorrect abstentions count as incomplete tasks. The latency
denominator includes attempted requests, and usage averages include successful
HTTP requests. The local model incurred no hosted API charge. The separate
grading pass and electricity were not included in request token totals or
measured cost. The [manual review](finalized-answer-manual-review.md) and
[known limitations](limitations.md) describe judge discrepancies. An exact quote
can be insufficient to establish a claim. Report both citation validation and
model-graded support, including negative results and the additional latency.
