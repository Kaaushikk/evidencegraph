# OCR recovery and evaluation

The original native-text corpus and its benchmark remain reproducible. OCR is an
optional ingestion mode using local Poppler (`pdftoppm`) and Tesseract with English
language data, and it requires no GPU or model API. Install those executables separately
and place them on PATH, or pass their absolute paths. For reproducibility, the snapshot
records the executable versions, language-data hash, raster settings and quality gates.

```powershell
.\.venv\Scripts\python -m backend.ingestion --ocr --output-dir work/ocr-candidate-corpus
$env:EG_CORPUS_DIR = 'work/ocr-candidate-corpus'
$env:EG_RETRIEVAL_DIR = 'work/ocr-candidate-index'
.\.venv\Scripts\python -m backend.retrieval index
```

Use independent output directories while evaluating a candidate and keep the prior
corpus and Qdrant collection for rollback. Rebuilding directly into the active paths
changes the pointers, so stop active API workers before switching them together.
The default ingestion command still reproduces the original native-text benchmark.

## Quality policy

Native pages with usable text remain byte-for-byte unchanged in the page and passage
exports. OCR is attempted only when native text is absent, extraction fails or the
existing unmapped-control-character check flags a page. Rasterization is bounded to
3000 pixels per side, with a 4000-pixel retry, 120-second subprocess timeouts and the
original PDF size/page bounds. Tesseract's word-level confidence must average at least
85 with at least 30 recognized words. Native-token multiset precision and recall must
both be at least 0.80 when native text is present. If a corrupt font mapping prevents
that comparison, two high-confidence raster passes must agree at at least 0.95 token
overlap and 0.85 sequence similarity. Those two passes are correlated measurements,
not independent transcriptions. A genuinely blank native page can only be checked
against OCR confidence. Rejected pages retain their warnings and are not indexed.

Every accepted OCR passage has the same PDF SHA-256, physical page number, source URL
and offsets into the normalized OCR page. The API exposes `ocr_recovered` and the
evidence panel labels OCR-derived passages. PDF layout, formulas, symbols, figures,
and table associations may still be wrong. Exact citation validation compares quoted
text with the indexed extraction; original PDF inspection remains important.

## Measured recovery

| Measure | Native | OCR candidate |
| --- | ---: | ---: |
| Pinned papers | 30 | 30 |
| Physical pages | 571 | 571 |
| Quarantined pages | 19 | 5 |
| Searchable passages | 2,309 | 2,376 |
| Search windows | 3,755 | 3,852 |

Tesseract 5.4.0.20240606 with Poppler 26.11.0 admitted 14 of 19 flagged pages, 12
using native-text agreement and two using raster-repeat agreement. The five remaining
pages are Chain-of-Thought 18, ReAct 2 and 15, Reflexion 3, and WebGPT 27. Their
quality checks did not pass. Five visually transcribed prose samples (BEIR 4,
Chain-of-Thought 14, WebGPT 10, ReAct 14, Tree-of-Thoughts 7) contained 271 reference
word tokens with two word edits (0.74%) and 1,656 reference characters with 12 character
edits (0.72%). These selected samples are an accuracy check, not a corpus-wide OCR
error rate. The first raster pass took roughly 1–4 seconds per flagged page on the
local CPU; retrying seven pages adds work. The incremental index build encoded 97
new search windows using the existing cache and retained the entire original index.

The OCR candidate corpus ID is
`34191c4473c2257513d57bb89fb273754ae29c0e661462c58eaa2c592d66d4c9` and its index ID is
`1256cc50faf03ad34dcbecf30a4952fd834e1a15383715b96a998918402eebf6`.

All 3,852 candidate windows were checked against parent passages, extracted page
offsets, PDF hashes and the OCR provenance flag. Each of the 14 recovered pages
was retrieved with a targeted keyword query within the top ten document-filtered
results, with parent context attached.

## Benchmark migration

Run `evaluations.migrate_ocr_labels` with the original and candidate corpus directories,
the existing dataset and a new output path. It verifies every existing passage and
reference without changing any questions, annotations, passage IDs or offsets. New
OCR passages are not annotated as additional evidence alternatives, so retrieval
coverage scores remain conservative. The ten original abstentions concern missing
external measurements, unspecified inputs or universal guarantees; the added source
pages do not supply those required inputs.

Evaluate the same development and comparison splits separately with the original
and migrated dataset files. Compare dense, keyword and hybrid retrieval at identical
cutoffs and fixed dense, fixed hybrid and adaptive generation under matched model
settings. Use separate audit and report files for each corpus. See
[benchmark methodology](benchmark-methodology.md) for the existing runners and graders.

## Matched retrieval results

The following evidence-group counts combine the unchanged development and comparison
questions (143 labeled groups across 90 answerable questions).

| Retrieval | Native top 5 | OCR top 5 | Native top 10 | OCR top 10 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 12 | 12 | 25 | 24 |
| BM25 | 46 | 45 | 63 | 61 |
| Hybrid | 32 | 29 | 43 | 43 |

The additional pages increased available evidence but sometimes displaced previously
annotated passages in top-ranked results. Native hybrid fusion can also vary at
equal-score boundaries. The [per-split retrieval report](ocr-retrieval-results.json)
contains coverage, full-question coverage, mean reciprocal rank, and per-case
evidence-group gains and losses. These results do not demonstrate improved retrieval
on the existing benchmark. The matched answer evaluation is separate.

## Matched answer results

Both corpora completed all 100 questions for fixed dense, fixed hybrid and adaptive research (600 attempts total). The original and OCR benchmark versions use identical questions and reference points, the same local Qwen3.5 9B model/digest and 16K context, fixed workflow limits, identical current answer pipeline and anonymous same-model grading. There were no HTTP request errors. A CPU-only exploratory attempt was excluded; the resumed comparison used GPU placement, with different warm/cache and concurrent activity across runs. Timing differences are descriptive.

| Metric | Fixed dense native / OCR | Fixed hybrid native / OCR | Adaptive native / OCR |
| --- | ---: | ---: | ---: |
| Complete supported answers (90) | 21 / 21 | 42 / 45 | 54 / 53 |
| Supported reference points (166) | 56 / 54 | 93 / 100 | 121 / 119 |
| Answerable cases with unsupported claims | 21 / 24 | 19 / 17 | 13 / 14 |
| Correct abstentions (10) | 10 / 10 | 10 / 10 | 10 / 10 |
| Returned exact validated citations | 280 / 286 | 379 / 394 | 550 / 557 |
| Median seconds | 8.79 / 10.20 | 11.20 / 12.38 | 20.55 / 21.27 |

All 2,446 returned citations were independently rechecked against the indexed evidence text; 52 OCR-corpus citations used OCR-recovered passages. Source windows were also matched against immutable parent passage text, page offsets and PDF checksums. Exact validation establishes extraction fidelity at the cited span, while semantic correctness and OCR fidelity to the rendering require separate assessment.

The OCR experiment increased searchable material and slightly improved fixed hybrid answer completeness, while adaptive quality was slightly lower and latency was higher in all three arms. Treat these differences as measurements on the existing benchmark with same-model grading. The experiment does not establish a universal quality gain. The [aggregate answer report](ocr-answer-comparison.json) and individual [native comparison](ocr-native-held-out-answer-results.json), [native development](ocr-native-development-answer-results.json), [OCR comparison](ocr-candidate-held-out-answer-results.json), and [OCR development](ocr-candidate-development-answer-results.json) reports retain metrics and per-case outcomes.

## Index selection

A targeted live research check on ReAct page 14 Table 5 returned both HotpotQA exact-match numbers with exact citations, but swapped their model attribution. The rendered table assigns 29.4 to PaLM-540B and 30.8 to GPT-3; the generated answer reversed them. This failure demonstrates that OCR recovery and exact quotation checks do not establish table-cell relationships. Together with the slightly weaker measured adaptive results and lower top-five annotated coverage, it supports retaining the native index as the default. The OCR snapshot and collection are available for isolated experiments, and no prior snapshot or benchmark artifact was removed. The separate corpus/index directory environment variables above select the OCR candidate; unset them to return to the original active paths. An activation can be reconsidered after table-aware evidence handling and further validation.

## Coordinate-verified table correction

The OCR table-aware version retains all 2,376 passages and 3,852 windows. It extracts only simple numeric matrices with aligned OCR word boxes, at least two contiguous numeric rows, and an identical header-to-cell mapping at both raster scales. The recovered ReAct table has two rows. The HotpotQA exact-match figures are PaLM-540B 29.4 and GPT-3 30.8; the ALFWorld success rates are PaLM-540B 70.9% and GPT-3 78.4%. The structured metadata is attached only to passages containing both the recognized header and row. Generation can inspect the named cells, and a deterministic claim guard withholds ambiguous or swapped known cell values even if the model calls them supported. Exact quotes continue to reference the normalized OCR text. Complex tables remain outside the conservative extraction rule.

Two live runs using the recovered table correctly answered the original HotpotQA question and the separate ALFWorld question with exact cited text. A new immutable candidate was built without modifying the native or prior OCR collection. Corpus `d4d8faf3c1665204186e3e0065f983d23096a8c2ae4f06e33fd69cd736a49a0e`, index `6d7777997fbc875bb49a41f0b4d4bc9244f85d41daca86538e21efef992a88ea`.

### Adaptive answer experiments

The first experiment used a 0.9 OCR weight in the balanced context ranking. All 100 new adaptive attempts completed, and the corresponding saved native and prior OCR answers were blindly regraded together with the same local model and rubric. This produced the following results.

| Metric | Native | Prior OCR | Table-aware OCR + weight |
| --- | ---: | ---: | ---: |
| Complete supported answers (90) | 54 | 57 | 53 |
| Supported reference points (166) | 114 | 115 | 109 |
| Answerable cases with unsupported claims | 12 | 12 | 15 |
| Correct abstentions (10) | 10 | 10 | 10 |
| Exact validated returned citations | 550 | 557 | 551 |
| Median seconds | 20.55 | 21.27 | 20.62 |

The weighting experiment was unsuccessful, so the setting defaults to 1.0. The table guard remains. The production paper-focused adaptive workflow was then tested on all 100 questions with the table-aware corpus. Saved native paper-focused outputs were regraded alongside the new outputs in anonymous pairs.

| Metric | Native focused | Table-aware OCR focused |
| --- | ---: | ---: |
| Complete supported answers (90) | 72 | 66 |
| Supported reference points (166) | 138 | 129 |
| Answerable cases with unsupported claims | 3 | 5 |
| Correct abstentions (10) | 9 | 9 |
| Exact validated returned citations | 624 | 635 |
| Median seconds | 20.61 | 29.07 |

Both experiments had zero HTTP request errors. The [balanced report](ocr-table-adaptive-results.json) and [focused report](ocr-table-focused-results.json) retain per-case scores. Prior controls were regraded, so their scores can differ from earlier published evaluations. The model and corpus variants are recorded in the local audit checkpoints. The comparison does not establish an adaptive quality benefit from OCR; the native index remains the default, while the table-aware OCR candidate is retained for optional use. The table correction addresses the concrete misattribution independently of the overall benchmark performance.

To repeat the benchmark in the existing isolated workspace, build the current OCR version with the commands above using `work/ocr-comparison/table-corpus` and `work/ocr-comparison/table-index`. Make the two migrated datasets using `evaluations.migrate_ocr_labels --table-metadata`, saving them as `development-expanded-v2-table.json` and `benchmark-held-out-v9-table.json` under `work/ocr-comparison`. The experiment also needs the original saved adaptive audits and native paper-focused audits, which were generated using the existing benchmark runners. Run `.venv\\Scripts\\python -m evaluations.run_ocr_adaptive --root work/ocr-comparison` for the balanced experiment or add `--focused` for the production workflow. Each attempt and grade is checkpointed.
