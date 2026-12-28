# Research paper ingestion

## Run

From the repository root, after installing the locked dependencies:

```powershell
.\.venv\Scripts\python -m backend.ingestion --download
```

The command validates `corpus/expanded.json`, downloads missing PDFs, checks SHA-256 hashes,
extracts page text, and writes page-bounded passages. Downloads are sequential with
at least three seconds between request starts. If a request fails, the command stops
with an error; rerunning resumes from cached PDFs. A failed or incomplete download
does not become a cached PDF. A hash mismatch requires investigation rather than
silently accepting different bytes.

Without `--download`, ingestion is entirely offline and requires all PDFs to be present.
Run `python -m backend.ingestion --help` for custom paths and chunk settings.
This stage does not write to PostgreSQL or Qdrant; indexing is the next milestone.

## Selected papers

| Paper | Pinned version | Role in the corpus |
|---|---|---|
| ReAct | [2210.03629v3](https://arxiv.org/abs/2210.03629v3) | Reasoning and actions |
| Reflexion | [2303.11366v4](https://arxiv.org/abs/2303.11366v4) | Feedback and memory |
| RAG | [2005.11401v4](https://arxiv.org/abs/2005.11401v4) | Retrieval-augmented generation |
| DPR | [2004.04906v3](https://arxiv.org/abs/2004.04906v3) | Dense retrieval |
| Fusion-in-Decoder | [2007.01282v2](https://arxiv.org/abs/2007.01282v2) | Multiple retrieved passages |
| Self-RAG | [2310.11511v1](https://arxiv.org/abs/2310.11511v1) | Retrieval and self-reflection |
| CRAG | [2401.15884v3](https://arxiv.org/abs/2401.15884v3) | Corrective retrieval |
| IRCoT | [2212.10509v2](https://arxiv.org/abs/2212.10509v2) | Multi-step retrieval |
| Lost in the Middle | [2307.03172v3](https://arxiv.org/abs/2307.03172v3) | Context use and limitations |
| Toolformer | [2302.04761v1](https://arxiv.org/abs/2302.04761v1) | Tool use |

This is a focused starter corpus, not a representative survey or completed evaluation
dataset. Expand toward 30-50 papers as retrieval and evaluation questions develop.
Full PDFs and extracted passages are kept locally; the repository stores metadata,
source links, checksums, code, and a metadata-only ingestion report.

## Inspect the output

```powershell
$current = Get-Content data/processed/current.json -Raw | ConvertFrom-Json
$snapshot = Join-Path data/processed $current.snapshot
Get-Content (Join-Path $snapshot report.json) -Raw | ConvertFrom-Json
Get-Content (Join-Path $snapshot passages.jsonl) -TotalCount 1 | ConvertFrom-Json
```

Each snapshot contains:

| File | Contents |
|---|---|
| `documents.jsonl` | Manifest metadata, PDF hashes, page/chunk counts, extraction warnings |
| `pages.jsonl` | Normalized text for every physical page, including empty pages |
| `passages.jsonl` | Search-ready text with citations and page-relative offsets |
| `report.json` | Corpus ID, parser/version/settings, totals, per-document metadata |

A passage has a stable ID, document ID, versioned arXiv ID, title, source URL,
page-anchored PDF URL, file checksum, one-based physical page number, text, word count,
and `[char_start, char_end)` offsets into its normalized page text.

## Chunking and reproducibility

- Default: at most 180 whitespace-delimited words, with 30-word overlap.
- Chunks never cross pages, so citations always resolve to one physical page.
- A short final chunk is retained; blank pages remain in the page export but make no chunks.
- Pages with unmapped control characters are flagged and quarantined: their extracted
  text remains available for diagnosis, but they produce no retrieval passages.
- Word count is not tokenizer count. Check truncation with the embedding model's tokenizer.
- IDs incorporate document metadata, PDF bytes, page, offsets, text, settings, and the
  pipeline version. Changing those inputs deliberately changes IDs.
- Corpus IDs also include the parser version. Ordering is deterministic.
- All files are built before a snapshot is published. A failure leaves the prior
  `current.json` intact. Reruns verify and reuse an identical snapshot, without appending.
- Concurrent ingestion jobs targeting the same output directory are not supported.

## Extraction limits

The parser uses pypdf's text extraction, Unicode NFC normalization, whitespace cleanup,
and conservative line-break dehyphenation. It does not infer section headings or printed
page labels. Citations use physical PDF pages, which may differ from printed numbers.

PDF reading order, equations, tables, headers, and multi-column layouts can produce noisy
text. Some diagrams contain fonts whose glyphs do not map correctly to Unicode. Pages
with detected control-character artifacts are excluded from passages and recorded as
`quarantined_pages`; this deliberately reduces coverage. Other extraction defects may
escape this heuristic. The original PDFs remain authoritative; table cells are not reconstructed, and
figures are not interpreted. Small text pages are flagged for inspection. Entirely
textless/scanned PDFs require OCR. An optional local OCR fallback can attempt recovery of
blank, failed or quarantined pages. See [OCR recovery and comparison](ocr-recovery.md).

PDF size and page-count limits catch oversized inputs, but this command is intended
for the curated local corpus, not as a hardened public PDF-upload service.
Retrieved text remains data and is never executed or treated as agent instructions.

## Validation

Tests exercise actual small PDF fixtures, page/offset provenance, chunk coverage and
overlap, idempotence, checksum rejection, corrupt/textless PDFs, invalid manifests,
partial-download cleanup, and preservation of the last successful corpus on failure.
The checked-in ingestion report records the real seed-corpus run; it does not report
retrieval quality or answer accuracy, which have not been evaluated yet.

References: [pypdf text extraction](https://pypdf.readthedocs.io/en/stable/user/extract-text.html)
and [arXiv API terms](https://info.arxiv.org/help/api/tou.html).
