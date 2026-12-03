# Day 3: local embeddings and semantic search

## Build

```powershell
docker compose up -d
.\.venv\Scripts\python -m backend.ingestion --download
.\.venv\Scripts\python -m backend.retrieval index
```

The embedding model is `sentence-transformers/all-MiniLM-L6-v2`, pinned to revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. We use CPU inference, normalized vectors,
and cosine similarity in Qdrant. The model is loaded with remote code disabled and
Safetensors weights. No LLM key or GPU is required.

The model has a 256-token input budget, including tokenizer special tokens. The
indexer measures actual tokenizer lengths rather than assuming a word count fits.
Overlong ingestion passages are divided into windows on word boundaries, with up to
20 words of overlap. Each window is checked again before embedding. A single word
that cannot fit raises an error rather than being silently cut off.

Search windows preserve the parent passage ID and source/page metadata. Their text
and character offsets refer to an exact substring of the normalized PDF page.
The original Day 2 corpus snapshot is unchanged. The six quarantined pages remain
excluded; embedding cannot repair a PDF's text extraction.

## Search

```powershell
.\.venv\Scripts\python -m backend.retrieval search "How do agents learn from verbal feedback?" --top-k 5
.\.venv\Scripts\python -m backend.retrieval search "What feedback is stored?" --document-id reflexion
```

The API exposes `POST /search`:

```json
{"query":"How do agents learn from verbal feedback?","top_k":5,"document_id":"reflexion"}
```

`document_id` is optional. `top_k` must be between 1 and 20. Queries must contain
non-whitespace text, be at most 1,000 characters, and fit the embedding token budget.
Invalid input returns HTTP 422. Missing index/model files or an unavailable Qdrant
service returns HTTP 503. The first search lazily loads the local model; health routes
do not load it. `/health` still checks database services, not search-index readiness.

Responses contain the index/corpus IDs, model revision, and ranked matching windows
with source links and offsets. Results are deduplicated by parent passage: if several
windows match, return its highest-scoring window. A cosine score is a similarity
measure, not a probability of factual support. Search does not yet produce answers
or decide that a question is unanswerable.

## Cache and index integrity

- `data/models/`: downloaded model files; ordinary search uses local files only.
- `data/retrieval/vectors.sqlite3`: vectors keyed by text hash and model configuration.
  The namespace includes the model revision, normalization settings, and inference-library versions.
- `data/retrieval/current.json`: published index metadata and Qdrant collection name.
- Qdrant's named Docker volume stores vectors and citation payloads.

Before indexing, the corpus checksum is reconstructed and verified. Each index uses
a collection derived from the corpus, encoder configuration, and windowing version.
Deterministic point IDs make repeat upserts idempotent. The index pointer is replaced
only after all points have been written and the exact count matches. A failed build
leaves the previously published pointer intact. Old collections are retained.

Run one index build at a time. Restart the API after rebuilding; a running process
continues using its loaded index. If dependencies or model settings change, rebuild
the index rather than mixing query vectors with an incompatible collection.

## Development check

```powershell
.\.venv\Scripts\python -m evaluations.run_dense
```

`evaluations/dense_dev.json` contains ten development questions, one targeting each
seed paper. The runner saves `docs/dense-dev-results.json` with result IDs, page
numbers, similarity scores, and timings. It reports whether the expected paper is
represented among the top five unique parent passages.

This is a source-paper hit check, not passage-level Recall@5, answer accuracy, a
human-annotated relevance benchmark, or held-out evaluation. Matching the expected
paper does not guarantee the returned passage answers the question. Query timings
exclude initial model loading and may include cached query embeddings on repeat runs.
The later benchmark will add reviewed supporting passages and multi-document,
contradictory-evidence, and unanswerable questions.

## Validation and troubleshooting

Automated tests use an in-memory Qdrant client and a deterministic fake encoder, so
they require no model download or Docker. They verify window coverage/offsets,
token limits, index idempotence, publication after failures, snapshot tampering,
ranking, filtering, result deduplication, model mismatch, and API validation.
The real corpus is separately indexed and checked with the pinned CPU model.

If the model is unavailable, run the indexing command with network access once.
If Qdrant is unavailable, check `docker compose ps`. If a corpus checksum fails,
investigate changed local data and rerun ingestion before indexing. Windows may warn
that its model cache cannot use symlinks; ordinary file caching still works.

References: [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
[Sentence Transformers](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html),
and [Qdrant query API](https://api.qdrant.tech/api-reference/search/query-points).
