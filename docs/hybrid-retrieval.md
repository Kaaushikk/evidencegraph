# Keyword retrieval and hybrid ranking

## Run

```powershell
.\.venv\Scripts\python -m backend.retrieval index
.\.venv\Scripts\python -m backend.retrieval search "ALFWorld" --mode keyword
.\.venv\Scripts\python -m backend.retrieval search "How do agents use feedback?" --mode hybrid --top-k 5
.\.venv\Scripts\python -m evaluations.run_hybrid
```

Run Qdrant first (`docker compose up -d`). Upgrading a dense-only index requires one index
rebuild and an API restart. The old dense collection remains available on disk; the
new index uses named `dense` and `bm25` vectors in a separate versioned collection.
Existing dense embeddings are reused from the local vector cache.

The API request is:

```json
{"query":"How do agents use feedback?","mode":"hybrid","top_k":5,"document_id":"reflexion"}
```

The paper filter is optional. The default mode is `dense`, preserving compatibility with dense search callers.
The response reports its mode, model revision when applicable, source/page metadata,
matching text and offsets, and a `score_type` for each hit:

| Mode | Scoring | Embedding model used for the request |
|---|---|---|
| `dense` | Cosine similarity | Yes |
| `keyword` | BM25 score via sparse-vector dot product | No |
| `hybrid` | Reciprocal rank fusion | Yes |

Scores from different modes are not comparable as confidence values. Unknown or
stopword-only keyword queries return an empty list. A hybrid query with no known
keywords still searches the dense index and ranks its results through RRF.
Keyword queries respect the API character limit but do not need the embedding token
limit. Dense and hybrid queries continue to reject overlong model inputs.

## BM25 implementation

The BM25 model is fitted to the same search windows as the dense model. Each of the
1,183 windows is a BM25 document; overlapping windows contribute separately to its
document frequencies and length statistics. The original 754 parent passages and
their citations remain unchanged. Six quarantined PDF pages remain excluded.

Tokenizer version `nfkc-casefold-alnum-stopwords-v1` normalizes Unicode with NFKC,
case-folds, splits on non-alphanumeric boundaries, and removes a small, fixed English
stopword list. This handles ligatures consistently and splits hyphenated terms. There
is no stemming, substring matching, phrase search, learned sparse encoder, or external
search service. Terms such as `agent` and `agents` remain distinct.

Parameters: `k1=1.2`, `b=0.75`. For term frequency `tf`, window length `dl`, mean length
`avgdl`, corpus size `N`, and term document frequency `df`, the stored document weight is:

```text
idf = ln(1 + (N - df + 0.5) / (df + 0.5))
weight = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
```

Query vectors have weight 1 for each distinct known term. Qdrant's sparse dot product
sums the matching document weights, without adding a second IDF modifier. Zero-score
keyword matches are excluded. The implementation includes a hand-calculated score test.

The sorted vocabulary, document frequencies, and average length are saved to
`data/retrieval/<index_id>.bm25.json`. Its checksum and BM25 settings are part of the
index identity and are checked on load. Changing the corpus or tokenizer requires a
full rebuild of the sparse statistics; the cache can still reuse unchanged dense vectors.

## Hybrid ranking

Qdrant runs dense and BM25 prefetches and fuses their ranked window lists using
`RrfQuery` with `k=60`, equal source weights. Each branch starts with
`max(20, top_k * 4)` candidates, capped at the index size. Paper filters apply inside
both branches. After fusion, results are deduplicated by original parent passage.

If duplicates leave fewer than the requested results and more candidates exist, the
pool doubles and the fused ranking is rebuilt. Fusion takes place at window level:
different windows of one parent passage do not automatically reinforce each other.
These are fixed initial settings, not experimentally optimized parameters.

The index pointer is published after complete dense/sparse upserts, a point-count
check, and lexicon publication. Repeat builds use deterministic IDs and do not append
duplicates. Keyword requests lazily avoid loading model weights; dense/hybrid requests
load the cached model only when first needed. No LLM API calls are introduced.

## Evaluation and limits

`evaluations.run_hybrid` uses the original ten dense-retrieval development questions
against the same corpus and reports all three modes in `docs/hybrid-dev-results.json`.
It records expected-paper presence among five unique parent passages, reciprocal rank
of the first expected paper, result IDs/page numbers, and diagnostic timings.

This does not establish passage relevance, factual support, answer correctness,
held-out generalization, or hybrid superiority. Timings include first-model warmup
and query-cache reuse between modes and must not be used as a fair latency benchmark.
The later evaluation milestone will add reviewed evidence labels and harder questions.

Tests cover BM25 arithmetic and tokenization, no-match behavior, keyword search without
weights, filtering in each mode, hybrid fallback, complementary dense/keyword ranking,
lexicon tampering, invalid API modes, and repeat-index integrity. Tests use in-memory
Qdrant and fake embeddings; the real corpus and local Qdrant are checked separately.

Reference: [Qdrant hybrid queries and parameterized RRF](https://qdrant.tech/documentation/search/hybrid-queries/).
