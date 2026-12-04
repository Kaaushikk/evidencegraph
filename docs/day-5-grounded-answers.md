# Day 5: cited baseline RAG answers

## Configure and run

Keep the local services and search index from Days 1-4. Add the key to the existing
`.env` file without changing its database settings:

```text
EG_OPENAI_API_KEY=your_key_here
```

`OPENAI_API_KEY` is also accepted as a fallback. The key is represented as a secret
in configuration, is never included in a prompt, and must remain outside Git.
Restart the API after changing `.env`, then use `POST /ask` in `/docs`:

```json
{"question":"How do ReAct and Reflexion differ in their use of feedback?","mode":"hybrid","top_k":8}
```

The default retrieval mode is hybrid and the default top-k is 6. Dense and keyword
modes and a single-paper `document_id` filter are also supported. Question length is
limited to 1,000 characters; top-k must be between 1 and 10. Ordinary retrieval uses
the same index and settings as `/search`.

## Model and request limits

The initial model is the pinned `gpt-5.4-mini-2026-03-17` snapshot. This was selected
as a small model with documented structured-output support, not as a claim that it
is optimal for this corpus. Change `EG_ANSWER_MODEL` explicitly when comparing models.

| Setting | Default | Purpose |
|---|---|---|
| `EG_ANSWER_MAX_OUTPUT_TOKENS` | 2000 | Bound output, including any model reasoning tokens |
| `EG_ANSWER_CONTEXT_MAX_CHARS` | 18000 | Bound the serialized question/evidence payload |
| `EG_GENERATION_TIMEOUT_SECONDS` | 60 | Per-request model timeout |

The prompt is versioned as `grounded-baseline-v1`. The official OpenAI SDK calls
the Responses API with a strict Pydantic output schema, `store=False`, no tools,
and automatic retries disabled. A request performs one logical retrieval stage and
at most one generation call. Retrieval may internally fetch more candidates to
deduplicate windows; it does not rewrite the research question or autonomously re-search.

Selected passages are serialized as JSON with local source labels S1, S2, etc.
The context builder retains whole windows and skips those that exceed the payload
budget. It does not truncate a quote-bearing source after assigning its source ID.
The system prompt treats the question, paper titles, and evidence as untrusted data.
The model has no browsing, code execution, or other tool access through this endpoint.

## Citation checks and honest limits

The model returns a status, up to six factual claims, evidence references and quotes,
and short coverage limitations. The backend accepts an answered response only if:

1. There is at least one claim and each claim has evidence.
2. Each cited source ID belongs to the exact context passed to the model.
3. Every evidence quote is a nonempty, exact substring of that source window.
4. Claim text contains no generated S-label citation markup or direct HTTP URLs.
5. The model completed its response and returned the expected schema.

The backend renders source labels itself and returns the full selected source records,
including page URLs, stable passage/window IDs, text, and normalized page offsets.
The response labels this `references_and_quotes_checked`. It does **not** claim
semantic verification: a matching quote can still fail to support a claim. Answer
correctness, evidence entailment, and robustness to prompt injection require the
reviewed benchmark and verifier planned for later weeks.

Empty retrieval or a context with no usable windows produces a fixed insufficient-
evidence answer with zero model calls. A model may also return insufficient evidence
after examining retrieved passages, in which case it must return no factual claims.
Unsupported citations or invalid quotes return an error rather than an uncited fallback.

## Errors and credentials

| HTTP status | Meaning |
|---|---|
| 422 | Invalid input or query exceeding the embedding token limit |
| 503 | Missing model key, failed authentication, or unavailable search |
| 429 | Model rate/quota limit or no available API credit |
| 502 | Provider failure, incomplete/refused output, or failed citation checks |
| 504 | Model request timed out |

Provider exception bodies and credentials are not returned to the caller. The live
setup initially returned `credit_balance_exhausted`; the checked-in smoke report
records actual completed/blocked checks. Do not treat mocked test success as a
successful live generation run. A key spending cap is separate from funding the API
organization; check billing and other limits before changing a key or purchasing credit.

## Validation and reproducibility

Automated tests use synthetic passages and mocked model output, plus a real SDK call
intercepted by a mock HTTP transport. They test source matching, exact quotes,
invalid citations, abstention, context budgets, untrusted instructions remaining in
the evidence payload, missing credentials, provider errors, resource cleanup, and the
API contract. They make no paid model calls.

`docs/answer-smoke-results.json` contains metadata-only live-test results. Detailed
source-bearing responses stay local under ignored `data/answer-smoke/`. Preserve the
same corpus/index, model snapshot, prompt version, retrieval settings, and usage logs
for later baseline-versus-agent comparisons. Model output can vary between calls;
the recorded configuration alone is not a promise of identical answers.

References: [structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs),
[model card](https://developers.openai.com/api/docs/models/gpt-5.4-mini),
and [API billing](https://help.openai.com/en/articles/8264644-setting-up-and-managing-prepaid-api-billing).
