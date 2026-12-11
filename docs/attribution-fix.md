# December 10: review corrections and a narrow attribution guard

## Three proposed answer-key corrections

The user's batch review accepted 13 cases, accepted 4 abstentions, and marked dev-11,
dev-14 and dev-15 partly supported. Their original judgments remain unchanged.

- **dev-11:** Explicitly contrast ReAct's within-trajectory thought/action/observation
  structure with Reflexion's reflective feedback across trials. Do not imply the two
  mechanisms are mutually exclusive or infer that ReAct lacks every other adaptation.
- **dev-14:** Explain that passage count and evidence position are different variables
  from different experimental setups; a passage-count gain does not establish position
  independence for all models.
- **dev-15:** Add a source anchor from ReAct PDF page 1 explaining that actions can
  gather information from knowledge bases or environments. Keep the original sequence
  anchor and distinguish general environment actions from IRCoT's retrieval steps.

The candidate is `evaluations/development-expanded-v2-candidate.json`. All evidence
references validate against the active corpus and real indexed windows. The candidate
has 25 positive groups, versus 24 in v1. Coverage at top five is 3/25 dense and 8/25
keyword/hybrid; fully covered questions remain 2/16 and 5/16 respectively. This is
an annotation change, not a ranking improvement. Old datasets/reports were not replaced.
Candidate revisions await the user's review; they are not silently marked approved.

Copy-ready follow-up: [three revised questions](review-followup.md).

## What the guard does

`POST /ask/verified` runs the existing single-query/single-generation answer pipeline,
then applies a deterministic **citation-attribution guard**. `/ask` remains the original
baseline endpoint for comparison. The new response reports the policy and per-claim
assessments under `claim_verification`, retaining the original proposed claims for audit.

The guard obtains document-ID method names from the checksum-validated active corpus.
Catalogue identity must match the search corpus; an unavailable/mismatched catalogue
fails closed. Method matching is case-insensitive, supports hyphen/space variants and
prefers longer names such as Self-RAG over a nested RAG substring.

For each named method, at least one citation must be its own paper or name it explicitly
in a supporting quote. Own-paper attribution does not count when a quote explicitly
names a competing recognized method without naming the paper's method. Attribution
anchors can be spread across multiple citations for a comparison. Claims lacking an
anchor are withheld as **needs review**, not asserted to be false. If none remain,
the answer abstains. Original reference-ID and exact-quote checks still run before and
after filtering. The guard makes no extra model requests (`verification_calls=0` and
zero verification token usage); generation remains bounded by the existing settings.

## Known-case result and tradeoff

On the exact six-claim answer reviewed by the user, claim 4 is withheld. Claim 5 is also
withheld even though the user found it supported: its quote says "the baseline" without
explicitly naming ReAct. This conservative loss of coverage is reported openly. Claims
1, 2, 3 and 6 remain. See `attribution-regression.json`; full local responses remain
under ignored `data/local-runtime/`.

The initial `/ask/verified` generation smoke attempt returned HTTP 504 while Ollama
reported 100% CPU and NVIDIA diagnostics could not access the GPU. That failed attempt
is retained in `attribution-integration-cpu-attempt.json`. Later on December 10, GPU
access was restored and Ollama restarted. The real HTTP retry passed with the model
fully on GPU, one generation call, zero extra verification model calls, and claims
4/5 withheld. The latest result is `attribution-integration-results.json`. This clears
the hardware/live-smoke blocker, not the guard's stated semantic limitations.

This guard does **not** prove entailment, resolve every baseline alias, understand all
combined-method roles, verify negation, or assess experimental scope. An anchored claim
can still be false. Unrecognized aliases or claims without recognized method names are
not assessed. Generic document IDs may also cause conservative matches. It is a narrow
engineering safeguard for ambiguous method attribution, not the full planned semantic
verifier or a held-out accuracy result.

## Alternatives tested and rejected

A one-pass local generative judge accepted the known bad claim. Explicit attribution
fields with local thinking hit the 4,096-token cap, including a smaller-batch trial;
incomplete responses failed closed. A revision-pinned DeBERTa NLI classifier also gave
the bad claim high entailment and missed several supported claims in these long source
contexts, so it was not added to the runtime pipeline. These trials are summarized in
`verification-trials.json`, rather than being presented as successful verification.

No model weights were trained, no new hosted API was used, and no human verdict was
changed to make a trial pass. The wider semantic assessment and held-out evaluation
remain planned work.
