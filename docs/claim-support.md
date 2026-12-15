# Claim support checks

`POST /ask/evidence-checked` accepts the same request as `POST /ask`. It checks
exact quotations, applies the attribution guard, then sends eligible claims and
their cited passages to the configured model in one structured request. The model
checks whether the passages support the whole claim, contradict it, or leave
something unresolved. It receives only source passages cited by eligible claims.

`evidence_support` lists the verdict, source IDs and explanation for each original
claim. Claim indices refer to `claim_verification.original_claims`.
`claim_verification.retained_claim_indices` records the attribution stage, while
`evidence_support.retained_claim_indices` records the claims in the final answer.
The route withholds claims flagged by attribution, contradicted claims and claims
with insufficient evidence. If the extra request fails or omits or repeats an
index, all claims submitted to that request are withheld and marked unassessed.
If no claim remains, the route abstains. The response reports verification calls
and token usage separately from the baseline generation call.

The model's verdict is a provisional assessment. It may misread a passage or
reject a correct paraphrase. The attribution guard can also withhold a supported
claim, as it did for the baseline alias in the reviewed comparison. The automatic
tests check request scoping, claim mapping and failure handling with a fixture
judge. Evaluation on separate questions is needed to estimate verdict accuracy.
This route starts with baseline retrieval. Adaptive retrieval has its own API.

To replay the checks without generating another draft, save a successful
`/ask` response to a local file and run:

```powershell
.\.venv\Scripts\python -m evaluations.run_claim_support path\to\answer.json --output work\claim-support-review.json
```

The replay needs the matching corpus snapshot and the configured model for
eligible claims. The exported audit contains verdicts and source IDs.

The [local replay audit](claim-support-cpu-replay.json) records the outcome for
the original reviewed ReAct/Reflexion answer. The attribution guard flagged the
known error (claim 4) and the supported baseline-alias claim (claim 5). Ollama
was running on CPU and returned no usable assessment within the replay attempt.
The route's filtering logic kept the other four claims out of the answer in
that case. Live verdict quality remains open.
