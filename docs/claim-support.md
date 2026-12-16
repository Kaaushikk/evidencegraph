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

The [GPU replay audit](claim-support-gpu-replay.json) records a completed check of
the original reviewed ReAct/Reflexion answer. Ollama ran Qwen3.5 9B entirely on an
RTX 4080 Laptop GPU. The attribution guard withheld the known error (claim 4)
and the supported baseline-alias claim (claim 5). The model judged claims 1, 2,
3, and 6 supported in one request. Claim 6 retains the wording and scope caveats
from the human review. The [CPU replay](claim-support-cpu-replay.json) produced no
usable verdict for those four claims and abstained. This comparison uses one
known answer. Held-out evaluation is needed to measure verdict accuracy.

The [claim evaluation cases](../evaluations/claim-support-cases.json) use four
papers outside the reviewed retrieval development questions. Each paper has
one supported claim, one contradiction, and one claim with a detail missing
from the cited passage. The labels were authored from the pinned excerpts
before the model ran. The runner checks the passage IDs and exact quote offsets,
then reports verdict agreement and which claims the checker kept. The cases
use fixed passages and claims, so they isolate the checker from retrieval and
answer generation. They have no independent human review.

```powershell
.\.venv\Scripts\python -m evaluations.run_claim_support_cases --validate-only
.\.venv\Scripts\python -m evaluations.run_claim_support_cases
```

In the [recorded run](claim-support-evaluation.json), Qwen3.5 9B completed both
batches on an RTX 4080 Laptop GPU with a 1,400-output-token cap per request.
It matched 11 of 12 reference verdicts, kept all four supported claims, and
withheld seven of eight unsupported claims. The unsupported claim it kept adds
shared BERT weights to a ColBERT passage that establishes separate encoding but
leaves weight sharing unspecified. This is a citation support error even if the
claim could be established from another passage.
