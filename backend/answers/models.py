from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.retrieval.models import SearchHit


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=6, ge=1, le=10)
    mode: Literal["dense", "keyword", "hybrid"] = "hybrid"
    document_id: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9-]{0,79}$")
    expand_parent: bool = False


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceQuote(StrictModel):
    source_id: str
    quote: str = Field(min_length=1, max_length=320)


class CitedClaim(StrictModel):
    text: str = Field(min_length=1, max_length=1000)
    evidence: list[EvidenceQuote] = Field(min_length=1, max_length=3)


class DraftAnswer(StrictModel):
    status: Literal["answered", "insufficient_evidence"]
    claims: list[CitedClaim] = Field(max_length=6)
    limitations: list[Annotated[str, Field(min_length=1, max_length=500)]] = Field(max_length=5)


class SourceRecord(SearchHit):
    source_id: str


class TokenUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None


class ClaimAssessment(StrictModel):
    claim_index: int = Field(ge=1, le=6)
    verdict: Literal["attribution_anchored", "needs_review", "not_assessed"]
    named_methods: list[str]
    unanchored_methods: list[str]
    explanation: str = Field(min_length=1, max_length=400)


class ClaimVerificationReport(StrictModel):
    assessments: list[ClaimAssessment] = Field(min_length=1, max_length=6)
    method: Literal["citation_attribution_guard"] = "citation_attribution_guard"
    policy_version: str
    recognized_methods: list[str]
    retained_claim_indices: list[int]
    removed_claim_indices: list[int]
    original_claims: list[CitedClaim] = Field(max_length=6)


class SupportDecision(StrictModel):
    claim_index: int = Field(ge=1, le=6)
    verdict: Literal["supported", "contradicted", "insufficient_evidence"]
    explanation: str = Field(min_length=1, max_length=400)


class SupportAssessment(StrictModel):
    claim_index: int = Field(ge=1, le=6)
    source_ids: list[str]
    verdict: Literal[
        "supported", "contradicted", "insufficient_evidence", "attribution_flagged", "unassessed"
    ]
    explanation: str = Field(min_length=1, max_length=400)


class EvidenceSupportReport(StrictModel):
    policy_version: str
    status: Literal["completed", "attribution_blocked", "unavailable", "invalid_result"]
    model: str | None
    assessments: list[SupportAssessment] = Field(min_length=1, max_length=6)
    retained_claim_indices: list[int]
    repair_attempted: bool = False


class AnswerResponse(BaseModel):
    question: str
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    claims: list[CitedClaim]
    limitations: list[str]
    sources: list[SourceRecord]
    corpus_id: str
    index_id: str
    retrieval_mode: Literal["dense", "keyword", "hybrid"]
    model: str | None
    prompt_version: str
    usage: TokenUsage
    citation_validation: Literal["references_and_quotes_checked", "not_applicable"]
    retrieval_calls: int = 1
    generation_calls: int
    context_policy: Literal["matched_window", "parent_passage"] = "matched_window"
    verification_calls: int = 0
    verification_usage: TokenUsage = Field(default_factory=TokenUsage)
    claim_verification: ClaimVerificationReport | None = None
    evidence_support: EvidenceSupportReport | None = None


class GenerationUnavailable(RuntimeError):
    pass


class GenerationFailed(RuntimeError):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code
