"""Validated, serializable research state and structured planner output."""

from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.answers.models import AnswerResponse, TokenUsage
from backend.tools.models import ToolCall, ToolRecord


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


Query = Annotated[str, Field(min_length=1, max_length=1000)]


class SubQuestion(StrictModel):
    id: str = Field(pattern=r"^q[1-3]$")
    question: Query
    queries: list[Query] = Field(min_length=1, max_length=2)
    mode: Literal["dense", "keyword", "hybrid"]


class ResearchPlan(StrictModel):
    subquestions: list[SubQuestion] = Field(min_length=1, max_length=3)
    coverage_targets: list[Query] = Field(min_length=1, max_length=6)
    limitations: list[Query] = Field(max_length=5)

    @model_validator(mode="after")
    def unique_actions(self):
        ids = [item.id for item in self.subquestions]
        questions = [" ".join(item.question.casefold().split()) for item in self.subquestions]
        queries = [
            " ".join(query.casefold().split())
            for item in self.subquestions
            for query in item.queries
        ]
        if len(set(ids)) != len(ids) or len(set(questions)) != len(questions):
            raise ValueError("Subquestions must have unique IDs and questions")
        if len(set(queries)) != len(queries):
            raise ValueError("Search queries must not repeat")
        return self


class RunLimits(StrictModel):
    max_tool_calls: int = Field(default=16, ge=1, le=16)
    max_search_calls: int = Field(default=8, ge=1, le=8)
    max_retrieval_rounds: int = Field(default=3, ge=1, le=3)
    max_model_calls: int = Field(default=6, ge=1, le=6)
    max_output_tokens: int = Field(default=12000, ge=128, le=12000)
    max_wall_seconds: float = Field(default=120, ge=1, le=300)


class ResearchRequest(StrictModel):
    question: Query
    planner_mode: Literal["model", "single_question", "single_question_dense"] = "model"
    expand_parent: bool = False
    focus_papers: bool = False
    review_answer: bool = False
    limits: RunLimits = Field(default_factory=RunLimits)


class RemainingBudget(StrictModel):
    tool_calls: int = Field(default=16, ge=0)
    search_calls: int = Field(ge=0)
    retrieval_rounds: int = Field(ge=0)
    model_calls: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    wall_seconds: float = Field(ge=0)


class SearchRecord(StrictModel):
    query: Query
    mode: Literal["dense", "keyword", "hybrid"]
    passage_ids: list[str]
    error: str | None = None


class EvidenceCandidate(StrictModel):
    passage_id: str
    document_id: str
    page_number: int
    char_start: int
    char_end: int


class SubquestionCoverage(StrictModel):
    subquestion_id: str
    status: Literal["not_searched", "search_failed", "no_hits", "weak_match", "candidate_found"]
    search_call_ids: list[UUID]
    candidates: list[EvidenceCandidate]


class EvidenceAssessment(StrictModel):
    """Retrieval coverage signal. Sufficiency is provisional, not claim support."""

    sufficient: bool
    gaps: list[Query]
    contradictions: list[Query]
    policy: Literal["lexical-coverage-v1"] = "lexical-coverage-v1"
    coverage: list[SubquestionCoverage] = Field(default_factory=list)
    semantic_support_checked: Literal[False] = False
    contradictions_checked: Literal[False] = False


class TraceEvent(StrictModel):
    node: Literal["initialize", "plan", "tool", "retrieve", "synthesize"]
    outcome: Literal["ready", "planned", "blocked", "ok", "error", "retry", "stopped"]
    detail: str
    call_id: UUID | None = None


class PendingSearch(StrictModel):
    subquestion_id: str = Field(pattern=r"^q[1-3]$")
    call: ToolCall


RetrievalStop = Literal[
    "coverage_reached", "round_limit", "search_limit", "tool_limit", "time_limit", "no_new_queries"
]


class ResearchState(ResearchRequest):
    run_id: UUID = Field(default_factory=uuid4)
    status: Literal["created", "ready", "planned", "researching", "blocked", "completed"] = (
        "created"
    )
    research_plan: ResearchPlan | None = None
    search_history: list[SearchRecord] = Field(default_factory=list)
    tool_history: list[ToolRecord] = Field(default_factory=list, max_length=16)
    tool_calls: int = Field(default=0, ge=0)
    corpus_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    index_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    retrieved_passage_ids: list[str] = Field(default_factory=list)
    evidence_assessment: EvidenceAssessment | None = None
    retrieval_rounds: int = Field(default=0, ge=0)
    pending_searches: list[PendingSearch] = Field(default_factory=list, max_length=16)
    retrieval_stop_reason: RetrievalStop | None = None
    search_calls: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0)
    remaining_budget: RemainingBudget
    usage: TokenUsage = Field(default_factory=TokenUsage)
    elapsed_seconds: float = Field(default=0, ge=0)
    tool_errors: list[str] = Field(default_factory=list)
    error_status_code: int | None = None
    answer: AnswerResponse | None = None
    trace: list[TraceEvent] = Field(default_factory=list)
    model: str | None = None
    prompt_version: str = "research-planner-v2"

    @model_validator(mode="after")
    def consistent_status(self):
        if self.status in {"planned", "researching"} and self.research_plan is None:
            raise ValueError("A planned run needs a plan")
        if self.tool_calls > self.limits.max_tool_calls or self.tool_calls != len(
            self.tool_history
        ):
            raise ValueError("Tool-call count must match bounded tool history")
        if self.search_calls > self.limits.max_search_calls:
            raise ValueError("Search-call limit exceeded")
        if self.retrieval_rounds > self.limits.max_retrieval_rounds:
            raise ValueError("Retrieval-round limit exceeded")
        if self.model_calls > self.limits.max_model_calls:
            raise ValueError("Model-call limit exceeded")
        return self
