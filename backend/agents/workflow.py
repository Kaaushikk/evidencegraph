"""Run adaptive retrieval and produce one checked, cited answer under shared limits."""

from time import monotonic
from uuid import UUID

from pydantic import ValidationError

from backend.agents.context import balanced_context, named_paper
from backend.agents.models import ResearchRequest, ResearchState, StrictModel, TraceEvent
from backend.agents.service import PlanningService
from backend.answers.excerpt_citations import (
    EXCERPT_POLICY,
    SYSTEM_PROMPT,
    excerpt_context,
    excerpt_schema,
    materialize_draft,
)
from backend.answers.models import (
    AnswerResponse,
    DraftAnswer,
    EvidenceSupportReport,
    GenerationFailed,
    GenerationUnavailable,
    SourceRecord,
    TokenUsage,
)
from backend.answers.service import ABSTENTION, build_context, validate_draft
from backend.answers.support import check_support
from backend.answers.verification import verify_and_filter
from backend.retrieval.context import with_parent_context
from backend.retrieval.index import load_snapshot
from backend.tools.service import RetrievalTools


class ResearchResult(StrictModel):
    state: ResearchState
    answer: DraftAnswer
    sources: list[SourceRecord]
    evidence_support: EvidenceSupportReport | None = None


class BudgetedAnswerModel:
    def __init__(self, planner: PlanningService, state: ResearchState, deadline: float):
        self.planner = planner
        self.deadline = deadline
        self.calls = state.remaining_budget.model_calls
        self.tokens = state.remaining_budget.output_tokens
        self.attempts = 0

    def generate_structured(self, prompt, payload, schema):
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise GenerationFailed("Research time limit reached", 504)
        if self.calls == 0 or self.tokens < 128:
            raise GenerationFailed("Research model budget exhausted", 429)
        settings = self.planner.settings
        cap = min(settings.answer_max_output_tokens, self.tokens)
        generator = self.planner.generator_factory(
            settings.model_copy(
                update={
                    "generation_timeout_seconds": min(
                        settings.generation_timeout_seconds, remaining
                    ),
                    "answer_max_output_tokens": cap,
                }
            )
        )
        self.calls -= 1
        self.attempts += 1
        self.tokens -= cap
        try:
            result, usage, name = generator.generate_structured(prompt, payload, schema)
            if usage.output_tokens is not None:
                if not 0 <= usage.output_tokens <= cap:
                    raise GenerationFailed("Research model exceeded its output cap")
                self.tokens += cap - usage.output_tokens
            if monotonic() >= self.deadline:
                raise GenerationFailed("Research time limit reached", 504)
            return result, usage, name
        finally:
            generator.close()


def abstention(reason: str) -> DraftAnswer:
    return DraftAnswer(status="insufficient_evidence", claims=[], limitations=[reason])


def run_research(
    request: ResearchRequest,
    run_id: UUID,
    deadline: float,
    planner: PlanningService,
    tools: RetrievalTools,
) -> ResearchResult:
    state = planner.plan(request, run_id=run_id, deadline=deadline)
    if state.status == "blocked":
        return ResearchResult(
            state=state, answer=abstention("A research plan could not be completed."), sources=[]
        )
    state = planner.retrieve(run_id, tools, deadline=deadline)
    start = monotonic()
    model = BudgetedAnswerModel(planner, state, deadline)
    selected = balanced_context(state)
    passages = None
    draft = abstention("No usable evidence was retrieved within the research limits.")
    if request.expand_parent and selected:
        try:
            corpus_id, passages = load_snapshot(planner.settings.corpus_dir)
            if corpus_id != state.corpus_id:
                raise ValueError("The evidence corpus changed during this run")
            selected = with_parent_context(selected, {p.passage_id: p for p in passages})
        except (OSError, ValueError):
            selected = []
            draft = abstention("The original passages could not be verified for this run.")
    _, hits = build_context(state.question, selected, planner.settings.answer_context_max_chars)
    payload, sources, excerpts = excerpt_context(
        state.question, hits, planner.settings.answer_context_max_chars
    )
    attribution = support = name = None
    usage, verification_usage = TokenUsage(), TokenUsage()
    generation_calls = verification_calls = 0
    if excerpts:
        try:
            picked, usage, name = model.generate_structured(
                SYSTEM_PROMPT, payload, excerpt_schema(excerpts)
            )
            generation_calls = model.attempts
            draft = materialize_draft(picked, excerpts)
            validate_draft(draft, sources)
            if draft.status == "answered":
                if passages is None:
                    corpus_id, passages = load_snapshot(planner.settings.corpus_dir)
                    if corpus_id != state.corpus_id:
                        raise GenerationFailed("The evidence corpus changed during this run")
                catalog = {passage.document_id for passage in passages}
                draft, attribution, _ = verify_and_filter(draft, sources, method_catalog=catalog)
                draft, support, verification_usage, _ = check_support(
                    draft, sources, attribution, model, repair_invalid=request.expand_parent
                )
                verification_calls = model.attempts - generation_calls
                validate_draft(draft, sources)
                expected = {
                    paper
                    for question in state.research_plan.subquestions
                    if (paper := named_paper(question.question, catalog))
                }
                cited = {ref.source_id for claim in draft.claims for ref in claim.evidence}
                cited_papers = {
                    source.document_id for source in sources if source.source_id in cited
                }
                if draft.claims and len(expected) > 1 and not expected <= cited_papers:
                    draft = abstention("The checked claims do not cover every named paper.")
        except (GenerationFailed, GenerationUnavailable, ValidationError, OSError, ValueError):
            generation_calls = min(model.attempts, 1)
            verification_calls = model.attempts - generation_calls
            draft = abstention(
                "The cited answer could not be generated and checked within this run."
            )
    if monotonic() >= deadline:
        draft = abstention("The research time limit expired before the answer was checked.")
    answer = None
    if state.corpus_id and state.index_id:
        answer = AnswerResponse(
            question=state.question,
            status=draft.status,
            answer="\n\n".join(
                f"{claim.text} "
                + " ".join(
                    f"[{source_id}]"
                    for source_id in dict.fromkeys(ref.source_id for ref in claim.evidence)
                )
                for claim in draft.claims
            )
            if draft.claims
            else ABSTENTION,
            claims=draft.claims,
            limitations=draft.limitations,
            sources=sources,
            corpus_id=state.corpus_id,
            index_id=state.index_id,
            retrieval_mode="dense" if request.planner_mode == "single_question_dense" else "hybrid",
            model=name,
            prompt_version=EXCERPT_POLICY,
            usage=usage,
            citation_validation="references_and_quotes_checked"
            if draft.status == "answered"
            else "not_applicable",
            retrieval_calls=state.search_calls,
            generation_calls=generation_calls,
            verification_calls=verification_calls,
            verification_usage=verification_usage,
            context_policy="parent_passage" if request.expand_parent else "matched_window",
            claim_verification=attribution,
            evidence_support=support,
        )
    state = state.model_copy(
        update={
            "status": "completed",
            "answer": answer,
            "model_calls": state.model_calls + model.attempts,
            "elapsed_seconds": state.elapsed_seconds + monotonic() - start,
            "remaining_budget": state.remaining_budget.model_copy(
                update={
                    "model_calls": model.calls,
                    "output_tokens": model.tokens,
                    "wall_seconds": max(0, deadline - monotonic()),
                }
            ),
            "trace": [
                *state.trace,
                TraceEvent(node="synthesize", outcome="stopped", detail=draft.status),
            ],
        }
    )
    planner.finish(state)
    return ResearchResult(state=state, answer=draft, sources=sources, evidence_support=support)
